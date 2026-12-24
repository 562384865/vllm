// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "device_runtime.h"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <memory>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__linux__) && defined(_OPENMP)
  #include <omp.h>
  #include <sched.h>
#endif

#include "pacc_context.h"
#include "device_stats.h"

namespace vllm_pacc {
namespace {

struct Buffer {
  create_bo bo{};
  void* ptr = nullptr;
  size_t capacity = 0;

  void release(int fd) {
    if (ptr) {
      share_memory_free(ptr, fd, &bo);
      ptr = nullptr;
      capacity = 0;
    }
  }

  void* reserve(int fd, size_t bytes) {
    if (bytes <= capacity) return ptr;
    release(fd);
    bo = {};
    if (share_memory_alloc(&ptr, bytes, fd, &bo) != paccSuccess || !ptr) {
      release(fd);
      return nullptr;
    }
    capacity = bytes;
    record(Stat::scratch_allocations);
    record(Stat::scratch_allocated_bytes, bytes);
    return ptr;
  }
};

#if defined(__linux__) && defined(_OPENMP)
std::array<cpu_set_t, 4> device_worker_masks(int lanes) {
  std::array<cpu_set_t, 4> masks{};
  const char* enabled = std::getenv("VLLM_PACC_DEVICE_BIND");
  if (enabled == nullptr || std::atoi(enabled) == 0) return masks;

  const int places_count = omp_get_partition_num_places();
  const int threads = omp_get_max_threads();
  if (omp_get_proc_bind() != omp_proc_bind_close || omp_get_level() != 0 ||
      threads <= lanes || threads > places_count) {
    return masks;
  }

  std::vector<int> places(places_count);
  omp_get_partition_place_nums(places.data());
  const auto current = std::find(places.begin(), places.end(), omp_get_place_num());
  if (current == places.end()) return masks;

  // The local MoE team gives up one place for each active device lane.
  const int last_place = static_cast<int>(current - places.begin()) + threads - 1;
  for (int lane = 0; lane < lanes; ++lane) {
    const int place = places[(last_place - lane) % places_count];
    std::vector<int> cpus(omp_get_place_num_procs(place));
    if (cpus.empty()) continue;
    omp_get_place_proc_ids(place, cpus.data());
    for (int cpu : cpus) {
      if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &masks[lane]);
    }
  }
  return masks;
}
#endif

}  // namespace

struct DeviceRuntime::Buffers {
  Buffer a;
  Buffer c;
  Buffer moe_output;
};

DeviceRuntime::DeviceRuntime(Context& ctx) : ctx_(ctx) {
  auto buffers = std::make_unique<Buffers[]>(ctx.fd_count);
  buffers_ = buffers.get();
#if defined(__linux__) && defined(_OPENMP)
  const auto masks = device_worker_masks(ctx.fd_count);
#endif
  try {
    for (int lane = 0; lane < ctx.fd_count; ++lane) {
#if defined(__linux__) && defined(_OPENMP)
      workers_[lane] = std::thread([this, lane, mask = masks[lane]] {
        if (CPU_COUNT(&mask) > 0) sched_setaffinity(0, sizeof(mask), &mask);
        worker(lane);
      });
#else
      workers_[lane] = std::thread([this, lane] { worker(lane); });
#endif
    }
  } catch (...) {
    stop();
    throw;
  }
  buffers.release();
}

DeviceRuntime::~DeviceRuntime() {
  stop();
  // Retain the driver mappings until process exit when completion is unknown.
  if (!ctx_.quarantined.load()) {
    for (int i = 0; i < ctx_.fd_count; ++i) {
      buffers_[i].a.release(ctx_.fd);
      buffers_[i].c.release(ctx_.fd);
    }
    buffers_[0].moe_output.release(ctx_.fd);
  }
  delete[] buffers_;
}

DeviceRuntime::Scratch DeviceRuntime::reserve(Buffers& buffers, size_t a_bytes,
                                              size_t c_bytes) {
  std::lock_guard lock(ctx_.mutex);
  if (ctx_.quarantined.load()) return {};
  void* a = buffers.a.reserve(ctx_.fd, a_bytes);
  auto* c =
      a ? static_cast<float*>(buffers.c.reserve(ctx_.fd, c_bytes)) : nullptr;
  if (!c) record(Stat::scratch_allocation_failures);
  return {a, c};
}

DeviceRuntime::Scratch DeviceRuntime::reserve_dense(size_t a_bytes,
                                                    size_t c_bytes) {
  return reserve(buffers_[0], a_bytes, c_bytes);
}

DeviceRuntime::Scratch DeviceRuntime::reserve_moe(int lane, size_t a_bytes,
                                                  size_t c_bytes) {
  return reserve(buffers_[lane], a_bytes, c_bytes);
}

float* DeviceRuntime::reserve_moe_output(size_t bytes) {
  std::lock_guard lock(ctx_.mutex);
  if (ctx_.quarantined.load()) return nullptr;
  auto* output =
      static_cast<float*>(buffers_[0].moe_output.reserve(ctx_.fd, bytes));
  if (!output) record(Stat::scratch_allocation_failures);
  return output;
}

bool DeviceRuntime::run(Job job, const HostWork& host_work) {
  using Clock = std::chrono::steady_clock;
  const bool profile = stats_enabled();
  {
    std::lock_guard lock(mutex_);
    if (ctx_.quarantined.load()) return false;
    job_ = std::move(job);
    pending_ = ctx_.fd_count;
    failed_ = false;
    ++generation_;
  }
  work_.notify_all();

  std::exception_ptr error;
  Clock::time_point host_begin, host_end;
  if (host_work) {
    if (profile) host_begin = Clock::now();
    try {
      host_work();
    } catch (...) {
      error = std::current_exception();
    }
    if (profile) host_end = Clock::now();
  }

  bool success;
  {
    std::unique_lock lock(mutex_);
    done_.wait(lock, [this] { return pending_ == 0; });
    success = !failed_;
    if (profile) {
      const auto first =
          *std::min_element(begin_.begin(), begin_.begin() + ctx_.fd_count);
      const auto last =
          *std::max_element(end_.begin(), end_.begin() + ctx_.fd_count);
      record(Stat::device_worker_ns,
             std::chrono::duration_cast<std::chrono::nanoseconds>(last - first)
                 .count());
      if (host_work) {
        const auto overlap =
            std::min(last, host_end) - std::max(first, host_begin);
        if (overlap > Clock::duration::zero()) {
          record(Stat::device_host_overlap_ns,
                 std::chrono::duration_cast<std::chrono::nanoseconds>(overlap)
                     .count());
        }
      }
    }
    if (!success) {
      record(Stat::device_quarantines);
    }
    job_ = {};
  }
  if (error) std::rethrow_exception(error);
  return success;
}

void DeviceRuntime::worker(int lane) {
  std::unique_lock lock(mutex_);
  size_t generation = 0;
  for (;;) {
    work_.wait(lock, [&] { return stopping_ || generation != generation_; });
    if (stopping_) return;
    generation = generation_;
    lock.unlock();
    const bool profile = stats_enabled();
    if (profile) begin_[lane] = std::chrono::steady_clock::now();
    bool ok = false;
    try {
      ok = job_(lane);
    } catch (...) {
      // A callback can throw after submitting a device command.
    }
    if (profile) end_[lane] = std::chrono::steady_clock::now();
    lock.lock();
    if (!ok) {
      std::lock_guard context_lock(ctx_.mutex);
      ctx_.quarantined.store(true);
      failed_ = true;
    }
    if (--pending_ == 0) done_.notify_one();
  }
}

void DeviceRuntime::stop() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  work_.notify_all();
  for (auto& worker : workers_) {
    if (worker.joinable()) worker.join();
  }
}

DeviceRuntime* device_runtime() {
  if (!ensure_context()) return nullptr;
  static auto runtime = []() -> std::unique_ptr<DeviceRuntime> {
    try {
      return std::make_unique<DeviceRuntime>(context());
    } catch (const std::system_error&) {
      return nullptr;
    }
  }();
  return runtime.get();
}

}  // namespace vllm_pacc
