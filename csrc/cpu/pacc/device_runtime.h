// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace vllm_pacc {

struct Context;

// Callers hold call_mutex from scratch reservation through result consumption.
class DeviceRuntime {
 public:
  using Job = std::function<bool(int)>;
  using HostWork = std::function<void()>;

  explicit DeviceRuntime(Context& ctx);
  ~DeviceRuntime();
  DeviceRuntime(const DeviceRuntime&) = delete;
  DeviceRuntime& operator=(const DeviceRuntime&) = delete;

  struct Scratch {
    void* a = nullptr;
    float* c = nullptr;
  };

  Scratch reserve_dense(size_t a_bytes, size_t c_bytes);
  Scratch reserve_moe(int lane, size_t a_bytes, size_t c_bytes);
  float* reserve_moe_output(size_t bytes);

  // Wait for all host submitters before returning or propagating a host error.
  bool run(Job job, const HostWork& host_work = {});

  std::mutex call_mutex;

 private:
  struct Buffers;
  void worker(int lane);
  void stop();
  Scratch reserve(Buffers& buffers, size_t a_bytes, size_t c_bytes);

  Context& ctx_;
  Buffers* buffers_;
  std::array<std::thread, 4> workers_;
  std::mutex mutex_;
  std::condition_variable work_;
  std::condition_variable done_;
  Job job_;
  size_t generation_ = 0;
  int pending_ = 0;
  bool stopping_ = false;
  bool failed_ = false;
  std::array<std::chrono::steady_clock::time_point, 4> begin_{}, end_{};
};

DeviceRuntime* device_runtime();

}  // namespace vllm_pacc
