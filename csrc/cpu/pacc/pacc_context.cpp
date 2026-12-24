// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "pacc_context.h"

#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>

#include "local_pack/pacc_pack.h"
#include "cpu/riscv/packed_bf16.h"

namespace vllm_pacc {
namespace {

const std::shared_ptr<Context>& context_owner() {
  static const auto ctx = std::make_shared<Context>();
  return ctx;
}

bool device_accessible(int index) {
  static constexpr const char* kDevices[4] = {
      "/dev/pacc0", "/dev/pacc1", "/dev/pacc2", "/dev/pacc3"};
  return index >= 0 && index < 4 &&
         ::access(kDevices[index], R_OK | W_OK) == 0;
}

}  // namespace

Context& context() { return *context_owner(); }

Context::~Context() {
  if (quarantined.load()) return;
  for (auto& [handle, layer] : layers) {
    share_memory_free(layer.weight, fd, &layer.weight_bo);
  }
  for (int i = 0; i < fd_count; ++i) {
    if (msg_ptrs[i]) {
      share_memory_free(msg_ptrs[i], fds[i], &msg_bos[i]);
    }
  }
  if (fd_count > 0) {
    pacc_device_close(fd_count, fds);
  }
}

bool ensure_context() {
  Context& ctx = context();
  std::lock_guard<std::mutex> lock(ctx.mutex);
  if (ctx.initialized) {
    return ctx.ready && !ctx.quarantined.load();
  }
  ctx.initialized = true;

  int requested = 4;
  if (const char* value = std::getenv("VLLM_PACC_DEVICE_COUNT")) {
    requested = std::atoi(value);
    if (requested < 1) {
      requested = 1;
    }
    if (requested > 4) {
      requested = 4;
    }
  }

  // The unified-address-space library opens /dev/pacc0..N and expects all
  // requested devices to be usable before pacc_device_open is called.
  int accessible = 0;
  while (accessible < requested && device_accessible(accessible)) {
    ++accessible;
  }
  if (accessible == 0) {
    return false;
  }
  int fds[4] = {-1, -1, -1, -1};
  const int opened = accessible;
  if (pacc_device_open(opened, fds) != paccSuccess || fds[0] < 0) {
    return false;
  }
  for (int i = 1; i < opened; ++i) {
    if (fds[i] < 0) {
      pacc_device_close(opened, fds);
      return false;
    }
  }

  ctx.fd = fds[0];
  ctx.fd_count = opened;
  for (int i = 0; i < 4; ++i) {
    ctx.fds[i] = i < opened ? fds[i] : -1;
  }
  for (int i = 0; i < opened; ++i) {
    void* msg = nullptr;
    create_bo bo{};
    if (share_memory_alloc(&msg, sizeof(pacc_msg_t), fds[i], &bo) ==
            paccSuccess &&
        msg != nullptr) {
      std::memset(msg, 0, sizeof(pacc_msg_t));
      ctx.msg_ptrs[i] = static_cast<pacc_msg_t*>(msg);
      ctx.msg_bos[i] = bo;
    } else {
      ctx.msg_ptrs[i] = nullptr;
      ctx.msg_bos[i] = create_bo{};
    }
  }
  ctx.cma_size = 0;
  ctx.used = 0;
  ctx.budget = std::numeric_limits<size_t>::max();
  if (const char* budget = std::getenv("VLLM_PACC_WEIGHT_BUDGET_GB")) {
    const double bytes = std::atof(budget) * (1UL << 30);
    if (bytes > 0) {
      ctx.budget = static_cast<size_t>(bytes);
    }
  }
  ctx.ready = true;
  return true;
}

bool is_available() { return ensure_context(); }

at::Tensor allocate_packed_bf16(int64_t tiles, int64_t k) {
  if (!ensure_context()) {
    return {};
  }
  constexpr auto tile = vllm::riscv::kPackTile;
  constexpr size_t tile_bytes = tile * sizeof(uint16_t);
  TORCH_CHECK(tiles > 0 && k > 0 &&
                  static_cast<size_t>(tiles) <=
                      std::numeric_limits<size_t>::max() / tile_bytes / k,
              "Invalid PACC packed BF16 weight shape");
  const size_t bytes = static_cast<size_t>(tiles) * k * tile_bytes;
  auto ctx = context_owner();
  void* ptr = nullptr;
  create_bo bo{};
  {
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->quarantined.load() || ctx->used > ctx->budget ||
        bytes > ctx->budget - ctx->used ||
        share_memory_alloc(&ptr, bytes, ctx->fd, &bo) != paccSuccess || !ptr) {
      return {};
    }
    ctx->used += bytes;
  }
  auto owner = std::shared_ptr<void>(ptr, [ctx, bo, bytes](void* p) mutable {
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->quarantined.load()) return;
    share_memory_free(p, ctx->fd, &bo);
    ctx->used -= bytes;
  });
  return at::from_blob(
      ptr, {tiles, k, tile}, [owner](void*) {},
      at::TensorOptions().device(at::kCPU).dtype(at::kBFloat16));
}

int64_t pack_weight(const at::Tensor& weight) {
  if (!ensure_context()) {
    return -1;
  }

  TORCH_CHECK(weight.dim() == 2, "PACC weight must be 2D");
  const at::Tensor w = weight.contiguous();
  const at::ScalarType dtype = w.scalar_type();
  TORCH_CHECK(
      dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat,
      "PACC only supports bf16/f16/f32 weights");

  const int64_t n = w.size(0);
  const int64_t k = w.size(1);
  const size_t itemsize = w.element_size();
  const int64_t tiles = (n + 63) / 64;
  const size_t bytes = static_cast<size_t>(tiles) * k * 64 * itemsize;

  Context& ctx = context();
  std::lock_guard<std::mutex> lock(ctx.mutex);
  if (ctx.quarantined.load() || ctx.used > ctx.budget ||
      bytes > ctx.budget - ctx.used) {
    return -1;
  }

  void* ptr = nullptr;
  create_bo bo{};
  if (share_memory_alloc(&ptr, bytes, ctx.fd, &bo) != paccSuccess || !ptr) {
    return -1;
  }
  std::memset(ptr, 0, bytes);

  if (itemsize == 2) {
    const auto* src = reinterpret_cast<const uint16_t*>(w.data_ptr());
    auto* dst = reinterpret_cast<uint16_t*>(ptr);
#pragma omp parallel for
    for (int64_t tile = 0; tile < tiles; ++tile) {
      const int64_t rows = n - tile * 64 < 64 ? n - tile * 64 : 64;
      pacc_transpose_e16_zve32x(
          static_cast<size_t>(rows), static_cast<size_t>(k),
          src + tile * 64 * k, static_cast<size_t>(k), dst + tile * k * 64, 64);
    }
  } else {
    const auto* src = reinterpret_cast<const uint32_t*>(w.data_ptr());
    auto* dst = reinterpret_cast<uint32_t*>(ptr);
#pragma omp parallel for
    for (int64_t tile = 0; tile < tiles; ++tile) {
      const int64_t rows = n - tile * 64 < 64 ? n - tile * 64 : 64;
      pacc_transpose_e32_zve32x(
          static_cast<size_t>(rows), static_cast<size_t>(k),
          src + tile * 64 * k, static_cast<size_t>(k), dst + tile * k * 64, 64);
    }
  }

  const int64_t handle = ctx.next_handle++;
  Layer& layer = ctx.layers[handle];
  layer.weight = ptr;
  layer.weight_bo = bo;
  layer.n = n;
  layer.k = k;
  layer.itemsize = itemsize;
  layer.dtype = dtype;
  ctx.used += bytes;
  return handle;
}

std::optional<Layer> get_layer(int64_t handle) {
  Context& ctx = context();
  std::lock_guard<std::mutex> lock(ctx.mutex);
  auto it = ctx.layers.find(handle);
  if (it == ctx.layers.end()) {
    return std::nullopt;
  }
  return it->second;
}

void release_weight(int64_t handle) {
  Context& ctx = context();
  std::unique_lock weight_lease(ctx.weight_mutex);
  std::lock_guard<std::mutex> lock(ctx.mutex);
  auto it = ctx.layers.find(handle);
  if (it == ctx.layers.end()) {
    return;
  }
  const size_t bytes = static_cast<size_t>((it->second.n + 63) / 64) *
                       it->second.k * 64 * it->second.itemsize;
  if (ctx.quarantined.load()) return;
  share_memory_free(it->second.weight, ctx.fd, &it->second.weight_bo);
  ctx.used = ctx.used > bytes ? ctx.used - bytes : 0;
  ctx.layers.erase(it);
}

std::vector<int64_t> cma_info() {
  Context& ctx = context();
  std::lock_guard<std::mutex> lock(ctx.mutex);
  if (!ctx.ready) {
    return {0, 0};
  }
  return {
      static_cast<int64_t>(ctx.cma_size),
      static_cast<int64_t>(ctx.used),
  };
}

}  // namespace vllm_pacc
