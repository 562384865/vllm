// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include <ATen/ATen.h>
#include "pacc_matmul.h"

namespace vllm_pacc {

struct Layer {
  void* weight = nullptr;
  create_bo weight_bo{};
  int64_t n = 0;
  int64_t k = 0;
  size_t itemsize = 0;
  at::ScalarType dtype = at::kBFloat16;
};

struct Context {
  ~Context();

  bool initialized = false;
  std::atomic<bool> quarantined{false};
  bool ready = false;
  int fd = -1;
  int fd_count = 0;
  int fds[4] = {-1, -1, -1, -1};
  pacc_msg_t* msg_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
  create_bo msg_bos[4]{};
  size_t cma_size = 0;
  size_t budget = 0;
  size_t used = 0;
  int64_t next_handle = 1;
  std::unordered_map<int64_t, Layer> layers;
  std::mutex mutex;
  // Keep legacy handle weights alive through a device call and CPU fallback.
  std::shared_mutex weight_mutex;
};

Context& context();
bool ensure_context();
bool is_available();
at::Tensor allocate_packed_bf16(int64_t tiles, int64_t k);
bool try_packed_bf16(const at::Tensor& x, const at::Tensor& weight, int64_t n,
                     const std::optional<at::Tensor>& bias, at::Tensor& out);
int64_t pack_weight(const at::Tensor& weight);
std::optional<Layer> get_layer(int64_t handle);
void release_weight(int64_t handle);
void run_linear(const at::Tensor& x, int64_t handle,
                const std::optional<at::Tensor>& bias, at::Tensor& out);
std::vector<int64_t> cma_info();

}  // namespace vllm_pacc
