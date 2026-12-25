// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "cpu/riscv/moe_lossless_primary.h"

#include <ATen/Parallel.h>
#include <torch/library.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace vllm::riscv {
namespace {

std::mutex g_moe_lossless_mutex;
std::unordered_map<int64_t, std::shared_ptr<const MoeLosslessEntry>>
    g_moe_lossless_entries;
std::atomic<int64_t> g_moe_lossless_next{1};

constexpr int64_t kExperts = 256;
constexpr int64_t kHidden = 2048;
constexpr int64_t kInter = 512;
constexpr int64_t kTile = kPackTile;

const uint16_t* bf16_data(const at::Tensor& tensor) {
  return reinterpret_cast<const uint16_t*>(
      tensor.const_data_ptr<at::BFloat16>());
}

}  // namespace

int64_t pack_moe_lossless(const at::Tensor& w13, const at::Tensor& w2) {
  TORCH_CHECK(w13.is_cpu() && w2.is_cpu() && w13.is_contiguous() &&
                  w2.is_contiguous() &&
                  w13.scalar_type() == at::kBFloat16 &&
                  w2.scalar_type() == at::kBFloat16,
              "Lossless primary MoE expects contiguous CPU BF16 weights");
  TORCH_CHECK(w13.sizes() == at::IntArrayRef({kExperts, 2 * kInter, kHidden}),
              "Unexpected w13 shape for primary lossless MoE");
  TORCH_CHECK(w2.sizes() == at::IntArrayRef({kExperts, kHidden, kInter}),
              "Unexpected w2 shape for primary lossless MoE");

  auto entry = std::make_shared<MoeLosslessEntry>();
  entry->experts = kExperts;
  entry->hidden = kHidden;
  entry->inter = kInter;
  entry->gate_up.reserve(kExperts);
  entry->down.reserve(kExperts);
  for (int64_t expert = 0; expert < kExperts; ++expert) {
    entry->gate_up.emplace_back(kHidden, 2 * kInter);
    entry->down.emplace_back(kInter, kHidden);
  }

  const auto* source13 = bf16_data(w13);
  const auto* source2 = bf16_data(w2);
  const int64_t tiles13 = (2 * kInter) / kTile;
  const int64_t tiles2 = kHidden / kTile;
  at::parallel_for(0, kExperts * tiles13, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = task / tiles13;
      const int64_t col = (task % tiles13) * kTile;
      entry->gate_up[expert].pack_moe_tile(
          source13 + expert * (2 * kInter) * kHidden, col);
    }
  });
  at::parallel_for(0, kExperts * tiles2, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = task / tiles2;
      const int64_t col = (task % tiles2) * kTile;
      entry->down[expert].pack_moe_tile(
          source2 + expert * kHidden * kInter, col);
    }
  });

  for (auto& expert : entry->gate_up) expert.finish_pack();
  for (auto& expert : entry->down) expert.finish_pack();
  const int64_t handle = g_moe_lossless_next.fetch_add(1);
  {
    std::lock_guard<std::mutex> lock(g_moe_lossless_mutex);
    g_moe_lossless_entries.emplace(handle, entry);
  }
  return handle;
}

std::shared_ptr<const MoeLosslessEntry> get_moe_lossless(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_moe_lossless_mutex);
  const auto it = g_moe_lossless_entries.find(handle);
  TORCH_CHECK(it != g_moe_lossless_entries.end(),
              "Invalid primary lossless MoE handle");
  return it->second;
}

void unpack_moe_lossless(int64_t handle, at::Tensor& out_w13,
                         at::Tensor& out_w2) {
  const auto entry = get_moe_lossless(handle);
  TORCH_CHECK(out_w13.is_cpu() && out_w13.is_contiguous() &&
                  out_w13.scalar_type() == at::kBFloat16 &&
                  out_w13.sizes() ==
                      at::IntArrayRef({kExperts, 2 * kInter, kHidden}),
              "Unexpected w13 workspace for primary lossless MoE");
  TORCH_CHECK(out_w2.is_cpu() && out_w2.is_contiguous() &&
                  out_w2.scalar_type() == at::kBFloat16 &&
                  out_w2.sizes() == at::IntArrayRef({kExperts, kHidden, kInter}),
              "Unexpected w2 workspace for primary lossless MoE");
  auto* dst13 = reinterpret_cast<uint16_t*>(out_w13.mutable_data_ptr());
  auto* dst2 = reinterpret_cast<uint16_t*>(out_w2.mutable_data_ptr());
  const int64_t tiles13 = (2 * kInter) / kTile;
  const int64_t tiles2 = kHidden / kTile;
  at::parallel_for(0, kExperts * tiles13, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = task / tiles13;
      const int64_t col = (task % tiles13) * kTile;
      entry->gate_up[expert].unpack_tile(
          dst13 + expert * (2 * kInter) * kHidden, col);
    }
  });
  at::parallel_for(0, kExperts * tiles2, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = task / tiles2;
      const int64_t col = (task % tiles2) * kTile;
      entry->down[expert].unpack_tile(dst2 + expert * kHidden * kInter, col);
    }
  });
}

void unpack_moe_lossless_active(int64_t handle, at::Tensor& out_w13,
                                at::Tensor& out_w2,
                                const at::Tensor& active_experts) {
  const auto entry = get_moe_lossless(handle);
  TORCH_CHECK(out_w13.is_cpu() && out_w13.is_contiguous() &&
                  out_w13.scalar_type() == at::kBFloat16 &&
                  out_w13.sizes() ==
                      at::IntArrayRef({kExperts, 2 * kInter, kHidden}),
              "Unexpected w13 workspace for primary lossless MoE");
  TORCH_CHECK(out_w2.is_cpu() && out_w2.is_contiguous() &&
                  out_w2.scalar_type() == at::kBFloat16 &&
                  out_w2.sizes() == at::IntArrayRef({kExperts, kHidden, kInter}),
              "Unexpected w2 workspace for primary lossless MoE");
  TORCH_CHECK(active_experts.is_cpu() && active_experts.dim() == 1 &&
                  active_experts.is_contiguous() &&
                  (active_experts.scalar_type() == at::kInt ||
                   active_experts.scalar_type() == at::kLong),
              "active_experts must be a contiguous CPU int32/int64 vector");
  const int64_t count = active_experts.numel();
  TORCH_CHECK(count > 0, "active_experts must not be empty");
  const int32_t* ids32 = active_experts.scalar_type() == at::kInt
                             ? active_experts.const_data_ptr<int32_t>()
                             : nullptr;
  const int64_t* ids64 = active_experts.scalar_type() == at::kLong
                             ? active_experts.const_data_ptr<int64_t>()
                             : nullptr;
  const auto id_at = [&](int64_t i) -> int64_t {
    return ids32 ? static_cast<int64_t>(ids32[i]) : ids64[i];
  };
  for (int64_t i = 0; i < count; ++i) {
    const int64_t id = id_at(i);
    TORCH_CHECK(id >= 0 && id < kExperts, "active expert id out of range");
  }
  auto* dst13 = reinterpret_cast<uint16_t*>(out_w13.mutable_data_ptr());
  auto* dst2 = reinterpret_cast<uint16_t*>(out_w2.mutable_data_ptr());
  const int64_t tiles13 = (2 * kInter) / kTile;
  const int64_t tiles2 = kHidden / kTile;
  at::parallel_for(0, count * tiles13, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = id_at(task / tiles13);
      const int64_t col = (task % tiles13) * kTile;
      entry->gate_up[expert].unpack_tile(
          dst13 + expert * (2 * kInter) * kHidden, col);
    }
  });
  at::parallel_for(0, count * tiles2, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = id_at(task / tiles2);
      const int64_t col = (task % tiles2) * kTile;
      entry->down[expert].unpack_tile(dst2 + expert * kHidden * kInter, col);
    }
  });
}

}  // namespace vllm::riscv

TORCH_LIBRARY_FRAGMENT(_C, moe_lossless_primary_ops) {
  moe_lossless_primary_ops.def(
      "riscv_pack_moe_lossless(Tensor w13, Tensor w2) -> int");
  moe_lossless_primary_ops.impl("riscv_pack_moe_lossless",
                                c10::DispatchKey::CPU,
                                &vllm::riscv::pack_moe_lossless);
  moe_lossless_primary_ops.def(
      "riscv_unpack_moe_lossless(int handle, Tensor(a!) w13, "
      "Tensor(b!) w2) -> ()");
  moe_lossless_primary_ops.impl("riscv_unpack_moe_lossless",
                                c10::DispatchKey::CPU,
                                &vllm::riscv::unpack_moe_lossless);
  moe_lossless_primary_ops.def(
      "riscv_unpack_moe_lossless_active(int handle, Tensor(a!) w13, "
      "Tensor(b!) w2, Tensor active_experts) -> ()");
  moe_lossless_primary_ops.impl("riscv_unpack_moe_lossless_active",
                                c10::DispatchKey::CPU,
                                &vllm::riscv::unpack_moe_lossless_active);
}
