// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#if defined(__riscv_zvfbfwma)
#include <ATen/ATen.h>

#include <cstdint>
#include <memory>

#include "cpu/riscv/qwen_lossless_ffn.h"

namespace vllm::riscv {

struct MoeLosslessEntry {
  LosslessExpertGateUp gate_up;
  LosslessExpertDown down;
  int64_t experts = 0;
  int64_t hidden = 0;
  int64_t inter = 0;
};

int64_t pack_moe_lossless(const at::Tensor& w13, const at::Tensor& w2);
std::shared_ptr<const MoeLosslessEntry> get_moe_lossless(int64_t handle);
void unpack_moe_lossless(int64_t handle, at::Tensor& out_w13,
                         at::Tensor& out_w2);
void unpack_moe_lossless_active(int64_t handle, at::Tensor& out_w13,
                                at::Tensor& out_w2,
                                const at::Tensor& active_experts);

}  // namespace vllm::riscv
#endif
