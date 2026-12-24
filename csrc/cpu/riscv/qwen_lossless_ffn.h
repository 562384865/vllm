// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#if defined(__riscv_zvfbfwma)

#include <ATen/core/Tensor.h>

#include <optional>

#include "cpu/riscv/lossless_bf16_gemv.h"

namespace vllm::riscv {

using LosslessExpertGateUp = std::vector<LosslessBf16Gemv>;
using LosslessExpertDown = std::vector<LosslessBf16Gemv>;

std::optional<at::Tensor> try_qwen_top8_lossless_weights(
    const at::Tensor& x, const at::Tensor& gate_w, const at::Tensor& shared_gu_w,
    const at::Tensor& shared_down_w, const at::Tensor& shared_gate_w,
    const at::Tensor& w13, const at::Tensor& w2,
    const LosslessExpertGateUp* gate_up, const LosslessExpertDown* down,
    const LosslessBf16Gemv* shared_gate_up = nullptr,
    const LosslessBf16Gemv* shared_down = nullptr);

std::optional<at::Tensor> try_qwen_top8_lossless_down(
    const at::Tensor& x, const at::Tensor& gate_w, const at::Tensor& shared_gu_w,
    const at::Tensor& shared_down_w, const at::Tensor& shared_gate_w,
    const at::Tensor& w13, const at::Tensor& w2, const LosslessExpertDown& down);

}  // namespace vllm::riscv
#endif
