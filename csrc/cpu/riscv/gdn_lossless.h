// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#if defined(__riscv_zvfbfwma)

#include <ATen/core/Tensor.h>

#include <optional>

#include "cpu/riscv/lossless_bf16_gemv.h"

namespace vllm::riscv::gdn {

struct LosslessWeights {
  LosslessBf16Gemv qkvz{2048, 12288};
  LosslessBf16Gemv output{4096, 2048};
};

std::optional<at::Tensor> decode_layer_lossless(
    const at::Tensor& hidden, const at::Tensor& qkvz_weight,
    const at::Tensor& ba_weight, const at::Tensor& conv_weight,
    const at::Tensor& conv_cache, at::Tensor& ssm_state, const at::Tensor& slots,
    const at::Tensor& starts, const at::Tensor& A_log, const at::Tensor& dt_bias,
    const at::Tensor& norm, double epsilon, int64_t activation,
    const at::Tensor& projection_weight, bool conv_dim_first,
    const LosslessWeights& lossless);

}  // namespace vllm::riscv::gdn
#endif
