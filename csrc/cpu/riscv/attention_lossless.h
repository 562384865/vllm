// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#if defined(__riscv_zvfbfwma)

#include <ATen/core/Tensor.h>

#include <optional>
#include <tuple>

#include "cpu/riscv/lossless_bf16_gemv.h"

namespace vllm::riscv::attn {

struct LosslessWeights {
  LosslessBf16Gemv qkv{2048, 9216};
  LosslessBf16Gemv output{4096, 2048};
};

using OptionalTensor = std::optional<at::Tensor>;
using OptionalQkv = std::tuple<OptionalTensor, OptionalTensor, OptionalTensor,
                               OptionalTensor>;

OptionalQkv project_decode_qkv(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& cache, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double epsilon, at::IntArrayRef sections, bool interleaved,
    const LosslessBf16Gemv* qkv_lossless);

OptionalTensor sigmoid_gate_project(
    const at::Tensor& x, const at::Tensor& gate, const at::Tensor& packed,
    const LosslessBf16Gemv* output_lossless);

std::tuple<OptionalTensor, OptionalTensor> decode_paged_attention(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& rope_cache, const at::Tensor& q_weight,
    const at::Tensor& k_weight, double epsilon, at::IntArrayRef sections,
    bool interleaved, at::Tensor& kv_cache, const at::Tensor& slot,
    const at::Tensor& query_start, const at::Tensor& seq_lens,
    const at::Tensor& block_table, const at::Tensor& scheduler_metadata,
    double scale, int64_t sliding_window, const LosslessBf16Gemv* qkv_lossless);

}  // namespace vllm::riscv::attn
#endif
