// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>

#if defined(__riscv_zvfbfmin)
namespace vllm::riscv {

// The caller owns the BF16 buffers. An exact residual/residual_out alias is allowed.
void residual_rms_norm_bf16_row(const __bf16* input, const __bf16* residual,
                                const float* weight, __bf16* output,
                                __bf16* residual_out, int64_t width,
                                float epsilon);

}  // namespace vllm::riscv
#endif
