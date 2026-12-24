// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>

namespace vllm_pacc {

void epilogue_bf16(
    const float* c,
    const float* bias,
    uint16_t* out,
    int64_t m,
    int64_t n);

void epilogue_f16(
    const float* c,
    const float* bias,
    uint16_t* out,
    int64_t m,
    int64_t n);

void epilogue_f32(
    const float* c,
    const float* bias,
    float* out,
    int64_t m,
    int64_t n);

void swiglu_f32(
    int64_t n,
    const float* gate,
    const float* up,
    float* out);

void swiglu_bf16(int64_t n, const float* gate, const float* up, uint16_t* out);

void add_f32(
    int64_t n,
    float* dst,
    const float* a,
    const float* b);

}  // namespace vllm_pacc
