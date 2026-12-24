// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <riscv_vector.h>

namespace vllm::riscv {

inline void sigmoid_gate_bf16_row(const __bf16* v, const uint16_t* g,
                                 const uint16_t* lut, __bf16* result,
                                 int64_t width) {
  for (int64_t col = 0; col < width;) {
    const auto vl = __riscv_vsetvl_e16m2(width - col);
    const auto bits = __riscv_vle16_v_u16m2(g + col, vl);
    const auto indices = __riscv_vwaddu_vv_u32m4(bits, bits, vl);
    const auto sigmoid = __riscv_vluxei32_v_u16m2(lut, indices, vl);
    const auto a = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(v + col, vl), vl);
    const auto sigmoid_bits =
        __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(sigmoid, vl), 16, vl);
    const auto b = __riscv_vreinterpret_v_u32m4_f32m4(sigmoid_bits);
    const auto product = __riscv_vfmul_vv_f32m4(a, b, vl);
    __riscv_vse16_v_bf16m2(
        result + col, __riscv_vfncvtbf16_f_f_w_bf16m2(product, vl), vl);
    col += vl;
  }
}

}  // namespace vllm::riscv
