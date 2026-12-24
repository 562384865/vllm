// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

namespace vllm::riscv {

inline vfloat32m8_t reduce_moe_columns(const float* const* rows,
                                       const float* weights, int64_t topk,
                                       int64_t col, size_t vl) {
  auto acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
  for (int64_t slot = 0; slot < topk; ++slot) {
    if (const float* src = rows[slot]) {
      acc = __riscv_vfmacc_vf_f32m8(
          acc, weights ? weights[slot] : 1.0f,
          __riscv_vle32_v_f32m8(src + col, vl), vl);
    }
  }
  return acc;
}

#if defined(__riscv_zvfbfmin)
inline vuint16m4_t round_moe_bf16(vfloat32m8_t value, size_t vl) {
  const auto bits = __riscv_vreinterpret_v_f32m8_u32m8(value);
  const auto rounded = __riscv_vnclipu_wx_u16m4(bits, 16, __RISCV_VXRM_RNE, vl);
  const auto nan = __riscv_vmfne_vv_f32m8_b4(value, value, vl);
  return __riscv_vmerge_vxm_u16m4(rounded, 0x7fc0, nan, vl);
}

inline vfloat32m8_t widen_moe_bf16(vuint16m4_t value, size_t vl) {
  const auto bits = __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(value, vl),
                                         16, vl);
  return __riscv_vreinterpret_v_u32m8_f32m8(bits);
}

inline void scale_moe_bf16(uint16_t* values, int64_t cols, float scale) {
  for (int64_t col = 0; col < cols;) {
    const size_t vl = __riscv_vsetvl_e32m8(cols - col);
    const auto x = widen_moe_bf16(__riscv_vle16_v_u16m4(values + col, vl), vl);
    const auto scaled = __riscv_vfmul_vf_f32m8(x, scale, vl);
    __riscv_vse16_v_u16m4(values + col, round_moe_bf16(scaled, vl), vl);
    col += vl;
  }
}

inline void reduce_moe_add_bf16(const float* const* rows, const float* weights,
                               int64_t topk, int64_t begin, int64_t end,
                               const uint16_t* shared, uint16_t* out) {
  for (int64_t col = begin; col < end;) {
    const size_t vl = __riscv_vsetvl_e32m8(end - col);
    const auto acc = reduce_moe_columns(rows, weights, topk, col, vl);
    const auto routed = widen_moe_bf16(round_moe_bf16(acc, vl), vl);
    const auto add = shared
        ? widen_moe_bf16(__riscv_vle16_v_u16m4(shared + col, vl), vl)
        : __riscv_vfmv_v_f_f32m8(0.0f, vl);
    const auto result = __riscv_vfadd_vv_f32m8(routed, add, vl);
    __riscv_vse16_v_u16m4(out + col, round_moe_bf16(result, vl), vl);
    col += vl;
  }
}

inline void reduce_moe_bf16(const float* const* rows, const float* weights,
                           int64_t topk, int64_t hidden, uint16_t* out) {
  const size_t vlmax = __riscv_vsetvlmax_e32m8();
  int64_t col = 0;
  for (; col + 2 * static_cast<int64_t>(vlmax) <= hidden;
       col += 2 * static_cast<int64_t>(vlmax)) {
    const size_t vl = vlmax;
    auto acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    auto acc1 = acc0;
    for (int64_t slot = 0; slot < topk; ++slot) {
      if (const float* src = rows[slot]) {
        const float w = weights ? weights[slot] : 1.0f;
        const auto x0 = __riscv_vle32_v_f32m8(src + col, vl);
        const auto x1 = __riscv_vle32_v_f32m8(src + col + vl, vl);
        acc0 = __riscv_vfmacc_vf_f32m8(acc0, w, x0, vl);
        acc1 = __riscv_vfmacc_vf_f32m8(acc1, w, x1, vl);
      }
    }
    const auto p0 = __riscv_vfncvtbf16_f_f_w_bf16m4(acc0, vl);
    const auto p1 = __riscv_vfncvtbf16_f_f_w_bf16m4(acc1, vl);
    __riscv_vse16_v_bf16m4(reinterpret_cast<__bf16*>(out + col), p0, vl);
    __riscv_vse16_v_bf16m4(reinterpret_cast<__bf16*>(out + col + vl), p1, vl);
  }
  for (; col < hidden;) {
    const size_t vl = __riscv_vsetvl_e32m8(hidden - col);
    const auto acc = reduce_moe_columns(rows, weights, topk, col, vl);
    const auto packed = __riscv_vfncvtbf16_f_f_w_bf16m4(acc, vl);
    __riscv_vse16_v_bf16m4(reinterpret_cast<__bf16*>(out + col), packed, vl);
    col += vl;
  }
}
#endif

}  // namespace vllm::riscv
