// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <riscv_vector.h>

#include <cstddef>
#include <cstdint>

namespace vllm::riscv::gdn {

inline constexpr int kHeadDim = 128;

inline vfloat32m8_t load_bf16(const uint16_t* input, size_t vl) {
  auto bits = __riscv_vle16_v_u16m4(input, vl);
  auto wide = __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(bits, vl), 16, vl);
  return __riscv_vreinterpret_v_u32m8_f32m8(wide);
}

inline void store_bf16(uint16_t* out, vfloat32m8_t value, size_t vl) {
  auto bits = __riscv_vreinterpret_v_f32m8_u32m8(value);
  auto rounded = __riscv_vnclipu_wx_u16m4(bits, 16, __RISCV_VXRM_RNE, vl);
  auto nan = __riscv_vmfne_vv_f32m8_b4(value, value, vl);
  __riscv_vse16_v_u16m4(out, __riscv_vmerge_vxm_u16m4(rounded, 0x7fc0, nan, vl),
                        vl);
}

// One head in [K, V] order. The state recurrence keeps the original FP32
// order; the output accumulates q^T(decay*s) in the first pass and adds
// (q.k)*delta, avoiding a second output dependency in the state pass.
inline void update_head(const float* q, const float* k, const uint16_t* v,
                        float decay, float beta, float scale, float* state,
                        uint16_t* out) {
  float qk = 0.0f;
  for (int row = 0; row < kHeadDim; ++row) qk += q[row] * k[row];
  for (int col = 0; col < kHeadDim;) {
    const size_t vl = __riscv_vsetvl_e32m8(kHeadDim - col);
    auto prediction = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    auto qdot = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    for (int row = 0; row < kHeadDim; ++row) {
      auto s = __riscv_vle32_v_f32m8(state + row * kHeadDim + col, vl);
      s = __riscv_vfmul_vf_f32m8(s, decay, vl);
      prediction = __riscv_vfmacc_vf_f32m8(prediction, k[row], s, vl);
      qdot = __riscv_vfmacc_vf_f32m8(qdot, q[row], s, vl);
    }
    auto delta = __riscv_vfsub_vv_f32m8(load_bf16(v + col, vl), prediction, vl);
    delta = __riscv_vfmul_vf_f32m8(delta, beta, vl);
    auto output = __riscv_vfmul_vf_f32m8(delta, qk, vl);
    output = __riscv_vfadd_vv_f32m8(output, qdot, vl);
    output = __riscv_vfmul_vf_f32m8(output, scale, vl);

    for (int row = 0; row < kHeadDim; ++row) {
      auto* dst = state + row * kHeadDim + col;
      auto s = __riscv_vle32_v_f32m8(dst, vl);
      auto correction = __riscv_vfmul_vf_f32m8(delta, k[row], vl);
      s = __riscv_vfmacc_vf_f32m8(correction, decay, s, vl);
      __riscv_vse32_v_f32m8(dst, s, vl);
    }
    store_bf16(out + col, output, vl);
    col += vl;
  }
}

}  // namespace vllm::riscv::gdn
