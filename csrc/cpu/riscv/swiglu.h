// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <bit>
#include <cfenv>
#include <cstdint>

#include "cpu/cpu_types_riscv.hpp"
#include "sigmoid_lut.h"

namespace vllm::riscv {

// Return the number of columns processed so the caller can handle the tail.
template <typename StoreExact>
inline int64_t swiglu_bf16_rvv(int64_t n, const float* gate, const float* up,
                               uint16_t* out, StoreExact store_exact) {
  constexpr int64_t lanes = 16;
  constexpr uint32_t kGuard = 128;
  int64_t i = 0;
  if (std::fegetround() != FE_TONEAREST) return i;
  namespace lut = vllm::riscv::sigmoid_lut;
  const float* table = lut::table().data();
  const float grid_scale = static_cast<float>(lut::kStepsPerUnit);
  const float inv_grid_scale = 1.0f / grid_scale;
  for (; i + lanes <= n; i += lanes) {
    const size_t vl = static_cast<size_t>(lanes);
    auto g = __riscv_vle32_v_f32m4(gate + i, vl);
    auto u = __riscv_vle32_v_f32m4(up + i, vl);
    auto gp = __riscv_vfmin_vf_f32m4(
        __riscv_vfmax_vf_f32m4(g, -static_cast<float>(lut::kMaxInput), vl),
        static_cast<float>(lut::kMaxInput), vl);
    auto grid = __riscv_vfmul_vf_f32m4(gp, grid_scale, vl);
    auto cell = __riscv_vfcvt_x_f_v_i32m4(grid, vl);
    auto c = __riscv_vmax_vx_i32m4(
        __riscv_vmin_vx_i32m4(cell, lut::kRadius, vl), -lut::kRadius, vl);
    auto cf = __riscv_vfcvt_f_x_v_f32m4(c, vl);
    auto grid_point = __riscv_vfmul_vf_f32m4(cf, inv_grid_scale, vl);
    auto offset = __riscv_vfsub_vv_f32m4(g, grid_point, vl);
    auto bytes = __riscv_vsll_vx_u32m4(
        __riscv_vreinterpret_v_i32m4_u32m4(
            __riscv_vadd_vx_i32m4(c, lut::kRadius, vl)),
        2, vl);
    auto at = __riscv_vluxei32_v_f32m4(table, bytes, vl);
    auto one_minus =
        __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(at, 1.0f, vl), -1.0f, vl);
    auto deriv = __riscv_vfmul_vv_f32m4(at, one_minus, vl);
    auto sig = __riscv_vfmacc_vv_f32m4(at, offset, deriv, vl);
    auto silu = __riscv_vfmul_vv_f32m4(g, sig, vl);
    auto val = __riscv_vfmul_vv_f32m4(silu, u, vl);
    auto packed = __riscv_vfncvtbf16_f_f_w_bf16m2(val, vl);
    __riscv_vse16_v_bf16m2(reinterpret_cast<__bf16*>(out + i), packed, vl);

    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(val);
    auto frac = __riscv_vand_vx_u32m4(bits, 0xffff, vl);
    auto dist = __riscv_vsub_vx_u32m4(frac, 0x8000 - kGuard, vl);
    auto mid = __riscv_vmsgtu_vx_u32m4_b8(dist, 2 * kGuard, vl);
    auto gmag = __riscv_vfabs_v_f32m4(g, vl);
    auto gsmall =
        __riscv_vmfle_vf_f32m4_b8(gmag, static_cast<float>(lut::kMaxInput) - 0.1f, vl);
    auto umag = __riscv_vfabs_v_f32m4(u, vl);
    auto ufinite = __riscv_vmflt_vf_f32m4_b8(umag, INFINITY, vl);
    auto mag = __riscv_vfabs_v_f32m4(val, vl);
    auto normal = __riscv_vmfge_vf_f32m4_b8(mag, 0x1p-126f, vl);
    auto finite = __riscv_vmflt_vf_f32m4_b8(mag, INFINITY, vl);
    auto safe = __riscv_vmand_mm_b8(mid, gsmall, vl);
    safe = __riscv_vmand_mm_b8(safe, ufinite, vl);
    safe = __riscv_vmand_mm_b8(safe, normal, vl);
    safe = __riscv_vmand_mm_b8(safe, finite, vl);
    if (__riscv_vcpop_m_b8(safe, vl) != lanes) {
      uint16_t mask16 = 0;
      __riscv_vsm_v_b8(reinterpret_cast<uint8_t*>(&mask16), safe, vl);
      unsigned bad = (~static_cast<unsigned>(mask16)) & 0xffffu;
      while (bad) {
        const int lane = std::countr_zero(bad);
        store_exact(i + lane);
        bad &= bad - 1;
      }
    }
  }
  return i;
}

}  // namespace vllm::riscv
