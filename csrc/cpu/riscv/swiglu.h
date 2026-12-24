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
  int64_t i = 0;
  using Vec = vec_op::FP32Vec16;
  if (std::fegetround() == FE_TONEAREST) {
    namespace lut = vllm::riscv::sigmoid_lut;
    const auto& sigmoid_table = lut::table();
    const Vec one(1.0f);
    const Vec grid_scale(static_cast<float>(lut::kStepsPerUnit));
    const Vec negative_step(-1.0f / lut::kStepsPerUnit);
    const Vec min_gate(-lut::kMaxInput);
    const Vec max_gate(lut::kMaxInput);
    for (; i + lanes <= n; i += lanes) {
      const Vec g(gate + i);
      const Vec probe = g.clamp(min_gate, max_gate);
      const auto converted = RVVI(__riscv_vfcvt_x_f_v_i32, LMUL_512)(
          (probe * grid_scale).reg, lanes);
      // Bound the integer offsets before gathering from the sigmoid table.
      const auto cell = RVVI(__riscv_vmin_vx_i32, LMUL_512)(
          RVVI(__riscv_vmax_vx_i32, LMUL_512)(converted, -lut::kRadius, lanes),
          lut::kRadius, lanes);
      const Vec grid_point(
          RVVI(__riscv_vfcvt_f_x_v_f32, LMUL_512)(cell, lanes));
      const auto index =
          RVVI(__riscv_vadd_vx_i32, LMUL_512)(cell, lut::kRadius, lanes);
      const auto bytes = RVVI(__riscv_vsll_vx_u32, LMUL_512)(
          RVVI4(__riscv_vreinterpret_v_i32, LMUL_512, _u32, LMUL_512)(index), 2,
          lanes);
      const Vec at_grid(RVVI(__riscv_vluxei32_v_f32, LMUL_512)(
          sigmoid_table.data(), bytes, lanes));
      // Keep the gather destination and its offsets in distinct registers.
      asm volatile("" : : "vr"(bytes), "vr"(at_grid.reg));
      const auto offset = probe.fma(grid_point, negative_step);
      const auto sigmoid = at_grid.fma(offset, at_grid * (one - at_grid));
      const auto silu = g * sigmoid;
      const Vec u(up + i);
      const Vec value = silu * u;

      // The nearest grid point is at most 1/256 away, and sigmoid'' is
      // bounded in magnitude by sigmoid. Fall back within 512 FP32 ULPs
      // of a BF16 midpoint to preserve rounding.
      constexpr uint32_t midpoint = 0x8000;
      constexpr uint32_t guard = 128;
      const auto bits = RVVI4(__riscv_vreinterpret_v_f32, LMUL_512, _u32,
                              LMUL_512)(value.reg);
      const auto fraction =
          RVVI(__riscv_vand_vx_u32, LMUL_512)(bits, 0xffff, lanes);
      const auto distance = RVVI(__riscv_vsub_vx_u32, LMUL_512)(
          fraction, midpoint - guard, lanes);
      const auto away_from_midpoint =
          RVVIB(__riscv_vmsgtu_vx_u32, LMUL_512, BOOL_512)(distance, 2 * guard,
                                                           lanes);
      const auto bounded_gate = RVVIB(__riscv_vmfle_vf_f32, LMUL_512, BOOL_512)(
          g.abs().reg, lut::kMaxInput, lanes);
      const auto normal_silu = RVVIB(__riscv_vmfge_vf_f32, LMUL_512, BOOL_512)(
          silu.abs().reg, 0x1p-126f, lanes);
      const auto magnitude = value.abs();
      const auto normal_output =
          RVVIB(__riscv_vmfge_vf_f32, LMUL_512, BOOL_512)(magnitude.reg,
                                                          0x1p-126f, lanes);
      const auto finite_output =
          RVVIB(__riscv_vmflt_vf_f32, LMUL_512, BOOL_512)(magnitude.reg,
                                                          INFINITY, lanes);
      // Safely below the first BF16 rounding midpoint, even a relative
      // interpolation error or FP32 underflow leaves the BF16 signed zero.
      const auto rounds_to_zero =
          RVVIB(__riscv_vmflt_vf_f32, LMUL_512, BOOL_512)(magnitude.reg,
                                                          0x1p-135f, lanes);
      const auto normal_inputs =
          RVVI(__riscv_vmand_mm_, BOOL_512)(bounded_gate, normal_silu, lanes);
      const auto normal_result = RVVI(__riscv_vmand_mm_, BOOL_512)(
          normal_output, finite_output, lanes);
      const auto checked_result = RVVI(__riscv_vmand_mm_, BOOL_512)(
          normal_result, away_from_midpoint, lanes);
      const auto result_or_zero = RVVI(__riscv_vmor_mm_, BOOL_512)(
          checked_result, rounds_to_zero, lanes);
      const auto safe = RVVI(__riscv_vmand_mm_, BOOL_512)(
          normal_inputs, result_or_zero, lanes);
      vec_op::BF16Vec16(value).save(out + i);
      if (RVVI(__riscv_vcpop_m_, BOOL_512)(safe, lanes) != lanes) {
        uint8_t mask[2];
        RVVI(__riscv_vsm_v_, BOOL_512)(mask, safe, lanes);
        unsigned exceptional =
            (mask[0] | (static_cast<unsigned>(mask[1]) << 8)) ^ 0xffff;
        while (exceptional) {
          const int lane = std::countr_zero(exceptional);
          store_exact(i + lane);
          exceptional &= exceptional - 1;
        }
      }
    }
  }
  return i;
}

}  // namespace vllm::riscv
