// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "cpu/cpu_types_riscv.hpp"

namespace vllm::riscv {

// Leave the output untouched when the row needs the reference BF16 softmax.
inline bool softmax_moe_top8_bf16(const uint16_t* selected, float* weights) {
  constexpr int kLanes = 8;
  constexpr uint32_t kMidpoint = 0x8000;
  constexpr uint32_t kGuard = 1024;
  if (std::fegetround() != FE_TONEAREST) {
    return false;
  }

  using vec_op::BF16Vec8;
  using vec_op::FP32Vec8;
  const FP32Vec8 logits{BF16Vec8(selected)};
  const auto neg_inf = __riscv_vfmv_s_f_f32m1(-INFINITY, 1);
  const auto max_lane = RVVI3(__riscv_vfredmax_vs_f32, LMUL_256, _f32m1)(
      logits.reg, neg_inf, kLanes);
  const FP32Vec8 shifted = logits - FP32Vec8(__riscv_vfmv_f_s_f32m1_f32(max_lane));
  // This range keeps the approximated exponent and probabilities normal.
  const auto bounded = RVVIB(__riscv_vmfge_vf_f32, LMUL_256, BOOL_256)(
      shifted.reg, -80.0f, kLanes);
  if (RVVI(__riscv_vcpop_m_, BOOL_256)(bounded, kLanes) == kLanes) {
    const FP32Vec8 exponents = shifted.exp();
    const auto zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    const auto sum_lane = RVVI3(__riscv_vfredosum_vs_f32, LMUL_256, _f32m1)(
        exponents.reg, zero, kLanes);
    const float inverse = 1.0f / __riscv_vfmv_f_s_f32m1_f32(sum_lane);
    const FP32Vec8 probs = exponents * FP32Vec8(inverse);
    const auto bits = RVVI4(__riscv_vreinterpret_v_f32, LMUL_256, _u32,
                            LMUL_256)(probs.reg);
    const auto fraction = RVVI(__riscv_vand_vx_u32, LMUL_256)(bits, 0xffff, kLanes);
    const auto distance = RVVI(__riscv_vsub_vx_u32, LMUL_256)(
        fraction, kMidpoint - kGuard, kLanes);
    const auto away = RVVIB(__riscv_vmsgtu_vx_u32, LMUL_256, BOOL_256)(
        distance, 2 * kGuard, kLanes);
    if (RVVI(__riscv_vcpop_m_, BOOL_256)(away, kLanes) == kLanes) {
      FP32Vec8(BF16Vec8(probs)).save(weights);
      return true;
    }
  }

  // Exact scalar BF16 softmax matching the reference ATen path:
  // float(max), expf, ordered float sum, reciprocal multiply, RNE BF16.
  float x[kLanes];
  float mx = -INFINITY;
  for (int i = 0; i < kLanes; ++i) {
    const uint32_t bits = static_cast<uint32_t>(selected[i]) << 16;
    std::memcpy(&x[i], &bits, 4);
    if (!std::isfinite(x[i])) return false;
    if (x[i] > mx) mx = x[i];
  }
  float e[kLanes];
  float sum = 0.0f;
  for (int i = 0; i < kLanes; ++i) {
    e[i] = std::exp(x[i] - mx);
    sum += e[i];
  }
  const float inverse = 1.0f / sum;
  for (int i = 0; i < kLanes; ++i) {
    const float prob = e[i] * inverse;
    uint32_t bits;
    std::memcpy(&bits, &prob, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return false;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    const uint32_t widened = (bits & 0xffff0000u);
    std::memcpy(&weights[i], &widened, 4);
  }
  return true;
}

}  // namespace vllm::riscv
