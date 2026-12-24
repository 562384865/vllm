// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <riscv_vector.h>

#include "cpu/riscv/packed_bf16.h"

namespace vllm::riscv {

#if defined(__riscv_zvfbfwma)
inline constexpr int64_t kNarrowBf16Tile = 8;

// Read [K, 8] BF16 weights and preserve local_pack's 16 ordered K segments.
inline void packed_outer8_2048(const uint16_t* input, const uint16_t* weight,
                               uint16_t* output) {
  constexpr int64_t k = 2048;
  constexpr int64_t kStep = k / 16;
  constexpr int64_t cols = kNarrowBf16Tile;
  const auto* x = reinterpret_cast<const __bf16*>(input);
  const auto* w = reinterpret_cast<const __bf16*>(weight);
  auto sum = __riscv_vfmv_v_f_f32m2(0.0f, cols);
  for (int64_t first = 0; first < k; first += kStep) {
    auto a0 = __riscv_vfmv_v_f_f32m2(0.0f, cols);
    auto a1 = __riscv_vfmv_v_f_f32m2(0.0f, cols);
    auto a2 = __riscv_vfmv_v_f_f32m2(0.0f, cols);
    auto a3 = __riscv_vfmv_v_f_f32m2(0.0f, cols);
    for (int64_t i = first; i < first + kStep; i += 4) {
      const auto r0 = __riscv_vle16_v_bf16m1(w + (i + 0) * cols, cols);
      const auto r1 = __riscv_vle16_v_bf16m1(w + (i + 1) * cols, cols);
      const auto r2 = __riscv_vle16_v_bf16m1(w + (i + 2) * cols, cols);
      const auto r3 = __riscv_vle16_v_bf16m1(w + (i + 3) * cols, cols);
      a0 = __riscv_vfwmaccbf16_vf_f32m2(a0, x[i + 0], r0, cols);
      a1 = __riscv_vfwmaccbf16_vf_f32m2(a1, x[i + 1], r1, cols);
      a2 = __riscv_vfwmaccbf16_vf_f32m2(a2, x[i + 2], r2, cols);
      a3 = __riscv_vfwmaccbf16_vf_f32m2(a3, x[i + 3], r3, cols);
    }
    a0 = __riscv_vfadd_vv_f32m2(a0, a1, cols);
    a2 = __riscv_vfadd_vv_f32m2(a2, a3, cols);
    a0 = __riscv_vfadd_vv_f32m2(a0, a2, cols);
    sum = __riscv_vfadd_vv_f32m2(sum, a0, cols);
  }
  alignas(32) float scratch[cols];
  __riscv_vse32_v_f32m2(scratch, sum, cols);
  store_bf16_output(scratch, cols, {}, output);
}
#endif

}  // namespace vllm::riscv
