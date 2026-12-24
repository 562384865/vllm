// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

#include "cpu/riscv/packed_bf16.h"

namespace vllm::riscv {

#if defined(__riscv_zvfbfwma)
struct QwenRouterGate {
  static constexpr int64_t kHidden = 2048;
  static constexpr int64_t kExperts = 256;
  static constexpr int64_t kTasks = 32;
  static constexpr int64_t kSharedParts = 16;

  const uint16_t* input;
  const uint16_t* router;
  const uint16_t* shared_gate;
  uint16_t* logits;
  struct alignas(64) Partial {
    float value;
  };
  Partial partials[kSharedParts];

  void project(int64_t task) {
    constexpr int64_t kCols = kExperts / kTasks;
    constexpr int64_t kChunk = kHidden / kSharedParts;
    alignas(64) float scratch[kPackTile];
    packed_outer_columns(input, router, kHidden, task * kCols, kCols,
                         {}, scratch, logits);
    if (task < kSharedParts) {
      const int64_t start = task * kChunk;
      packed_bf16_row1_partial(input + start, shared_gate + start * kPackTile,
                               1, kChunk, &partials[task].value);
    }
  }

  float finish_gate() const {
    float sum = 0.0f;
    for (const auto& part : partials) {
      sum += part.value;
    }
    uint16_t rounded;
    store_bf16_output(&sum, 1, {}, &rounded);
    return std::bit_cast<float>(static_cast<uint32_t>(rounded) << 16);
  }
};
#endif

// Match the CPU TopK comparison for BF16 logits, including signed zero and
// NaNs. Compare only the rank so an expert ID cannot break a tie.
inline void select_moe_top8_bf16(const uint16_t* logits, uint16_t* selected,
                                int32_t* experts) {
  constexpr size_t kExperts = 256;
  constexpr int kTopK = 8;
  std::array<uint32_t, kExperts> queue;
  for (size_t col = 0; col < kExperts;) {
    const size_t vl = __riscv_vsetvl_e16m2(kExperts - col);
    const auto bits = __riscv_vle16_v_u16m2(logits + col, vl);
    const auto magnitude = __riscv_vand_vx_u16m2(bits, 0x7fff, vl);
    const auto negative = __riscv_vmsgtu_vx_u16m2_b8(bits, 0x7fff, vl);
    auto rank = __riscv_vxor_vx_u16m2(bits, 0x8000, vl);
    rank = __riscv_vxor_vx_u16m2_mu(negative, rank, bits, 0xffff, vl);
    const auto zero = __riscv_vmseq_vx_u16m2_b8(magnitude, 0, vl);
    const auto nan = __riscv_vmsgtu_vx_u16m2_b8(magnitude, 0x7f80, vl);
    rank = __riscv_vmerge_vxm_u16m2(rank, 0x8000, zero, vl);
    rank = __riscv_vmerge_vxm_u16m2(rank, 0xffff, nan, vl);
    const auto wide_rank = __riscv_vzext_vf2_u32m4(rank, vl);
    const auto ids = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), col, vl);
    const auto entries = __riscv_vor_vv_u32m4(
        __riscv_vsll_vx_u32m4(wide_rank, 16, vl), ids, vl);
    __riscv_vse32_v_u32m4(queue.data() + col, entries, vl);
    col += vl;
  }
  std::nth_element(queue.begin(), queue.begin() + kTopK - 1, queue.end(),
                   [](uint32_t a, uint32_t b) { return (a >> 16) > (b >> 16); });
  for (int i = 0; i < kTopK; ++i) {
    const int32_t expert = queue[i] & 0xffff;
    experts[i] = expert;
    selected[i] = logits[expert];
  }
}

}  // namespace vllm::riscv
