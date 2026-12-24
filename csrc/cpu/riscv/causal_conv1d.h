// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <riscv_vector.h>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "packed_bf16.h"
#include "sigmoid_lut.h"

namespace vllm::riscv::conv4 {

inline vfloat32m2_t widen(vuint16m1_t x, size_t vl) {
  auto bits = __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(x, vl), 16, vl);
  return __riscv_vreinterpret_v_u32m2_f32m2(bits);
}

// History holds unmodified BF16 inputs widened by a bit shift.
inline vuint16m1_t history_bits(vfloat32m2_t x, size_t vl) {
  return __riscv_vnsrl_wx_u16m1(__riscv_vreinterpret_v_f32m2_u32m2(x), 16, vl);
}

inline vuint16m1_t round_bf16(vfloat32m2_t x, size_t vl) {
  auto bits = __riscv_vreinterpret_v_f32m2_u32m2(x);
  auto out = __riscv_vnclipu_wx_u16m1(bits, 16, __RISCV_VXRM_RNE, vl);
  auto nan = __riscv_vmfne_vv_f32m2_b16(x, x, vl);
  return __riscv_vmerge_vxm_u16m1(out, 0x7fc0, nan, vl);
}

inline float decode_silu_scalar(float x) {
  const float e = std::exp(-std::abs(x));
  return x * ((x >= 0 ? 1.0f : e) / (1.0f + e));
}

inline vfloat32m2_t decode_silu(vfloat32m2_t x, const float* table, size_t vl) {
  constexpr size_t kLanes = __riscv_v_min_vlen / 16;
  if (!table) {
    float values[kLanes];
    __riscv_vse32_v_f32m2(values, x, vl);
    for (size_t i = 0; i < vl; ++i) values[i] = decode_silu_scalar(values[i]);
    return __riscv_vle32_v_f32m2(values, vl);
  }

  using sigmoid_lut::kMaxInput;
  using sigmoid_lut::kMidpointGuard;
  using sigmoid_lut::kRadius;
  using sigmoid_lut::kStepsPerUnit;
  const auto probe = __riscv_vfmin_vf_f32m2(
      __riscv_vfmax_vf_f32m2(x, -kMaxInput, vl), kMaxInput, vl);
  const auto converted = __riscv_vfcvt_x_f_v_i32m2(
      __riscv_vfmul_vf_f32m2(probe, kStepsPerUnit, vl), vl);
  const auto cell = __riscv_vmin_vx_i32m2(
      __riscv_vmax_vx_i32m2(converted, -kRadius, vl), kRadius, vl);
  const auto grid_point = __riscv_vfcvt_f_x_v_f32m2(cell, vl);
  const auto offsets = __riscv_vsll_vx_u32m2(
      __riscv_vreinterpret_v_i32m2_u32m2(__riscv_vadd_vx_i32m2(cell, kRadius, vl)),
      2, vl);
  const auto at_grid = __riscv_vluxei32_v_f32m2(table, offsets, vl);
  // Keep the gather destination and its offsets in distinct registers.
  asm volatile("" : : "vr"(offsets), "vr"(at_grid));
  const auto slope = __riscv_vfmul_vv_f32m2(
      at_grid, __riscv_vfrsub_vf_f32m2(at_grid, 1.0f, vl), vl);
  const auto delta =
      __riscv_vfnmsac_vf_f32m2(probe, 1.0f / kStepsPerUnit, grid_point, vl);
  const auto sigmoid = __riscv_vfmacc_vv_f32m2(at_grid, slope, delta, vl);
  const auto value = __riscv_vfmul_vv_f32m2(x, sigmoid, vl);

  // In the lookup range, the interpolation error fits inside the BF16
  // midpoint guard. Evaluate exceptional lanes with the original FP32 SiLU.
  const auto bits = __riscv_vreinterpret_v_f32m2_u32m2(value);
  const auto fraction = __riscv_vand_vx_u32m2(bits, 0xffff, vl);
  const auto distance =
      __riscv_vsub_vx_u32m2(fraction, 0x8000 - kMidpointGuard, vl);
  const auto away = __riscv_vmsgtu_vx_u32m2_b16(distance, 2 * kMidpointGuard, vl);
  const auto bounded =
      __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(x, vl), kMaxInput, vl);
  const auto normal =
      __riscv_vmfge_vf_f32m2_b16(__riscv_vfabs_v_f32m2(value, vl), 0x1p-126f, vl);
  const auto interpolated =
      __riscv_vmand_mm_b16(bounded, __riscv_vmand_mm_b16(normal, away, vl), vl);
  // For x >= 18, exp(-x) is too small to change the FP32 denominator 1 + exp(-x).
  const auto positive = __riscv_vmfge_vf_f32m2_b16(x, 18.0f, vl);
  const auto zero = __riscv_vmfeq_vf_f32m2_b16(x, 0.0f, vl);
  const auto exact_input = __riscv_vmor_mm_b16(positive, zero, vl);
  const auto result = __riscv_vmerge_vvm_f32m2(value, x, exact_input, vl);
  const auto fallback = __riscv_vmnor_mm_b16(interpolated, exact_input, vl);
  if (__riscv_vfirst_m_b16(fallback, vl) < 0) return result;

  float inputs[kLanes];
  float values[kLanes];
  uint8_t lanes[(kLanes + 7) / 8];
  __riscv_vse32_v_f32m2(inputs, x, vl);
  __riscv_vse32_v_f32m2(values, result, vl);
  __riscv_vsm_v_b16(lanes, fallback, vl);
  for (size_t i = 0; i < vl; ++i) {
    if (lanes[i / 8] & (1u << (i % 8))) values[i] = decode_silu_scalar(inputs[i]);
  }
  return __riscv_vle32_v_f32m2(values, vl);
}

// Prefill applies SiLU to the rounded BF16 convolution. Decode instead
// applies the stable sigmoid to the FP32 accumulator before rounding.
template <bool Prefill>
inline vuint16m1_t activate(vfloat32m2_t x, const uint16_t* silu,
                            const float* decode_table, size_t vl) {
  if constexpr (Prefill) {
    auto index = round_bf16(x, vl);
    auto offsets = __riscv_vwaddu_vv_u32m2(index, index, vl);
    return __riscv_vluxei32_v_u16m1(silu, offsets, vl);
  } else {
    return round_bf16(decode_silu(x, decode_table, vl), vl);
  }
}

// A worker handles a channel range for a contiguous span of rows. x and out
// are token-major. State strides are in elements, in logical [D, 3] order.
template <bool Prefill>
inline void run(const uint16_t* x, int64_t x_stride, const uint16_t* weight,
                uint16_t* state, int64_t sd, int64_t st, bool initial,
                uint16_t* out, int64_t dim, int64_t tokens, int64_t first,
                int64_t last, const uint16_t* silu, int64_t row_begin,
                int64_t row_end, const float* decode_table = nullptr) {
  // Bound the number of live cache lines when traversing wide QKV rows.
  constexpr int64_t kRows = 32;
  const auto stride = static_cast<ptrdiff_t>(sd * sizeof(uint16_t));
  for (int64_t t0 = row_begin; t0 < row_end; t0 += kRows) {
    const int64_t end = std::min(row_end, t0 + kRows);
    for (int64_t d = first; d < last;) {
      const size_t vl = __riscv_vsetvl_e16m1(
          std::min<int64_t>(last - d, __riscv_v_min_vlen / 16));
      // Local-pack layout [tile, tap, channel]. Each lane has its own input.
      const auto* w = weight + 4 * first + (d - first);
      auto w0 = widen(__riscv_vle16_v_u16m1(w, vl), vl);
      auto w1 = widen(__riscv_vle16_v_u16m1(w + kPackTile, vl), vl);
      auto w2 = widen(__riscv_vle16_v_u16m1(w + 2 * kPackTile, vl), vl);
      auto w3 = widen(__riscv_vle16_v_u16m1(w + 3 * kPackTile, vl), vl);
      auto* slot = state + d * sd;
      auto history = [&](int i) {
        if (t0 > 0)
          return __riscv_vle16_v_u16m1(x + (t0 - 3 + i) * x_stride + d, vl);
        if (initial) return __riscv_vlse16_v_u16m1(slot + i * st, stride, vl);
        return __riscv_vmv_v_x_u16m1(0, vl);
      };
      auto a = widen(history(0), vl);
      auto b = widen(history(1), vl);
      auto c = widen(history(2), vl);
      int64_t t = t0;
      auto load = [&](int64_t row) {
        return widen(__riscv_vle16_v_u16m1(x + row * x_stride + d, vl), vl);
      };
      auto emit = [&](int64_t row, vfloat32m2_t first, vfloat32m2_t second,
                      vfloat32m2_t third, vfloat32m2_t fourth) {
        auto acc = __riscv_vfmul_vv_f32m2(w0, first, vl);
        acc = __riscv_vfmacc_vv_f32m2(acc, w1, second, vl);
        acc = __riscv_vfmacc_vv_f32m2(acc, w2, third, vl);
        acc = __riscv_vfmacc_vv_f32m2(acc, w3, fourth, vl);
        __riscv_vse16_v_u16m1(out + row * dim + d,
                              activate<Prefill>(acc, silu, decode_table, vl), vl);
      };
      for (; t + 7 < end; t += 8) {
        const auto n0 = load(t + 0);
        const auto n1 = load(t + 1);
        const auto n2 = load(t + 2);
        const auto n3 = load(t + 3);
        const auto n4 = load(t + 4);
        const auto n5 = load(t + 5);
        const auto n6 = load(t + 6);
        const auto n7 = load(t + 7);
        emit(t + 0, a, b, c, n0);
        emit(t + 1, b, c, n0, n1);
        emit(t + 2, c, n0, n1, n2);
        emit(t + 3, n0, n1, n2, n3);
        emit(t + 4, n1, n2, n3, n4);
        emit(t + 5, n2, n3, n4, n5);
        emit(t + 6, n3, n4, n5, n6);
        emit(t + 7, n4, n5, n6, n7);
        a = n5;
        b = n6;
        c = n7;
      }
      for (; t < end; ++t) {
        const auto next = load(t);
        emit(t, a, b, c, next);
        a = b;
        b = c;
        c = next;
      }
      if (end == tokens) {
        __riscv_vsse16_v_u16m1(slot, stride, history_bits(a, vl), vl);
        __riscv_vsse16_v_u16m1(slot + st, stride, history_bits(b, vl), vl);
        __riscv_vsse16_v_u16m1(slot + 2 * st, stride, history_bits(c, vl), vl);
      }
      d += vl;
    }
  }
}

// The channel path processes sequences in order within each channel range.
// If a slot is reused in the batch, one worker handles its history.
template <bool Prefill>
inline void forward(const uint16_t* src, int64_t x_stride, const uint16_t* w,
                    uint16_t* cache, int64_t slot_stride, int64_t sd,
                    int64_t st, uint16_t* dst, int64_t dim, int64_t batch,
                    const int32_t* idx, const int32_t* loc,
                    const bool* has_state, int64_t pad_slot,
                    const uint16_t* lut, const float* decode_table = nullptr) {
  if constexpr (Prefill) {
    if (batch == 1 && loc[1] >= 256 && idx[0] != pad_slot && !has_state[0]) {
      // Assign complete output rows to each worker to avoid concurrent page
      // faults. Cold-start blocks read their history from the input, and only
      // the final block updates the cache slot.
      constexpr int64_t kRowsPerTask = 16;
      const int64_t tokens = loc[1];
      auto* slot = cache + idx[0] * slot_stride;
#pragma omp parallel for schedule(static)
      for (int64_t row = 0; row < tokens; row += kRowsPerTask) {
        for (int64_t d = 0; d < dim; d += kPackTile) {
          run<true>(src, x_stride, w, slot, sd, st, false, dst, dim, tokens,
                    d, std::min(dim, d + kPackTile), lut, row,
                    std::min(tokens, row + kRowsPerTask));
        }
      }
      return;
    }
  }

#pragma omp parallel
  {
    const float* local_table = nullptr;
    if constexpr (!Prefill) {
      if (decode_table && std::fegetround() == FE_TONEAREST) {
        local_table = decode_table;
      }
    }
#pragma omp for schedule(static)
    for (int64_t d = 0; d < dim; d += kPackTile) {
      const int64_t last = std::min(dim, d + kPackTile);
      for (int64_t i = 0; i < batch; ++i) {
        const int64_t t = Prefill ? loc[i] : i;
        const int64_t len = Prefill ? loc[i + 1] - t : 1;
        if (len == 0) continue;
        if (idx[i] == pad_slot) {
          for (int64_t j = t; j < t + len; ++j)
            std::copy_n(src + j * x_stride + d, last - d, dst + j * dim + d);
          continue;
        }
        auto* slot = cache + idx[i] * slot_stride;
        run<Prefill>(src + t * x_stride, x_stride, w, slot, sd, st,
                     !Prefill || has_state[i], dst + t * dim, dim, len, d, last,
                     lut, 0, len, local_table);
      }
    }
  }
}
}  // namespace vllm::riscv::conv4
