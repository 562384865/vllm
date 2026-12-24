// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <riscv_vector.h>

#include "../sampling/common.h"

namespace cpu_sampling::rvv {

template <typename T>
inline vfloat32m8_t load_logits(const T* src, size_t vl) {
  if constexpr (std::is_same_v<T, float>) {
    return __riscv_vle32_v_f32m8(src, vl);
  } else if constexpr (std::is_same_v<T, c10::BFloat16>) {
    const auto bits =
        __riscv_vle16_v_u16m4(reinterpret_cast<const uint16_t*>(src), vl);
    return __riscv_vreinterpret_v_u32m8_f32m8(__riscv_vsll_vx_u32m8(
        __riscv_vwcvtu_x_x_v_u32m8(bits, vl), 16, vl));
  } else {
    static_assert(std::is_same_v<T, c10::Half>);
    return __riscv_vfwcvt_f_f_v_f32m8(
        __riscv_vle16_v_f16m4(reinterpret_cast<const _Float16*>(src), vl), vl);
  }
}

template <bool PROPAGATE_NAN, typename T>
inline void greedy_argmax(const T* logits, int64_t begin, int64_t end,
                          float& score, int64_t& index) {
  score = -std::numeric_limits<float>::infinity();
  index = begin;
  if (begin == end) return;

  const auto full = __riscv_vsetvlmax_e32m8();
  auto maximum = __riscv_vfmv_v_f_f32m8(score, full);
  for (int64_t i = begin; i < end;) {
    const size_t vl = __riscv_vsetvl_e32m8(end - i);
    const auto values = load_logits(logits + i, vl);
    if constexpr (PROPAGATE_NAN) {
      const auto nan = __riscv_vmfne_vv_f32m8_b4(values, values, vl);
      const auto first = __riscv_vfirst_m_b4(nan, vl);
      if (first >= 0) {
        index = i + first;
        score = static_cast<float>(logits[index]);
        return;
      }
    }
    maximum = __riscv_vfmax_vv_f32m8_tu(maximum, maximum, values, vl);
    i += vl;
  }
  const auto initial = __riscv_vfmv_v_f_f32m1(score, 1);
  score = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredmax_vs_f32m8_f32m1(maximum, initial, full));
  if constexpr (!PROPAGATE_NAN) {
    if (score == -std::numeric_limits<float>::infinity()) return;
  }

  // Walk ranges in token order to keep the first index and its score bits.
  for (int64_t i = begin; i < end;) {
    const size_t vl = __riscv_vsetvl_e32m8(end - i);
    const auto equal =
        __riscv_vmfeq_vf_f32m8_b4(load_logits(logits + i, vl), score, vl);
    const auto first = __riscv_vfirst_m_b4(equal, vl);
    if (first >= 0) {
      index = i + first;
      score = static_cast<float>(logits[index]);
      return;
    }
    i += vl;
  }
}

inline vuint32m8_t rotate_left(vuint32m8_t values, int shift, size_t vl) {
  return __riscv_vor_vv_u32m8(__riscv_vsll_vx_u32m8(values, shift, vl),
                             __riscv_vsrl_vx_u32m8(values, 32 - shift, vl), vl);
}

inline vuint32m8_t hash_tokens(vuint32m8_t key, uint32_t prefix, size_t vl) {
  key = __riscv_vmul_vx_u32m8(key, 0xcc9e2d51, vl);
  key = __riscv_vmul_vx_u32m8(rotate_left(key, 15, vl), 0x1b873593, vl);
  auto hash = rotate_left(__riscv_vxor_vx_u32m8(key, prefix, vl), 13, vl);
  hash = __riscv_vadd_vx_u32m8(__riscv_vmul_vx_u32m8(hash, 5, vl), 0xe6546b64,
                               vl);
  hash = __riscv_vxor_vx_u32m8(hash, 16, vl);
  hash = __riscv_vxor_vv_u32m8(hash, __riscv_vsrl_vx_u32m8(hash, 16, vl), vl);
  hash = __riscv_vmul_vx_u32m8(hash, 0x85ebca6b, vl);
  hash = __riscv_vxor_vv_u32m8(hash, __riscv_vsrl_vx_u32m8(hash, 13, vl), vl);
  hash = __riscv_vmul_vx_u32m8(hash, 0xc2b2ae35, vl);
  return __riscv_vxor_vv_u32m8(hash, __riscv_vsrl_vx_u32m8(hash, 16, vl), vl);
}

template <typename T, typename Score, bool APPLY_TEMPERATURE>
inline void gumbel_argmax(const T* logits, int64_t begin, int64_t end,
                          int64_t seed, int64_t position, float temperature,
                          Score& best_score, int64_t& best_index) {
  constexpr int64_t block = 32;
  constexpr bool use_fp64 = std::is_same_v<Score, double>;
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  const uint32_t prefix = murmur3_hash32_prefix(seed, position, 0);
  const uint32_t prefix_hi =
      use_fp64 ? murmur3_hash32_prefix(seed, position, 0x9e3779b9) : 0;
  best_score = -std::numeric_limits<Score>::infinity();
  best_index = begin;
  alignas(64) float scores[block];
  alignas(64) uint32_t low[block];
  alignas(64) uint32_t high[block];
  for (int64_t i = begin; i < end;) {
    const size_t vl = __riscv_vsetvl_e32m8(std::min(end - i, block));
    auto values = load_logits(logits + i, vl);
    if constexpr (APPLY_TEMPERATURE) {
      values = __riscv_vfdiv_vf_f32m8(values, temperature, vl);
    }
    const auto keep = __riscv_vmfgt_vf_f32m8_b4(values, neg_inf, vl);
    if (__riscv_vfirst_m_b4(keep, vl) >= 0) {
      const auto ids =
          __riscv_vadd_vx_u32m8(__riscv_vid_v_u32m8(vl), uint32_t(i), vl);
      __riscv_vse32_v_u32m8(low, hash_tokens(ids, prefix, vl), vl);
      if constexpr (use_fp64) {
        __riscv_vse32_v_u32m8(high, hash_tokens(ids, prefix_hi, vl), vl);
      }
      __riscv_vse32_v_f32m8(scores, values, vl);
      for (size_t j = 0; j < vl; ++j) {
        if (!(scores[j] > neg_inf)) continue;
        // Keep the scalar log and score arithmetic for seeded sampling.
        Score noise;
        if constexpr (use_fp64) {
          noise = gumbel_noise64(low[j], high[j]);
        } else {
          noise = gumbel_noise32(low[j]);
        }
        const Score score = static_cast<Score>(scores[j]) + noise;
        if (score > best_score) {
          best_score = score;
          best_index = i + j;
        }
      }
    }
    i += vl;
  }
}

}  // namespace cpu_sampling::rvv
