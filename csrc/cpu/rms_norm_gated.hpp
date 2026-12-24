// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "cpu/cpu_types.hpp"

namespace vllm::cpu {

template <int Act>
FORCE_INLINE vec_op::FP32Vec8 apply_gate(const vec_op::FP32Vec8& z) {
  const vec_op::FP32Vec8 zero(0.0f);
  const vec_op::FP32Vec8 one(1.0f);
  const vec_op::FP32Vec8 sig = one / (one + (zero - z).exp());
  if constexpr (Act == 1) {
    return sig;
  }
  return z * sig;
}

template <typename scalar_t, int Act>
FORCE_INLINE void rms_norm_gated_row(
    scalar_t* o, const scalar_t* x, const scalar_t* zz, const scalar_t* weight,
    float epsilon, int64_t hidden, bool has_z, bool norm_before_gate) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();

  vec_op::FP32Vec8 variance(0.0f);
  for (int64_t j = 0; j < hidden; j += VEC_ELEM_NUM) {
    vec_op::FP32Vec8 xv(scalar_vec_t(x + j));
    if (has_z && !norm_before_gate) {
      vec_op::FP32Vec8 zv(scalar_vec_t(zz + j));
      xv = xv * apply_gate<Act>(zv);
    }
    variance = variance + xv * xv;
  }

  const float s_variance =
      1.0f / sqrtf(variance.reduce_sum() / (float)hidden + epsilon);
  const vec_op::FP32Vec8 scale(s_variance);

  for (int64_t j = 0; j < hidden; j += VEC_ELEM_NUM) {
    vec_op::FP32Vec8 xv(scalar_vec_t(x + j));
    vec_op::FP32Vec8 value;
    if (has_z && norm_before_gate) {
      vec_op::FP32Vec8 zv(scalar_vec_t(zz + j));
      value = xv * scale * vec_op::FP32Vec8(scalar_vec_t(weight + j)) *
              apply_gate<Act>(zv);
    } else {
      if (has_z) {
        vec_op::FP32Vec8 zv(scalar_vec_t(zz + j));
        xv = xv * apply_gate<Act>(zv);
      }
      value = xv * scale * vec_op::FP32Vec8(scalar_vec_t(weight + j));
    }
    scalar_vec_t outv(value);
    outv.save(o + j);
  }
}

}  // namespace vllm::cpu
