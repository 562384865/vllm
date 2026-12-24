// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "cpu/cpu_types.hpp"

namespace vllm::cpu {

template <typename scalar_t>
inline void rms_norm_mixed_row(scalar_t* __restrict__ out,
                               const scalar_t* __restrict__ input,
                               const float* __restrict__ weight,
                               float epsilon, int hidden_size) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();
  vec_op::FP32Vec8 variance(0.0);
  for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
    scalar_vec_t x(input + j);
    vec_op::FP32Vec8 fp32_x(x);
    variance = variance + fp32_x * fp32_x;
  }

  float s_variance =
      1.0f / sqrtf(variance.reduce_sum() / (float)hidden_size + epsilon);
  vec_op::FP32Vec8 fp32_s_variance(s_variance);

  for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
    scalar_vec_t x(input + j);
    vec_op::FP32Vec8 fp32_x(x);
    vec_op::FP32Vec8 fp32_w(weight + j);
    vec_op::FP32Vec8 fp32_out = fp32_x * fp32_s_variance * fp32_w;
    scalar_vec_t result(fp32_out);
    result.save(out + j);
  }
}

}  // namespace vllm::cpu
