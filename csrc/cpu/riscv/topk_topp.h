// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstddef>
#include <riscv_vector.h>

namespace vllm::riscv {

inline int count_within_tol(const float* row, int size, float center, float tol) {
  int count = 0;
  for (int i = 0; i < size;) {
    const size_t vl = __riscv_vsetvl_e32m4(size - i);
    const auto values = __riscv_vle32_v_f32m4(row + i, vl);
    const auto distance =
        __riscv_vfabs_v_f32m4(__riscv_vfsub_vf_f32m4(values, center, vl), vl);
    count += __riscv_vcpop_m_b8(__riscv_vmflt_vf_f32m4_b8(distance, tol, vl), vl);
    i += vl;
  }
  return count;
}

inline void mask_below(float* row, int size, float threshold, float fill) {
  for (int i = 0; i < size;) {
    const size_t vl = __riscv_vsetvl_e32m4(size - i);
    const auto values = __riscv_vle32_v_f32m4(row + i, vl);
    const auto keep = __riscv_vmfgt_vf_f32m4_b8(values, threshold, vl);
    const auto masked = __riscv_vmerge_vvm_f32m4(
        __riscv_vfmv_v_f_f32m4(fill, vl), values, keep, vl);
    __riscv_vse32_v_f32m4(row + i, masked, vl);
    i += vl;
  }
}

inline int gather_above(const float* row, int size, float threshold, float* out,
                        double* sum_out) {
  int count = 0;
  auto sum = __riscv_vfmv_v_f_f64m1(0.0, 1);
  for (int i = 0; i < size;) {
    const size_t vl = __riscv_vsetvl_e32m4(size - i);
    const auto values = __riscv_vle32_v_f32m4(row + i, vl);
    const auto keep = __riscv_vmfgt_vf_f32m4_b8(values, threshold, vl);
    if (out) {
      const auto packed = __riscv_vcompress_vm_f32m4(values, keep, vl);
      const size_t kept = __riscv_vcpop_m_b8(keep, vl);
      __riscv_vse32_v_f32m4(out + count, packed, kept);
      count += kept;
    }
    if (sum_out) {
      sum = __riscv_vfwredosum_vs_f32m4_f64m1_m(keep, values, sum, vl);
    }
    i += vl;
  }
  if (sum_out) *sum_out = __riscv_vfmv_f_s_f64m1_f64(sum);
  return count;
}

inline int scan_above(const float* row, int size, float threshold,
                      float& minimum, float* maximum = nullptr) {
  const size_t full = __riscv_vsetvlmax_e32m4();
  auto minv = __riscv_vfmv_v_f_f32m4(minimum, full);
  auto maxv = __riscv_vfmv_v_f_f32m4(maximum ? *maximum : 0.0f, full);
  int count = 0;
  for (int i = 0; i < size;) {
    const size_t vl = __riscv_vsetvl_e32m4(size - i);
    const auto values = __riscv_vle32_v_f32m4(row + i, vl);
    const auto keep = __riscv_vmfgt_vf_f32m4_b8(values, threshold, vl);
    count += __riscv_vcpop_m_b8(keep, vl);
    minv = __riscv_vfmin_vv_f32m4_tumu(keep, minv, minv, values, vl);
    if (maximum) maxv = __riscv_vfmax_vv_f32m4_tu(maxv, maxv, values, vl);
    i += vl;
  }
  const auto min_init = __riscv_vfmv_v_f_f32m1(minimum, 1);
  minimum = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredmin_vs_f32m4_f32m1(minv, min_init, full));
  if (maximum) {
    const auto max_init = __riscv_vfmv_v_f_f32m1(*maximum, 1);
    *maximum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmax_vs_f32m4_f32m1(maxv, max_init, full));
  }
  return count;
}

}  // namespace vllm::riscv
