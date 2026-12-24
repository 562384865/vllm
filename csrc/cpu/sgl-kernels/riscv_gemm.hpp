// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <cstring>

#include <riscv_vector.h>

namespace vllm_riscv_gemm {

inline float bf16_to_f32(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

inline __bf16 load_bf16(const uint16_t* p) {
  __bf16 value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

inline void init_column(float* c, int m, float beta) {
  if (beta == 0.0f) {
    std::memset(c, 0, static_cast<size_t>(m) * sizeof(float));
  } else if (beta != 1.0f) {
    for (int i = 0; i < m; ++i) c[i] *= beta;
  }
}

// Drop-in replacement for sbgemm_ (Fortran column-major semantics) for the
// small GDN GEMMs. A/B are BF16, C is FP32; accumulation stays in FP32.
inline void riscv_sbgemm(char transa, char transb, int m, int n, int k,
                         float alpha, const uint16_t* A, int lda,
                         const uint16_t* B, int ldb, float beta, float* C,
                         int ldc) {
  if (m <= 0 || n <= 0) return;
  if (k <= 0) {
    for (int j = 0; j < n; ++j) {
      init_column(C + static_cast<size_t>(j) * ldc, m, beta);
    }
    return;
  }
  if (alpha == 0.0f) {
    for (int j = 0; j < n; ++j)
      init_column(C + static_cast<size_t>(j) * ldc, m, beta);
    return;
  }

  if (transa == 'n' || transa == 'N') {
    const bool b_trans = (transb == 't' || transb == 'T');
    const bool fast = (alpha == 1.0f);
    if (fast && !b_trans && m == 128 && k > 0) {
      const size_t vl = 32;
      int j0 = 0;
      for (; j0 + 3 <= n; j0 += 3) {
        for (int mb = 0; mb < m; mb += 32) {
          vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
          vfloat32m8_t acc1 = acc0, acc2 = acc0;
          if (beta == 1.0f) {
            acc0 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, vl);
            acc1 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0 + 1) * ldc + mb, vl);
            acc2 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0 + 2) * ldc + mb, vl);
          } else if (beta != 0.0f) {
            acc0 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, vl);
            acc1 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0 + 1) * ldc + mb, vl);
            acc2 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0 + 2) * ldc + mb, vl);
            acc0 = __riscv_vfmul_vf_f32m8(acc0, beta, vl);
            acc1 = __riscv_vfmul_vf_f32m8(acc1, beta, vl);
            acc2 = __riscv_vfmul_vf_f32m8(acc2, beta, vl);
          }
          for (int kk = 0; kk < k; ++kk) {
            auto av = __riscv_vle16_v_bf16m4(
                reinterpret_cast<const __bf16*>(
                    A + static_cast<size_t>(kk) * lda + mb), vl);
            const uint16_t b0 = B[static_cast<size_t>(kk) +
                                  static_cast<size_t>(j0) * ldb];
            const uint16_t b1 = B[static_cast<size_t>(kk) +
                                  static_cast<size_t>(j0 + 1) * ldb];
            const uint16_t b2 = B[static_cast<size_t>(kk) +
                                  static_cast<size_t>(j0 + 2) * ldb];
            acc0 = __riscv_vfwmaccbf16_vf_f32m8(
                acc0, *reinterpret_cast<const __bf16*>(&b0), av, vl);
            acc1 = __riscv_vfwmaccbf16_vf_f32m8(
                acc1, *reinterpret_cast<const __bf16*>(&b1), av, vl);
            acc2 = __riscv_vfwmaccbf16_vf_f32m8(
                acc2, *reinterpret_cast<const __bf16*>(&b2), av, vl);
          }
          __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, acc0, vl);
          __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0 + 1) * ldc + mb, acc1, vl);
          __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0 + 2) * ldc + mb, acc2, vl);
        }
      }
      for (; j0 < n; ++j0) {
        for (int mb = 0; mb < m; mb += 32) {
          vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
          if (beta == 1.0f) {
            acc0 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, vl);
          } else if (beta != 0.0f) {
            acc0 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, vl);
            acc0 = __riscv_vfmul_vf_f32m8(acc0, beta, vl);
          }
          for (int kk = 0; kk < k; ++kk) {
            auto av = __riscv_vle16_v_bf16m4(
                reinterpret_cast<const __bf16*>(
                    A + static_cast<size_t>(kk) * lda + mb), vl);
            const uint16_t b0 = B[static_cast<size_t>(kk) +
                                  static_cast<size_t>(j0) * ldb];
            acc0 = __riscv_vfwmaccbf16_vf_f32m8(
                acc0, *reinterpret_cast<const __bf16*>(&b0), av, vl);
          }
          __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, acc0, vl);
        }
      }
      return;
    }
    for (int j = 0; j < n; ++j) {
      float* c = C + static_cast<size_t>(j) * ldc;
      init_column(c, m, beta);
      for (int kk = 0; kk < k; ++kk) {
        const size_t b_off =
            b_trans ? static_cast<size_t>(j) + static_cast<size_t>(kk) * ldb
                    : static_cast<size_t>(kk) + static_cast<size_t>(j) * ldb;
        const uint16_t b_bits = B[b_off];
        if ((b_bits & 0x7fff) == 0) continue;
        const uint16_t* a_col = A + static_cast<size_t>(kk) * lda;
        if (fast) {
          const __bf16 b_bf = reinterpret_cast<const __bf16*>(B)[b_off];
          for (int i = 0; i < m;) {
            const size_t vl = __riscv_vsetvl_e32m4(m - i);
            auto acc = __riscv_vle32_v_f32m4(c + i, vl);
            auto av = __riscv_vle16_v_bf16m2(
                reinterpret_cast<const __bf16*>(a_col + i), vl);
            acc = __riscv_vfwmaccbf16_vf_f32m4(acc, b_bf, av, vl);
            __riscv_vse32_v_f32m4(c + i, acc, vl);
            i += static_cast<int>(vl);
          }
        } else {
          const float scale = alpha * bf16_to_f32(B[b_off]);
          for (int i = 0; i < m; ++i) {
            c[i] += scale * bf16_to_f32(a_col[i]);
          }
        }
      }
    }
    return;
  }

  // transa == 't': A is K x M column-major; each output element is a dot
  // product over k. B rows/columns starting at j*ldb are contiguous in k.
  const bool b_trans = (transb == 't' || transb == 'T');
  if (b_trans) {
    // Rare/unused by GDN; keep a scalar fallback for safety.
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < m; ++i) {
        float sum = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
          sum +=
              bf16_to_f32(
                  A[static_cast<size_t>(kk) + static_cast<size_t>(i) * lda]) *
              bf16_to_f32(
                  B[static_cast<size_t>(j) + static_cast<size_t>(kk) * ldb]);
        }
        float* out = C + static_cast<size_t>(i) + static_cast<size_t>(j) * ldc;
        *out = alpha * sum + (beta == 0.0f ? 0.0f : beta * (*out));
      }
    }
    return;
  }
  if (alpha == 1.0f && (k % 16) == 0 && m >= 2) {
    const size_t vl = 16;
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    for (int j = 0; j < n; j += 2) {
      const int jn = std::min(2, n - j);
      const uint16_t* b0 = B + static_cast<size_t>(j) * ldb;
      const uint16_t* b1 =
          jn > 1 ? B + static_cast<size_t>(j + 1) * ldb : b0;
      int i = 0;
      for (; i + 1 < m; i += 2) {
        const uint16_t* a0 = A + static_cast<size_t>(i) * lda;
        const uint16_t* a1 = A + static_cast<size_t>(i + 1) * lda;
        auto c00 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        auto c01 = c00, c10 = c00, c11 = c00;
        for (int kk = 0; kk < k; kk += 16) {
          auto bv0 = __riscv_vle16_v_bf16m2(
              reinterpret_cast<const __bf16*>(b0 + kk), vl);
          auto av0 = __riscv_vle16_v_bf16m2(
              reinterpret_cast<const __bf16*>(a0 + kk), vl);
          auto av1 = __riscv_vle16_v_bf16m2(
              reinterpret_cast<const __bf16*>(a1 + kk), vl);
          c00 = __riscv_vfwmaccbf16_vv_f32m4_tu(c00, av0, bv0, vl);
          c10 = __riscv_vfwmaccbf16_vv_f32m4_tu(c10, av1, bv0, vl);
          if (jn > 1) {
            auto bv1 = __riscv_vle16_v_bf16m2(
                reinterpret_cast<const __bf16*>(b1 + kk), vl);
            c01 = __riscv_vfwmaccbf16_vv_f32m4_tu(c01, av0, bv1, vl);
            c11 = __riscv_vfwmaccbf16_vv_f32m4_tu(c11, av1, bv1, vl);
          }
        }
        float s00 = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m4_f32m1(c00, zero, vl));
        float s10 = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m4_f32m1(c10, zero, vl));
        float* o00 = C + static_cast<size_t>(i) + static_cast<size_t>(j) * ldc;
        float* o10 = C + static_cast<size_t>(i + 1) + static_cast<size_t>(j) * ldc;
        *o00 = s00 + (beta == 0.0f ? 0.0f : beta * (*o00));
        *o10 = s10 + (beta == 0.0f ? 0.0f : beta * (*o10));
        if (jn > 1) {
          float s01 = __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c01, zero, vl));
          float s11 = __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c11, zero, vl));
          float* o01 = C + static_cast<size_t>(i) + static_cast<size_t>(j + 1) * ldc;
          float* o11 = C + static_cast<size_t>(i + 1) + static_cast<size_t>(j + 1) * ldc;
          *o01 = s01 + (beta == 0.0f ? 0.0f : beta * (*o01));
          *o11 = s11 + (beta == 0.0f ? 0.0f : beta * (*o11));
        }
      }
      for (; i < m; ++i) {
        const uint16_t* a0 = A + static_cast<size_t>(i) * lda;
        auto c00 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        auto c01 = c00;
        for (int kk = 0; kk < k; kk += 16) {
          auto bv0 = __riscv_vle16_v_bf16m2(
              reinterpret_cast<const __bf16*>(b0 + kk), vl);
          auto av0 = __riscv_vle16_v_bf16m2(
              reinterpret_cast<const __bf16*>(a0 + kk), vl);
          c00 = __riscv_vfwmaccbf16_vv_f32m4_tu(c00, av0, bv0, vl);
          if (jn > 1) {
            auto bv1 = __riscv_vle16_v_bf16m2(
                reinterpret_cast<const __bf16*>(b1 + kk), vl);
            c01 = __riscv_vfwmaccbf16_vv_f32m4_tu(c01, av0, bv1, vl);
          }
        }
        float s00 = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m4_f32m1(c00, zero, vl));
        float* o00 = C + static_cast<size_t>(i) + static_cast<size_t>(j) * ldc;
        *o00 = s00 + (beta == 0.0f ? 0.0f : beta * (*o00));
        if (jn > 1) {
          float s01 = __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c01, zero, vl));
          float* o01 = C + static_cast<size_t>(i) + static_cast<size_t>(j + 1) * ldc;
          *o01 = s01 + (beta == 0.0f ? 0.0f : beta * (*o01));
        }
      }
    }
    return;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m2();
  if (alpha == 1.0f && (k % static_cast<int>(vlmax)) == 0 && m >= 4) {
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    for (int j = 0; j < n; ++j) {
      const uint16_t* b_col = B + static_cast<size_t>(j) * ldb;
      int i = 0;
      for (; i + 4 <= m; i += 4) {
        const uint16_t* a0 = A + static_cast<size_t>(i) * lda;
        const uint16_t* a1 = A + static_cast<size_t>(i + 1) * lda;
        const uint16_t* a2 = A + static_cast<size_t>(i + 2) * lda;
        const uint16_t* a3 = A + static_cast<size_t>(i + 3) * lda;
        auto acc0 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        auto acc1 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        auto acc2 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        auto acc3 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        for (int kk = 0; kk < k; kk += static_cast<int>(vlmax)) {
          auto bv = __riscv_vle16_v_bf16m1(
              reinterpret_cast<const __bf16*>(b_col + kk), vlmax);
          auto av0 = __riscv_vle16_v_bf16m1(
              reinterpret_cast<const __bf16*>(a0 + kk), vlmax);
          auto av1 = __riscv_vle16_v_bf16m1(
              reinterpret_cast<const __bf16*>(a1 + kk), vlmax);
          auto av2 = __riscv_vle16_v_bf16m1(
              reinterpret_cast<const __bf16*>(a2 + kk), vlmax);
          auto av3 = __riscv_vle16_v_bf16m1(
              reinterpret_cast<const __bf16*>(a3 + kk), vlmax);
          acc0 = __riscv_vfwmaccbf16_vv_f32m2(acc0, av0, bv, vlmax);
          acc1 = __riscv_vfwmaccbf16_vv_f32m2(acc1, av1, bv, vlmax);
          acc2 = __riscv_vfwmaccbf16_vv_f32m2(acc2, av2, bv, vlmax);
          acc3 = __riscv_vfwmaccbf16_vv_f32m2(acc3, av3, bv, vlmax);
        }
        const float sums[4] = {
            __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(acc0, zero, vlmax)),
            __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(acc1, zero, vlmax)),
            __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(acc2, zero, vlmax)),
            __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(acc3, zero, vlmax)),
        };
        for (int t = 0; t < 4; ++t) {
          const float sum = sums[t] + 0.0f;
          float* out = C + static_cast<size_t>(i + t) +
                       static_cast<size_t>(j) * ldc;
          *out = sum + (beta == 0.0f ? 0.0f : beta * (*out));
        }
      }
      for (; i < m; ++i) {
        const uint16_t* a_row = A + static_cast<size_t>(i) * lda;
        auto acc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        for (int kk = 0; kk < k; kk += static_cast<int>(vlmax)) {
          auto av = __riscv_vle16_v_bf16m1(
              reinterpret_cast<const __bf16*>(a_row + kk), vlmax);
          auto bv = __riscv_vle16_v_bf16m1(
              reinterpret_cast<const __bf16*>(b_col + kk), vlmax);
          acc = __riscv_vfwmaccbf16_vv_f32m2(acc, av, bv, vlmax);
        }
        const float sum =
            __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(acc, zero, vlmax)) +
            0.0f;
        float* out = C + static_cast<size_t>(i) +
                     static_cast<size_t>(j) * ldc;
        *out = sum + (beta == 0.0f ? 0.0f : beta * (*out));
      }
    }
    return;
  }
  for (int j = 0; j < n; ++j) {
    const uint16_t* b_col = B + static_cast<size_t>(j) * ldb;
    for (int i = 0; i < m; ++i) {
      const uint16_t* a_row = A + static_cast<size_t>(i) * lda;
      auto acc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      int kk = 0;
      for (; kk + static_cast<int>(vlmax) <= k; kk += static_cast<int>(vlmax)) {
        auto av = __riscv_vle16_v_bf16m1(
            reinterpret_cast<const __bf16*>(a_row + kk), vlmax);
        auto bv = __riscv_vle16_v_bf16m1(
            reinterpret_cast<const __bf16*>(b_col + kk), vlmax);
        acc = __riscv_vfwmaccbf16_vv_f32m2(acc, av, bv, vlmax);
      }
      float tail = 0.0f;
      for (; kk < k; ++kk) {
        tail += bf16_to_f32(a_row[kk]) * bf16_to_f32(b_col[kk]);
      }
      auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
      const float sum =
          __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m2_f32m1(acc, zero, vlmax)) +
          tail;
      float* out = C + static_cast<size_t>(i) + static_cast<size_t>(j) * ldc;
      *out = alpha * sum + (beta == 0.0f ? 0.0f : beta * (*out));
    }
  }
}


// C = A @ B with B lower triangular (B[kk + j*ldb] == 0 for kk > j).
inline void riscv_sbgemm_nn_tri_b_lower(int n, int k, const uint16_t* A,
                                        int lda, const uint16_t* B, int ldb,
                                        float beta, float* C, int ldc) {
  const size_t vl = 32;
  int j0 = 0;
  for (; j0 + 3 <= n; j0 += 3) {
    const int kend = std::min(k, j0 + 3);
    for (int mb = 0; mb < 128; mb += 32) {
      vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
      vfloat32m8_t acc1 = acc0, acc2 = acc0;
      if (beta == 1.0f) {
        acc0 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, vl);
        acc1 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0 + 1) * ldc + mb, vl);
        acc2 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0 + 2) * ldc + mb, vl);
      }
      for (int kk = 0; kk < kend; ++kk) {
        auto av = __riscv_vle16_v_bf16m4(
            reinterpret_cast<const __bf16*>(
                A + static_cast<size_t>(kk) * lda + mb), vl);
        const uint16_t b0 = B[static_cast<size_t>(kk) + static_cast<size_t>(j0) * ldb];
        const uint16_t b1 = B[static_cast<size_t>(kk) + static_cast<size_t>(j0 + 1) * ldb];
        const uint16_t b2 = B[static_cast<size_t>(kk) + static_cast<size_t>(j0 + 2) * ldb];
        acc0 = __riscv_vfwmaccbf16_vf_f32m8(
            acc0, *reinterpret_cast<const __bf16*>(&b0), av, vl);
        acc1 = __riscv_vfwmaccbf16_vf_f32m8(
            acc1, *reinterpret_cast<const __bf16*>(&b1), av, vl);
        acc2 = __riscv_vfwmaccbf16_vf_f32m8(
            acc2, *reinterpret_cast<const __bf16*>(&b2), av, vl);
      }
      __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, acc0, vl);
      __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0 + 1) * ldc + mb, acc1, vl);
      __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0 + 2) * ldc + mb, acc2, vl);
    }
  }
  for (; j0 < n; ++j0) {
    const int kend = std::min(k, j0 + 1);
    for (int mb = 0; mb < 128; mb += 32) {
      vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
      if (beta == 1.0f) {
        acc0 = __riscv_vle32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, vl);
      }
      for (int kk = 0; kk < kend; ++kk) {
        auto av = __riscv_vle16_v_bf16m4(
            reinterpret_cast<const __bf16*>(
                A + static_cast<size_t>(kk) * lda + mb), vl);
        const uint16_t b0 = B[static_cast<size_t>(kk) + static_cast<size_t>(j0) * ldb];
        acc0 = __riscv_vfwmaccbf16_vf_f32m8(
            acc0, *reinterpret_cast<const __bf16*>(&b0), av, vl);
      }
      __riscv_vse32_v_f32m8(C + static_cast<size_t>(j0) * ldc + mb, acc0, vl);
    }
  }
}

// C[i + j*ldc] = A_row_i . B_row_j for causal entries i <= j (i.e. the
// lower triangle of row-major attn[row=j][col=i]). k%16==0, alpha=1, beta=0.
inline void riscv_sbgemm_tn_causal_lower(int m, int n, int k,
                                         const uint16_t* A, int lda,
                                         const uint16_t* B, int ldb,
                                         float* C, int ldc) {
  const size_t vl = 16;
  const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  auto dot2 = [&](int i, const uint16_t* b0, const uint16_t* b1,
                  float* o0, float* o1) {
    const uint16_t* a0 = A + static_cast<size_t>(i) * lda;
    auto c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    auto c1 = c0;
    for (int kk = 0; kk < k; kk += 16) {
      auto bv0 = __riscv_vle16_v_bf16m2(
          reinterpret_cast<const __bf16*>(b0 + kk), vl);
      auto av0 = __riscv_vle16_v_bf16m2(
          reinterpret_cast<const __bf16*>(a0 + kk), vl);
      c0 = __riscv_vfwmaccbf16_vv_f32m4_tu(c0, av0, bv0, vl);
      if (b1 != nullptr) {
        auto bv1 = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(b1 + kk), vl);
        c1 = __riscv_vfwmaccbf16_vv_f32m4_tu(c1, av0, bv1, vl);
      }
    }
    *o0 = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(c0, zero, vl));
    if (b1 != nullptr)
      *o1 = __riscv_vfmv_f_s_f32m1_f32(
          __riscv_vfredusum_vs_f32m4_f32m1(c1, zero, vl));
  };
  auto single_col = [&](int j) {
    const uint16_t* b0 = B + static_cast<size_t>(j) * ldb;
    const int lim = std::min(j, m - 1);
    int i = 0;
    for (; i + 1 <= lim; i += 2) {
      const uint16_t* a0 = A + static_cast<size_t>(i) * lda;
      const uint16_t* a1 = A + static_cast<size_t>(i + 1) * lda;
      auto c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
      auto c1 = c0;
      for (int kk = 0; kk < k; kk += 16) {
        auto bv = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(b0 + kk), vl);
        auto av0 = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(a0 + kk), vl);
        auto av1 = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(a1 + kk), vl);
        c0 = __riscv_vfwmaccbf16_vv_f32m4_tu(c0, av0, bv, vl);
        c1 = __riscv_vfwmaccbf16_vv_f32m4_tu(c1, av1, bv, vl);
      }
      C[static_cast<size_t>(i) + static_cast<size_t>(j) * ldc] =
          __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c0, zero, vl));
      C[static_cast<size_t>(i + 1) + static_cast<size_t>(j) * ldc] =
          __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c1, zero, vl));
    }
    if (i <= lim) {
      dot2(i, b0, nullptr,
           C + static_cast<size_t>(i) + static_cast<size_t>(j) * ldc,
           nullptr);
    }
  };
  int j = 0;
  for (; j + 1 < n; j += 2) {
    const uint16_t* b0 = B + static_cast<size_t>(j) * ldb;
    const uint16_t* b1 = B + static_cast<size_t>(j + 1) * ldb;
    // common rows 0..j-1 for both columns (j is even, so all pairs)
    for (int i = 0; i + 1 < j && i + 1 < m; i += 2) {
      const uint16_t* a0 = A + static_cast<size_t>(i) * lda;
      const uint16_t* a1 = A + static_cast<size_t>(i + 1) * lda;
      auto c00 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
      auto c01 = c00, c10 = c00, c11 = c00;
      for (int kk = 0; kk < k; kk += 16) {
        auto bv0 = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(b0 + kk), vl);
        auto bv1 = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(b1 + kk), vl);
        auto av0 = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(a0 + kk), vl);
        auto av1 = __riscv_vle16_v_bf16m2(
            reinterpret_cast<const __bf16*>(a1 + kk), vl);
        c00 = __riscv_vfwmaccbf16_vv_f32m4_tu(c00, av0, bv0, vl);
        c01 = __riscv_vfwmaccbf16_vv_f32m4_tu(c01, av0, bv1, vl);
        c10 = __riscv_vfwmaccbf16_vv_f32m4_tu(c10, av1, bv0, vl);
        c11 = __riscv_vfwmaccbf16_vv_f32m4_tu(c11, av1, bv1, vl);
      }
      C[static_cast<size_t>(i) + static_cast<size_t>(j) * ldc] =
          __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c00, zero, vl));
      C[static_cast<size_t>(i + 1) + static_cast<size_t>(j) * ldc] =
          __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c10, zero, vl));
      C[static_cast<size_t>(i) + static_cast<size_t>(j + 1) * ldc] =
          __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c01, zero, vl));
      C[static_cast<size_t>(i + 1) + static_cast<size_t>(j + 1) * ldc] =
          __riscv_vfmv_f_s_f32m1_f32(
              __riscv_vfredusum_vs_f32m4_f32m1(c11, zero, vl));
    }
    // row i = j: both columns; row i = j+1: column j+1 diagonal
    if (j < m) {
      dot2(j, b0, b1,
           C + static_cast<size_t>(j) + static_cast<size_t>(j) * ldc,
           C + static_cast<size_t>(j) + static_cast<size_t>(j + 1) * ldc);
    }
    if (j + 1 < m) {
      dot2(j + 1, b1, nullptr,
           C + static_cast<size_t>(j + 1) + static_cast<size_t>(j + 1) * ldc,
           nullptr);
    }
  }
  if (j < n) single_col(j);
}

}  // namespace vllm_riscv_gemm
