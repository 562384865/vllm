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
      const size_t vl = __riscv_vsetvl_e32m8(32);
      if (vl == 32) {
        for (int j = 0; j < n; ++j) {
          float* c = C + static_cast<size_t>(j) * ldc;
          init_column(c, m, beta);
          {
            auto acc0 = __riscv_vle32_v_f32m8(c + 0, vl);
            auto acc1 = __riscv_vle32_v_f32m8(c + 32, vl);
            for (int kk = 0; kk < k; ++kk) {
              const size_t b_off =
                  static_cast<size_t>(kk) + static_cast<size_t>(j) * ldb;
              const uint16_t b_bits = B[b_off];
              if ((b_bits & 0x7fff) == 0) continue;
              const __bf16 b_bf = reinterpret_cast<const __bf16*>(B)[b_off];
              const uint16_t* a_row = A + static_cast<size_t>(kk) * lda;
              auto a0 = __riscv_vle16_v_bf16m4(
                  reinterpret_cast<const __bf16*>(a_row + 0), vl);
              acc0 = __riscv_vfwmaccbf16_vf_f32m8(acc0, b_bf, a0, vl);
              auto a1 = __riscv_vle16_v_bf16m4(
                  reinterpret_cast<const __bf16*>(a_row + 32), vl);
              acc1 = __riscv_vfwmaccbf16_vf_f32m8(acc1, b_bf, a1, vl);
            }
            __riscv_vse32_v_f32m8(c + 0, acc0, vl);
            __riscv_vse32_v_f32m8(c + 32, acc1, vl);
          }
          {
            auto acc0 = __riscv_vle32_v_f32m8(c + 64, vl);
            auto acc1 = __riscv_vle32_v_f32m8(c + 96, vl);
            for (int kk = 0; kk < k; ++kk) {
              const size_t b_off =
                  static_cast<size_t>(kk) + static_cast<size_t>(j) * ldb;
              const uint16_t b_bits = B[b_off];
              if ((b_bits & 0x7fff) == 0) continue;
              const __bf16 b_bf = reinterpret_cast<const __bf16*>(B)[b_off];
              const uint16_t* a_row = A + static_cast<size_t>(kk) * lda;
              auto a0 = __riscv_vle16_v_bf16m4(
                  reinterpret_cast<const __bf16*>(a_row + 64), vl);
              acc0 = __riscv_vfwmaccbf16_vf_f32m8(acc0, b_bf, a0, vl);
              auto a1 = __riscv_vle16_v_bf16m4(
                  reinterpret_cast<const __bf16*>(a_row + 96), vl);
              acc1 = __riscv_vfwmaccbf16_vf_f32m8(acc1, b_bf, a1, vl);
            }
            __riscv_vse32_v_f32m8(c + 64, acc0, vl);
            __riscv_vse32_v_f32m8(c + 96, acc1, vl);
          }
        }
        return;
      }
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

}  // namespace vllm_riscv_gemm
