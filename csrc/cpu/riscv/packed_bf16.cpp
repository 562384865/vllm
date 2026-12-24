// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "packed_bf16.h"

#include <riscv_vector.h>

#include <cstddef>
#include <cstring>

#include "cpu/pacc/local_pack/pacc_pack.h"

namespace vllm::riscv {
namespace {

inline float to_float(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

inline vfloat32m4_t load_bf16(const uint16_t* p, size_t vl) {
#if defined(__riscv_zvfbfmin)
  auto x = __riscv_vle16_v_bf16m2(reinterpret_cast<const __bf16*>(p), vl);
  return __riscv_vfwcvtbf16_f_f_v_f32m4(x, vl);
#else
  auto x = __riscv_vle16_v_u16m2(p, vl);
  auto bits = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(x, vl), 16, vl);
  return __riscv_vreinterpret_v_u32m4_f32m4(bits);
#endif
}

inline void store_bf16(uint16_t* p, vfloat32m4_t x, size_t vl) {
#if defined(__riscv_zvfbfmin)
  __riscv_vse16_v_bf16m2(reinterpret_cast<__bf16*>(p),
                         __riscv_vfncvtbf16_f_f_w_bf16m2(x, vl), vl);
#else
  auto raw = __riscv_vreinterpret_v_f32m4_u32m4(x);
  auto lsb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(raw, 16, vl), 1, vl);
  raw = __riscv_vadd_vx_u32m4(__riscv_vadd_vv_u32m4(raw, lsb, vl), 0x7fff, vl);
  auto bits = __riscv_vnsrl_wx_u16m2(raw, 16, vl);
  auto nan = __riscv_vmfne_vv_f32m4_b8(x, x, vl);
  bits = __riscv_vmerge_vxm_u16m2(bits, 0x7fc0, nan, vl);
  __riscv_vse16_v_u16m2(p, bits, vl);
#endif
}

inline vfloat32m4_t add_bias(vfloat32m4_t x, Bias bias, size_t vl) {
  if (bias.bf16) {
    return __riscv_vfadd_vv_f32m4(x, load_bf16(bias.bf16, vl), vl);
  }
  if (bias.fp32) {
    return __riscv_vfadd_vv_f32m4(x, __riscv_vle32_v_f32m4(bias.fp32, vl), vl);
  }
  return x;
}

#if defined(__riscv_zvfbfwma)
template <bool BroadcastBias>
void dot_four_bf16(const uint16_t* common, const uint16_t* rows, int64_t stride,
                   int64_t k, Bias bias, uint16_t* out) {
  const auto* x = reinterpret_cast<const __bf16*>(common);
  const auto* w = reinterpret_cast<const __bf16*>(rows);
  const size_t max_vl = __riscv_vsetvlmax_e32m4();
  auto c0 = __riscv_vfmv_v_f_f32m4(0.0f, max_vl);
  auto c1 = c0;
  auto c2 = c0;
  auto c3 = c0;
  for (int64_t p = 0; p < k;) {
    const size_t vl = __riscv_vsetvl_e16m2(k - p);
    const auto shared = __riscv_vle16_v_bf16m2(x + p, vl);
    c0 = __riscv_vfwmaccbf16_vv_f32m4_tu(
        c0, __riscv_vle16_v_bf16m2(w + p, vl), shared, vl);
    c1 = __riscv_vfwmaccbf16_vv_f32m4_tu(
        c1, __riscv_vle16_v_bf16m2(w + stride + p, vl), shared, vl);
    c2 = __riscv_vfwmaccbf16_vv_f32m4_tu(
        c2, __riscv_vle16_v_bf16m2(w + 2 * stride + p, vl), shared, vl);
    c3 = __riscv_vfwmaccbf16_vv_f32m4_tu(
        c3, __riscv_vle16_v_bf16m2(w + 3 * stride + p, vl), shared, vl);
    p += vl;
  }
  const auto zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  const auto dot = [&](vfloat32m4_t acc) {
    return __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(acc, zero, max_vl));
  };
  const float dots[] = {dot(c0), dot(c1), dot(c2), dot(c3)};
  auto result = __riscv_vle32_v_f32m4(dots, 4);
  if constexpr (BroadcastBias) {
    if (bias.bf16 || bias.fp32) {
      const float value = bias.bf16 ? to_float(bias.bf16[0]) : bias.fp32[0];
      result = __riscv_vfadd_vf_f32m4(result, value, 4);
    }
  } else {
    result = add_bias(result, bias, 4);
  }
  store_bf16(out, result, 4);
}
#endif

template <int Rows, bool Partial = false>
void gemm_tile(const uint16_t* a, int64_t lda, const uint16_t* b, int64_t cols,
               int64_t k, Bias bias, uint16_t* out, int64_t ldout,
               float* partial = nullptr) {
  for (int64_t col = 0; col < cols;) {
    const size_t vl = __riscv_vsetvl_e32m4(cols - col);
    auto c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    auto c1 = c0;
    auto c2 = c0;
    auto c3 = c0;
    for (int64_t p = 0; p < k; ++p) {
      auto w = load_bf16(b + p * kPackTile + col, vl);
      c0 = __riscv_vfmacc_vf_f32m4(c0, to_float(a[p]), w, vl);
      if constexpr (Rows >= 2) {
        c1 = __riscv_vfmacc_vf_f32m4(c1, to_float(a[lda + p]), w, vl);
      }
      if constexpr (Rows >= 3) {
        c2 = __riscv_vfmacc_vf_f32m4(c2, to_float(a[2 * lda + p]), w, vl);
      }
      if constexpr (Rows == 4) {
        c3 = __riscv_vfmacc_vf_f32m4(c3, to_float(a[3 * lda + p]), w, vl);
      }
    }
    if constexpr (Partial) {
      __riscv_vse32_v_f32m4(partial + col, c0, vl);
    } else {
      const auto bv = bias.slice(col);
      store_bf16(out + col, add_bias(c0, bv, vl), vl);
      if constexpr (Rows >= 2) {
        store_bf16(out + ldout + col, add_bias(c1, bv, vl), vl);
      }
      if constexpr (Rows >= 3) {
        store_bf16(out + 2 * ldout + col, add_bias(c2, bv, vl), vl);
      }
      if constexpr (Rows == 4) {
        store_bf16(out + 3 * ldout + col, add_bias(c3, bv, vl), vl);
      }
    }
    col += vl;
  }
}

}  // namespace

void pack_bf16_tile(const uint16_t* src, int64_t stride, int64_t rows,
                    int64_t k, uint16_t* dst) {
  if (rows < kPackTile) {
    for (int64_t col = 0; col < k; ++col) {
      std::memset(dst + col * kPackTile + rows, 0,
                  (kPackTile - rows) * sizeof(uint16_t));
    }
  }
  pacc_transpose_e16_zve32x(rows, k, src, stride, dst, kPackTile);
}

void packed_bf16_gemm_tile(const uint16_t* a, int64_t lda, const uint16_t* b,
                           int64_t rows, int64_t cols, int64_t k, Bias bias,
                           uint16_t* out, int64_t ldout) {
  switch (rows) {
    case 1:
      return gemm_tile<1>(a, lda, b, cols, k, bias, out, ldout);
    case 2:
      return gemm_tile<2>(a, lda, b, cols, k, bias, out, ldout);
    case 3:
      return gemm_tile<3>(a, lda, b, cols, k, bias, out, ldout);
    case 4:
      return gemm_tile<4>(a, lda, b, cols, k, bias, out, ldout);
  }
}

void packed_bf16_row1_partial(const uint16_t* a, const uint16_t* b,
                              int64_t cols, int64_t k, float* partial) {
  gemm_tile<1, true>(a, 0, b, cols, k, {}, nullptr, 0, partial);
}

void reduce_bf16_partials(const float* partial, int64_t splits, int64_t cols,
                          Bias bias, uint16_t* out) {
  for (int64_t c = 0; c < cols;) {
    const size_t vl = __riscv_vsetvl_e32m4(cols - c);
    auto sum = __riscv_vle32_v_f32m4(partial + c, vl);
    for (int64_t s = 1; s < splits; ++s) {
      sum = __riscv_vfadd_vv_f32m4(
          sum, __riscv_vle32_v_f32m4(partial + s * kPackTile + c, vl), vl);
    }
    store_bf16(out + c, add_bias(sum, bias.slice(c), vl), vl);
    c += vl;
  }
}

void row_major_bf16_gemm_tile(const uint16_t* a, int64_t lda, const uint16_t* b,
                              int64_t ldb, int64_t rows, int64_t cols,
                              int64_t k, Bias bias, uint16_t* out,
                              int64_t ldout) {
  int64_t r = 0;
#if defined(__riscv_zvfbfwma)
  if (cols == 1 && ldout == 1) {
    for (; r + 4 <= rows; r += 4) {
      dot_four_bf16<true>(b, a + r * lda, lda, k, bias, out + r);
    }
  }
  if (rows == 1 && cols % 4 == 0) {
    // Share the activation load across four independent output columns.
    for (int64_t c = 0; c < cols; c += 4) {
      dot_four_bf16<false>(a, b + c * ldb, ldb, k, bias.slice(c), out + c);
    }
    return;
  }
#endif
  const size_t max_vl = __riscv_vsetvlmax_e32m4();
  for (; r < rows; ++r) {
    float dots[kPackTile];
    for (int64_t c = 0; c < cols; ++c) {
      auto acc = __riscv_vfmv_v_f_f32m4(0.0f, max_vl);
      for (int64_t p = 0; p < k;) {
        const size_t vl = __riscv_vsetvl_e32m4(k - p);
        auto x = load_bf16(a + r * lda + p, vl);
        auto w = load_bf16(b + c * ldb + p, vl);
        acc = __riscv_vfmacc_vv_f32m4_tu(acc, x, w, vl);
        p += vl;
      }
      auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
      dots[c] = __riscv_vfmv_f_s_f32m1_f32(
          __riscv_vfredusum_vs_f32m4_f32m1(acc, zero, max_vl));
    }
    store_bf16_output(dots, cols, bias, out + r * ldout);
  }
}

void store_bf16_output(const float* src, int64_t cols, Bias bias,
                       uint16_t* out) {
  for (int64_t c = 0; c < cols;) {
    const size_t vl = __riscv_vsetvl_e32m4(cols - c);
    auto x = __riscv_vle32_v_f32m4(src + c, vl);
    store_bf16(out + c, add_bias(x, bias.slice(c), vl), vl);
    c += vl;
  }
}

}  // namespace vllm::riscv
