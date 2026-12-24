// Adapted from
// https://github.com/sgl-project/sglang/tree/main/sgl-kernel/csrc/cpu

// clang-format off

#include <vector>

#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "vec_pack.h"

#if defined(__riscv_v)
#include <cstdlib>
#include <torch/library.h>

#include "cpu/riscv/causal_conv1d.h"
#include "cpu/riscv/gdn_decode.h"
#include "cpu/riscv/gdn_input_projection.h"
#include "cpu/riscv/gdn_lossless.h"
#include "cpu/riscv/packed_bf16.h"
#include "cpu/rms_norm_gated.hpp"
#endif

#if defined(__linux__) && defined(__riscv_v)
#include <cstdint>
#include <unistd.h>
#endif

#if defined(__riscv_v)
void pacc_transpose_e16_zve32x(size_t m, size_t n, const uint16_t* a,
                               size_t rsa, uint16_t* at, size_t rsat);
#endif

namespace {

#if defined(__riscv_v)
namespace gdn_rvv {

inline float bf16_to_f32_scalar(uint16_t bits) {
  const uint32_t raw = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

// 2^r polynomial with split log2(e) range reduction. Matches std::exp on
// float inputs to within 1 ULP.
inline vfloat32m4_t exp_f32m4(vfloat32m4_t reg, size_t vl) {
  constexpr float kLog2eHi = 1.44269502162933349609375f;
  constexpr float kLog2eLo = 1.9259629911266175e-8f;
  auto x = __riscv_vfmin_vf_f32m4(
      __riscv_vfmax_vf_f32m4(reg, -87.3365447505f, vl), 88.7228391117f, vl);
  auto xs = __riscv_vfmul_vf_f32m4(x, kLog2eHi, vl);
  auto ni = __riscv_vfcvt_x_f_v_i32m4(xs, vl);
  auto nf = __riscv_vfcvt_f_x_v_f32m4(ni, vl);
  auto hi = __riscv_vfmv_v_f_f32m4(kLog2eHi, vl);
  auto neg_nf = __riscv_vfmul_vf_f32m4(nf, -1.0f, vl);
  auto r = __riscv_vfmacc_vv_f32m4(neg_nf, x, hi, vl);
  r = __riscv_vfmacc_vf_f32m4(r, kLog2eLo, x, vl);
  auto p = __riscv_vfmv_v_f_f32m4(1.3215486790144307e-6f, vl);
  p = __riscv_vfmacc_vv_f32m4(
      __riscv_vfmv_v_f_f32m4(1.525273380405984e-5f, vl), p, r, vl);
  p = __riscv_vfmacc_vv_f32m4(
      __riscv_vfmv_v_f_f32m4(1.5403530393381608e-4f, vl), p, r, vl);
  p = __riscv_vfmacc_vv_f32m4(
      __riscv_vfmv_v_f_f32m4(1.3333558146428443e-3f, vl), p, r, vl);
  p = __riscv_vfmacc_vv_f32m4(
      __riscv_vfmv_v_f_f32m4(9.618129107628477e-3f, vl), p, r, vl);
  p = __riscv_vfmacc_vv_f32m4(
      __riscv_vfmv_v_f_f32m4(5.550410866482158e-2f, vl), p, r, vl);
  p = __riscv_vfmacc_vv_f32m4(
      __riscv_vfmv_v_f_f32m4(2.402265069591007e-1f, vl), p, r, vl);
  p = __riscv_vfmacc_vv_f32m4(
      __riscv_vfmv_v_f_f32m4(6.931471805599453e-1f, vl), p, r, vl);
  p = __riscv_vfmacc_vv_f32m4(__riscv_vfmv_v_f_f32m4(1.0f, vl), p, r, vl);
  auto be = __riscv_vadd_vx_i32m4(ni, 127, vl);
  be = __riscv_vmax_vx_i32m4(be, 0, vl);
  auto bits = __riscv_vsll_vx_i32m4(be, 23, vl);
  auto scale = __riscv_vreinterpret_v_i32m4_f32m4(bits);
  return __riscv_vfmul_vv_f32m4(p, scale, vl);
}

inline void store_bf16_strided(uint16_t* out, ptrdiff_t stride_bytes,
                               vfloat32m8_t value, size_t vl) {
  auto bits = __riscv_vreinterpret_v_f32m8_u32m8(value);
  auto rounded = __riscv_vnclipu_wx_u16m4(bits, 16, __RISCV_VXRM_RNE, vl);
  auto nan = __riscv_vmfne_vv_f32m8_b4(value, value, vl);
  auto packed = __riscv_vmerge_vxm_u16m4(rounded, 0x7fc0, nan, vl);
  __riscv_vsse16_v_u16m4(out, stride_bytes, packed, vl);
}

inline void store_bf16_zero(uint16_t* out, size_t vl) {
  __riscv_vse16_v_u16m4(out, __riscv_vmv_v_x_u16m4(0, vl), vl);
}

inline void store_bf16_zero_strided(uint16_t* out, ptrdiff_t stride_bytes,
                                    size_t vl) {
  __riscv_vsse16_v_u16m4(out, stride_bytes,
                         __riscv_vmv_v_x_u16m4(0, vl), vl);
}

}  // namespace gdn_rvv
#endif

// [NOTE] GDN Optimizations on AMX CPU
//   * intra loop: fuse `kkt_solve` and `recompute_w_u` so as to avoid materialize `A`.
//   * inter loop: fuse `recompute_w_u` and `update_v` so as to avoid materialize `h` and `v_new`.
//   * intra loop parallel on H instead of Hv, remove duplicated key @ key.T
//   * fuse format pack with elemwise OP as much as possible.
//   * update state (FP32) with amx-bf16 where C(FP32) += A(BF16) * B(BF16)
//   * compile time mask out upper triangular part in decay mask and tril solve, reduce fma needed.

// * convert to vnni format， expect contiguous input and output
//     from [K/2, 2, N] FP32 to [K/2, N, 2] BF16
// * update src = src * exp(g_last)
template <typename scalar_t, int K, int N>
void pack_vnni2(scalar_t* __restrict__ dst, float* __restrict__ src, const float g_last, int ld_src, int ld_dst) {
  static_assert(K % 32 == 0);
  static_assert(N % 32 == 0);

  const float scale = std::exp(g_last);
#if defined(CPU_CAPABILITY_AVX512)
  constexpr int KB = K / 2;
  constexpr int NB = N / 32;

  __m512i s0, s1, d0, d1;
  __m512 vd = _mm512_set1_ps(scale);

  const auto trans = [&](auto i) {
    constexpr int kb = i / NB;
    constexpr int nb = i % NB;

    // [K/2, 2, N/32, 32] -> [K/2, N/32, 32, 2]
    constexpr int k0 = kb * 2 + 0;
    constexpr int k1 = kb * 2 + 1;
    __m512 v00 = _mm512_loadu_ps(src + k0 * ld_src + nb * 32);
    __m512 v01 = _mm512_loadu_ps(src + k0 * ld_src + nb * 32 + 16);
    __m512 v10 = _mm512_loadu_ps(src + k1 * ld_src + nb * 32);
    __m512 v11 = _mm512_loadu_ps(src + k1 * ld_src + nb * 32 + 16);
    s0 = (__m512i)_mm512_cvtne2ps_pbh(v01, v00);
    s1 = (__m512i)_mm512_cvtne2ps_pbh(v11, v10);

    std::tie(d0, d1) = transpose_2x32_16bit(s0, s1);
    _mm512_storeu_si512(dst + kb * ld_dst * 2 + nb * 32 * 2, d0);
    _mm512_storeu_si512(dst + kb * ld_dst * 2 + nb * 32 * 2 + 32, d1);

    // update src = src * exp(g_last)
    _mm512_storeu_ps(src + k0 * ld_src + nb * 32, _mm512_mul_ps(v00, vd));
    _mm512_storeu_ps(src + k0 * ld_src + nb * 32 + 16, _mm512_mul_ps(v01, vd));
    _mm512_storeu_ps(src + k1 * ld_src + nb * 32, _mm512_mul_ps(v10, vd));
    _mm512_storeu_ps(src + k1 * ld_src + nb * 32 + 16, _mm512_mul_ps(v11, vd));
  };
  Unroll<KB * NB>{}(trans);
#else
  // [K/2, 2, N] -> [K/2, N, 2]
  for (int k = 0; k < K; k += 2) {
    for (int n = 0; n < N; ++n) {
      const float v0 = src[(k + 0) * ld_src + n];
      const float v1 = src[(k + 1) * ld_src + n];
      dst[(k >> 1) * ld_dst * 2 + n * 2 + 0] = static_cast<scalar_t>(v0);
      dst[(k >> 1) * ld_dst * 2 + n * 2 + 1] = static_cast<scalar_t>(v1);
      src[(k + 0) * ld_src + n] = v0 * scale;
      src[(k + 1) * ld_src + n] = v1 * scale;
    }
  }
#endif
}

template <typename state_t>
inline void store_state_vec2(
    state_t* __restrict__ dst,
    const at::vec::Vectorized<float>& src0,
    const at::vec::Vectorized<float>& src1) {
  if constexpr (std::is_same_v<state_t, float>) {
    src0.store(dst);
    src1.store(dst + at::vec::Vectorized<float>::size());
  } else {
    auto state_vec = convert_from_float_ext<state_t>(src0, src1);
    state_vec.store(dst);
  }
}

// Like store_state_vec2, but bypasses the cache when possible: for state that
// will not be read again until a later step, this saves the RFO read.
template <typename state_t>
inline void stream_state_vec2(
    state_t* __restrict__ dst,
    const at::vec::Vectorized<float>& src0,
    const at::vec::Vectorized<float>& src1) {
#if defined(CPU_CAPABILITY_AVX512)
  if ((reinterpret_cast<std::uintptr_t>(dst) & 63) == 0) {
    if constexpr (std::is_same_v<state_t, float>) {
      _mm512_stream_ps(dst, __m512(src0));
      _mm512_stream_ps(dst + 16, __m512(src1));
    } else {
      auto state_vec = convert_from_float_ext<state_t>(src0, src1);
      _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), __m512i(state_vec));
    }
    return;
  }
#endif
  store_state_vec2<state_t>(dst, src0, src1);
}

template <typename scalar_t, int SIZE>
inline void fill_stub(scalar_t* __restrict__ out, float val) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = Vec::size();
  static_assert(SIZE % kVecSize == 0);
  const Vec data_vec = Vec(static_cast<scalar_t>(val));
#pragma GCC unroll 8
  for (int d = 0; d < SIZE; d += kVecSize) {
    data_vec.store(out + d);
  }
}

// Portable fallback for non-AVX512 builds (ARM/NEON, old x86 without
// AVX512BF16), vectorized via at::vec::Vectorized<T> (portable across
// AVX2/NEON/generic) mirroring the idioms used elsewhere in this file (see
// l2norm_fwd_kernel_impl's predecessor and fused_gdn_gating_kernel_impl):
// bVec/fVec pairs with convert_to_float/convert_from_float for bf16<->float,
// plain scalar tails for remainders. Two kernels (cumsum_kernel,
// update_key_kernel) write a transposed layout relative to their vectorized
// read axis; those vectorize the load/compute and unpack lanes for the
// (unavoidably strided) store.
template <typename scalar_t, int D, bool has_scale>
struct l2norm_kernel {
  static inline void apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, float eps) {
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int bVecSize = bVec::size();
    const float scale = 1.f / std::sqrt(static_cast<float>(D));

    fVec sum_fvec0(0.f), sum_fvec1(0.f);
    int d = 0;
    for (; d <= D - bVecSize; d += bVecSize) {
      bVec in_bvec = bVec::loadu(input + d);
      fVec in0, in1;
      std::tie(in0, in1) = at::vec::convert_to_float(in_bvec);
      sum_fvec0 = sum_fvec0 + in0 * in0;
      sum_fvec1 = sum_fvec1 + in1 * in1;
    }
    float sqsum = vec_reduce_sum(sum_fvec0 + sum_fvec1);
    for (; d < D; ++d) {
      float v = static_cast<float>(input[d]);
      sqsum += v * v;
    }

    float rscale = 1.f / std::sqrt(sqsum + eps);
    fVec rscale_fvec(rscale);
    fVec scale_fvec(scale);
    d = 0;
    for (; d <= D - bVecSize; d += bVecSize) {
      bVec in_bvec = bVec::loadu(input + d);
      fVec in0, in1;
      std::tie(in0, in1) = at::vec::convert_to_float(in_bvec);
      in0 = in0 * rscale_fvec;
      in1 = in1 * rscale_fvec;
      if constexpr (has_scale) {
        in0 = in0 * scale_fvec;
        in1 = in1 * scale_fvec;
      }
      bVec out_bvec = at::vec::convert_from_float<scalar_t>(in0, in1);
      out_bvec.store(out + d);
    }
    for (; d < D; ++d) {
      float v = static_cast<float>(input[d]) * rscale;
      if constexpr (has_scale) {
        v *= scale;
      }
      out[d] = static_cast<scalar_t>(v);
    }
  }
};

#if defined(__riscv_v)
template <int D, bool has_scale>
struct l2norm_kernel<at::BFloat16, D, has_scale> {
  static inline void apply(at::BFloat16* __restrict__ out,
                           const at::BFloat16* __restrict__ input, float eps) {
    static_assert(D % 16 == 0);
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    const auto* src = reinterpret_cast<const uint16_t*>(input);
    auto* dst = reinterpret_cast<uint16_t*>(out);

    const size_t vl16 = 16;
    vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.f, vl16);
    for (int d = 0; d < D; d += 16) {
      auto bits = __riscv_vle16_v_u16m2(src + d, vl16);
      auto wide = __riscv_vsll_vx_u32m4(
          __riscv_vzext_vf2_u32m4(bits, vl16), 16, vl16);
      auto x = __riscv_vreinterpret_v_u32m4_f32m4(wide);
      sum = __riscv_vfmacc_vv_f32m4(sum, x, x, vl16);
    }
    alignas(64) float lanes[16];
    __riscv_vse32_v_f32m4(lanes, sum, vl16);
    const float t0 = lanes[0] + lanes[8];
    const float t1 = lanes[1] + lanes[9];
    const float t2 = lanes[2] + lanes[10];
    const float t3 = lanes[3] + lanes[11];
    const float t4 = lanes[4] + lanes[12];
    const float t5 = lanes[5] + lanes[13];
    const float t6 = lanes[6] + lanes[14];
    const float t7 = lanes[7] + lanes[15];
    const float sqsum =
        (((((((t0 + t1) + t2) + t3) + t4) + t5) + t6) + t7);
    const float rscale = 1.f / std::sqrt(sqsum + eps);

    for (int d = 0; d < D;) {
      const size_t vl = __riscv_vsetvl_e32m8(D - d);
      auto x = vllm::riscv::gdn::load_bf16(src + d, vl);
      x = __riscv_vfmul_vf_f32m8(x, rscale, vl);
      if constexpr (has_scale) {
        x = __riscv_vfmul_vf_f32m8(x, scale, vl);
      }
      vllm::riscv::gdn::store_bf16(dst + d, x, vl);
      d += static_cast<int>(vl);
    }
  }
};
#endif

#if defined(CPU_CAPABILITY_AVX512)
template <int D, bool has_scale>
struct l2norm_kernel<at::BFloat16, D, has_scale> {
  static inline void apply(at::BFloat16* __restrict__ out, const at::BFloat16* __restrict__ input, float eps) {
    static_assert(D % 32 == 0);
    constexpr int COLS = D / 32;

    __m512bh va[COLS];
    __m512 vrscale;

    const float scale = 1.f / std::sqrt(D);
    __m512 vscale = _mm512_set1_ps(scale);

    // step 1: load input and do reduce with avx512-bf16
    __m512 vsum = _mm512_set1_ps(0.f);
    auto reduce = [&](auto col) {
      va[col] = (__m512bh)(_mm512_loadu_si512(input + col * 32));
      vsum = _mm512_dpbf16_ps(vsum, va[col], va[col]);
    };
    Unroll<COLS>{}(reduce);

    float sqsum = _mm512_reduce_add_ps(vsum);
    float rscale = 1.f / std::sqrt(sqsum + eps);
    vrscale = _mm512_set1_ps(rscale);

    // step 2: apply scale to output
    auto map = [&](auto col) {
      __m512i a16 = (__m512i)va[col];
      __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0));
      __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1));
      va0 = _mm512_mul_ps(va0, vrscale);
      va1 = _mm512_mul_ps(va1, vrscale);
      // keep the mul order same as torch code:
      //   query = l2norm(query) * scale
      if constexpr (has_scale) {
        va0 = _mm512_mul_ps(va0, vscale);
        va1 = _mm512_mul_ps(va1, vscale);
      }
      _mm512_storeu_si512(out + col * 32, (__m512i)(_mm512_cvtne2ps_pbh(va1, va0)));
    };
    Unroll<COLS>{}(map);
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE, int BLOCK_H>
struct cumsum_kernel {
  static inline void apply(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      int mb_size,
      int hb_size,
      int ld_src,
      int ld_dst) {
    // out: [hb_size valid rows, CHUNK_SIZE] within a [BLOCK_H, ld_dst] buffer
    // input: [mb_size valid rows, hb_size] within a [CHUNK_SIZE(padded), ld_src] buffer
    // input is contiguous along j (vectorize the load/accumulate); out is
    // contiguous along i instead (transposed), so the store is per-lane.
    using Vec = at::vec::Vectorized<scalar_t>;
    constexpr int VecSize = Vec::size();
    alignas(64) scalar_t lane_buf[VecSize];
    int j = 0;
    for (; j <= hb_size - VecSize; j += VecSize) {
      Vec running(static_cast<scalar_t>(0));
      for (int i = 0; i < CHUNK_SIZE; ++i) {
        if (i < mb_size) {
          running = running + Vec::loadu(input + i * ld_src + j);
        }
        running.store(lane_buf);
        for (int lane = 0; lane < VecSize; ++lane) {
          out[(j + lane) * ld_dst + i] = lane_buf[lane];
        }
      }
    }
    for (; j < hb_size; ++j) {
      float running = 0.f;
      for (int i = 0; i < CHUNK_SIZE; ++i) {
        if (i < mb_size) {
          running += static_cast<float>(input[i * ld_src + j]);
        }
        out[j * ld_dst + i] = static_cast<scalar_t>(running);
      }
    }
  }
};

#if defined(__riscv_v)
template <int CHUNK_SIZE, int BLOCK_H>
struct cumsum_kernel<float, CHUNK_SIZE, BLOCK_H> {
  static inline void apply(float* __restrict__ out,
                           const float* __restrict__ input, int mb_size,
                           int hb_size, int ld_src, int ld_dst) {
    static_assert(BLOCK_H == 16);
    TORCH_CHECK(hb_size > 0 && hb_size <= BLOCK_H);
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(hb_size));
    auto running = __riscv_vfmv_v_f_f32m4(0.f, vl);
    const ptrdiff_t stride_bytes =
        static_cast<ptrdiff_t>(ld_dst) * static_cast<ptrdiff_t>(sizeof(float));
    for (int i = 0; i < CHUNK_SIZE; ++i) {
      if (i < mb_size) {
        auto v =
            __riscv_vle32_v_f32m4(input + static_cast<size_t>(i) * ld_src, vl);
        running = __riscv_vfadd_vv_f32m4(running, v, vl);
      }
      __riscv_vsse32_v_f32m4(out + i, stride_bytes, running, vl);
    }
  }
};
#endif

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, int BLOCK_H>
struct cumsum_kernel<float, CHUNK_SIZE, BLOCK_H> {
  static inline void
  apply(float* __restrict__ out, const float* __restrict__ input, int mb_size, int hb_size, int ld_src, int ld_dst) {
    // vector length of fp32 for avx512
    static_assert(BLOCK_H == 16);
    TORCH_CHECK(hb_size > 0 && hb_size <= BLOCK_H);
    const __mmask16 vmask = static_cast<__mmask16>((1u << hb_size) - 1u);

    __m512i va[16];
    __m512 vsum = _mm512_set1_ps(0.f);

    for (int i = 0; i < CHUNK_SIZE; i += 16) {
      // load input data
      Unroll<16>{}([&](auto j) {
        __m512 v;
        if (i + j < mb_size) {
          v = _mm512_maskz_loadu_ps(vmask, input + (i + j) * ld_src);
        } else {
          v = _mm512_setzero_ps();
        }
        vsum = _mm512_add_ps(vsum, v);
        va[j] = _mm512_castps_si512(vsum);
      });
      // transpose
      transpose_16x16_32bit(va);
      // store output data
      Unroll<16>{}([&](auto j) {
        if (j < hb_size) {
          _mm512_storeu_si512(out + j * ld_dst + i, va[j]);
        }
      });
    }
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE>
struct decay_mask_kernel {
  // decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
  static inline void apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, int size) {
    using Vec = at::vec::Vectorized<scalar_t>;
    constexpr int VecSize = Vec::size();
    const Vec zero(static_cast<scalar_t>(0));
    for (int row = 0; row < size; ++row) {
      scalar_t* dst = out + row * CHUNK_SIZE;
      Vec g_row(input[row]);
      Vec limit_vec(static_cast<scalar_t>(row));
      int col = 0;
      for (; col <= row && col <= CHUNK_SIZE - VecSize; col += VecSize) {
        Vec g_col = Vec::loadu(input + col);
        Vec vc = (g_row - g_col).exp_u20();
        if (col + VecSize > row + 1) {
          Vec idx = Vec::arange(static_cast<scalar_t>(col), static_cast<scalar_t>(1));
          vc = Vec::blendv(zero, vc, idx <= limit_vec);
        }
        vc.store(dst + col);
      }
      for (; col <= row; ++col) {
        dst[col] = static_cast<scalar_t>(std::exp(static_cast<float>(input[row]) - static_cast<float>(input[col])));
      }
      std::fill_n(dst + col, CHUNK_SIZE - col, static_cast<scalar_t>(0));
    }
  }
};

#if defined(__riscv_v)
template <int CHUNK_SIZE>
struct decay_mask_kernel<float, CHUNK_SIZE> {
  static inline void apply(float* __restrict__ out,
                           const float* __restrict__ input, int size) {
    for (int row = 0; row < size; ++row) {
      float* dst = out + row * CHUNK_SIZE;
      for (int col = 0; col < CHUNK_SIZE;) {
        const size_t vl =
            __riscv_vsetvl_e32m4(static_cast<size_t>(CHUNK_SIZE - col));
        const auto ids = __riscv_vadd_vx_u32m4(
            __riscv_vid_v_u32m4(vl), static_cast<uint32_t>(col), vl);
        const auto mask = __riscv_vmsleu_vx_u32m4_b8(
            ids, static_cast<uint32_t>(row), vl);
        const auto gcol = __riscv_vle32_v_f32m4(input + col, vl);
        const auto grow = __riscv_vfmv_v_f_f32m4(input[row], vl);
        const auto diff = __riscv_vfsub_vv_f32m4(grow, gcol, vl);
        const auto e = gdn_rvv::exp_f32m4(diff, vl);
        const auto zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const auto outv = __riscv_vmerge_vvm_f32m4(zero, e, mask, vl);
        __riscv_vse32_v_f32m4(dst + col, outv, vl);
        col += static_cast<int>(vl);
      }
    }
  }
};
#endif

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE>
struct decay_mask_kernel<float, CHUNK_SIZE> {
  static inline void apply(float* __restrict__ out, const float* __restrict__ input, int /*size*/) {
    static_assert(CHUNK_SIZE % 16 == 0);

    constexpr int ROWS = CHUNK_SIZE;
    constexpr int COLS = CHUNK_SIZE / 16;

    __m512 va;
    __m512 vb[COLS];

    // step 1: load g[j]
    auto loadb = [&](auto i) { vb[i] = _mm512_loadu_ps(input + i * 16); };
    Unroll<COLS>{}(loadb);

    // step2: exp(g[i] - g[j])
    auto compute = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = _mm512_set1_ps(input[row]);
      }

      // mask vb[col] (already loaded in step 1) for the lower-triangular region
      constexpr int len = std::max(0, std::min(row + 1 - col * 16, 16));

      __m512 vc;
      if constexpr (len == 16) {
        vc = _mm512_fexp_u20_ps(va - vb[col]);
      } else if constexpr (len == 0) {
        vc = _mm512_setzero_ps();
      } else {
        vc = _mm512_fexp_u20_ps(va - vb[col]);
        // do mask for vc
        constexpr __mmask16 vmask = (1 << len) - 1;
        vc = _mm512_mask_blend_ps(vmask, _mm512_setzero_ps(), vc);
      }
      _mm512_storeu_ps(out + row * CHUNK_SIZE + col * 16, vc);
    };
    Unroll<ROWS * COLS>{}(compute);
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE, bool has_beta>
struct apply_mask_kernel {
  // has_beta:  attn2 = -attn * beta * d  (strict lower, col < row)
  // !has_beta: attn2 = attn * d         (lower incl. diagonal, col <= row)
  static inline void apply(
      scalar_t* __restrict__ attn2,
      const float* __restrict__ attn,
      const scalar_t* __restrict__ beta,
      const float* __restrict__ d,
      int size,
      int b_stride = 0) {
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int fVecSize = fVec::size();
    constexpr int bVecSize = bVec::size();
    const fVec zero(0.f);
    for (int row = 0; row < size; ++row) {
      scalar_t* dst = attn2 + row * CHUNK_SIZE;
      int col_limit = has_beta ? row : row + 1;
      float beta_val = 1.f;
      if constexpr (has_beta) {
        beta_val = -static_cast<float>(beta[row * b_stride]);
      }
      fVec beta_fvec(beta_val);
      fVec limit_fvec(static_cast<float>(col_limit));
      int col = 0;
      for (; col < col_limit && col <= CHUNK_SIZE - bVecSize; col += bVecSize) {
        fVec a0 = fVec::loadu(attn + row * CHUNK_SIZE + col);
        fVec a1 = fVec::loadu(attn + row * CHUNK_SIZE + col + fVecSize);
        fVec d0 = fVec::loadu(d + row * CHUNK_SIZE + col);
        fVec d1 = fVec::loadu(d + row * CHUNK_SIZE + col + fVecSize);
        fVec v0 = a0 * beta_fvec * d0;
        fVec v1 = a1 * beta_fvec * d1;
        if (col + bVecSize > col_limit) {
          fVec idx0 = fVec::arange(static_cast<float>(col), 1.f);
          fVec idx1 = fVec::arange(static_cast<float>(col + fVecSize), 1.f);
          v0 = fVec::blendv(zero, v0, idx0 < limit_fvec);
          v1 = fVec::blendv(zero, v1, idx1 < limit_fvec);
        }
        bVec out_bvec = at::vec::convert_from_float<scalar_t>(v0, v1);
        out_bvec.store(dst + col);
      }
      for (; col < col_limit; ++col) {
        dst[col] = static_cast<scalar_t>(attn[row * CHUNK_SIZE + col] * beta_val * d[row * CHUNK_SIZE + col]);
      }
      std::fill_n(dst + col, CHUNK_SIZE - col, static_cast<scalar_t>(0));
    }
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, bool has_beta>
struct apply_mask_kernel<at::BFloat16, CHUNK_SIZE, has_beta> {
  static inline void apply(
      at::BFloat16* __restrict__ attn2,
      const float* __restrict__ attn,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ d,
      int size,
      int b_stride = 0) {
    static_assert(CHUNK_SIZE % 16 == 0);

    constexpr int ROWS = CHUNK_SIZE;
    constexpr int COLS = CHUNK_SIZE / 16;

    __m512 vbeta;

    // has_beta: attn2 = -attn * beta * d  (strict lower)
    // !has_beta: attn2 = attn * d         (lower incl. diagonal)
    auto compute = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      constexpr int len =
          has_beta ? std::max(0, std::min(row - col * 16, 16)) : std::max(0, std::min(row + 1 - col * 16, 16));
      if (row < size) {
        if constexpr (has_beta) {
          if constexpr (col == 0) {
            vbeta = _mm512_set1_ps(-static_cast<float>(beta[row * b_stride]));
          }
        }

        __m512 vc;
        if constexpr (len == 0) {
          vc = _mm512_setzero_ps();
        } else {
          constexpr __mmask16 vmask = (1 << len) - 1;
          __m512 va = _mm512_maskz_loadu_ps(vmask, attn + row * CHUNK_SIZE + col * 16);
          __m512 vd = _mm512_maskz_loadu_ps(vmask, d + row * CHUNK_SIZE + col * 16);
          if constexpr (has_beta) {
            vc = _mm512_mul_ps(_mm512_mul_ps(va, vbeta), vd);
          } else {
            vc = _mm512_mul_ps(va, vd);
          }
        }
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(attn2 + row * CHUNK_SIZE + col * 16), (__m256i)(_mm512_cvtneps_pbh(vc)));
      }
    };
    Unroll<ROWS * COLS>{}(compute);
  }
};
#endif


#if defined(__riscv_v)
template <int CHUNK_SIZE, bool has_beta>
struct apply_mask_kernel<at::BFloat16, CHUNK_SIZE, has_beta> {
  static inline void apply(
      at::BFloat16* __restrict__ attn2,
      const float* __restrict__ attn,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ d,
      int size,
      int b_stride = 0) {
    static_assert(CHUNK_SIZE % 32 == 0);
    constexpr int kLanes = 32;
    auto* out = reinterpret_cast<uint16_t*>(attn2);
    const auto* beta_bits = reinterpret_cast<const uint16_t*>(beta);
    for (int row = 0; row < size; ++row) {
      uint16_t* dst = out + row * CHUNK_SIZE;
      const int col_limit = has_beta ? row : row + 1;
      float beta_val = 1.f;
      if constexpr (has_beta) {
        beta_val = -gdn_rvv::bf16_to_f32_scalar(
            beta_bits[static_cast<size_t>(row) * b_stride]);
      }
      for (int col = 0; col < CHUNK_SIZE; col += kLanes) {
        const int valid = col_limit - col;
        if (valid <= 0) {
          gdn_rvv::store_bf16_zero(
              dst + col, static_cast<size_t>(std::min(kLanes, CHUNK_SIZE - col)));
          continue;
        }
        const size_t vl = __riscv_vsetvl_e32m8(
            static_cast<size_t>(std::min(valid, kLanes)));
        auto av = __riscv_vle32_v_f32m8(attn + row * CHUNK_SIZE + col, vl);
        auto dv = __riscv_vle32_v_f32m8(d + row * CHUNK_SIZE + col, vl);
        if constexpr (has_beta) {
          av = __riscv_vfmul_vf_f32m8(av, beta_val, vl);
        }
        auto value = __riscv_vfmul_vv_f32m8(av, dv, vl);
        vllm::riscv::gdn::store_bf16(dst + col, value, vl);
        if (valid < kLanes) {
          const int rem_start = col + valid;
          const int rem_end = std::min(col + kLanes, CHUNK_SIZE);
          if (rem_start < rem_end) {
            gdn_rvv::store_bf16_zero(
                dst + rem_start, static_cast<size_t>(rem_end - rem_start));
          }
        }
      }
    }
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE>
struct solve_tril_kernel {
  // (I + L)^{-1} via forward substitution, L = strict-lower part of attn2.
  static inline void apply(scalar_t* __restrict__ attn2, int size) {
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int fVecSize = fVec::size();
    constexpr int bVecSize = bVec::size();

    // for len == 0 and row < size, we don't have to write back zero again
    // as in `apply_mask_kernel`, we already set zero for the upper-triangular region
    for (int i = 1; i < size; ++i) {
      scalar_t* __restrict__ row_ptr = attn2 + i * CHUNK_SIZE;
      float vsum[CHUNK_SIZE];
      int j = 0;
      for (; j <= i - bVecSize; j += bVecSize) {
        bVec row_bvec = bVec::loadu(row_ptr + j);
        fVec f0, f1;
        std::tie(f0, f1) = at::vec::convert_to_float(row_bvec);
        f0.store(vsum + j);
        f1.store(vsum + j + fVecSize);
      }
      for (; j < i; ++j) {
        vsum[j] = static_cast<float>(row_ptr[j]);
      }

      // row = attn[..., i, :i].clone()
      // sub = attn[..., :i, :i].clone()
      // vsum = row + (row.unsqueeze(-1) * sub).sum(-2)
      for (int k = 0; k < i; ++k) {
        // read BEFORE row_ptr is written back below (row k was finalized in
        // an earlier outer iteration; row i itself is untouched until the
        // final write-back after this loop)
        float va = static_cast<float>(row_ptr[k]);
        fVec va_vec(va);
        const scalar_t* __restrict__ row_k_ptr = attn2 + k * CHUNK_SIZE;
        int jj = 0;
        for (; jj <= k - bVecSize; jj += bVecSize) {
          bVec rk_bvec = bVec::loadu(row_k_ptr + jj);
          fVec rk0, rk1;
          std::tie(rk0, rk1) = at::vec::convert_to_float(rk_bvec);
          fVec vsum0 = fVec::loadu(vsum + jj);
          fVec vsum1 = fVec::loadu(vsum + jj + fVecSize);
          vsum0 = vsum0 + va_vec * rk0;
          vsum1 = vsum1 + va_vec * rk1;
          vsum0.store(vsum + jj);
          vsum1.store(vsum + jj + fVecSize);
        }
        for (; jj < k; ++jj) {
          vsum[jj] += va * static_cast<float>(row_k_ptr[jj]);
        }
      }

      j = 0;
      for (; j <= i - bVecSize; j += bVecSize) {
        fVec f0 = fVec::loadu(vsum + j);
        fVec f1 = fVec::loadu(vsum + j + fVecSize);
        bVec out_bvec = at::vec::convert_from_float<scalar_t>(f0, f1);
        out_bvec.store(row_ptr + j);
      }
      for (; j < i; ++j) {
        row_ptr[j] = static_cast<scalar_t>(vsum[j]);
      }
    }

    // attn = attn + torch.eye(chunk_size)
    for (int i = 0; i < size; ++i) {
      attn2[i * CHUNK_SIZE + i] = static_cast<scalar_t>(static_cast<float>(attn2[i * CHUNK_SIZE + i]) + 1.f);
    }
  }
};

#if defined(__riscv_v)
template <int CHUNK_SIZE>
struct solve_tril_kernel<at::BFloat16, CHUNK_SIZE> {
  static inline void apply(at::BFloat16* __restrict__ attn2, int size) {
    for (int i = 1; i < size; ++i) {
      auto* row = attn2 + i * CHUNK_SIZE;
      for (int col = 0; col < i;) {
        const size_t vl = __riscv_vsetvl_e32m8(i - col);
        auto* dst = reinterpret_cast<uint16_t*>(row + col);
        auto sum = vllm::riscv::gdn::load_bf16(dst, vl);
        // Higher columns only depend on coefficients to their right, so
        // finishing this vector cannot overwrite a later coefficient.
        for (int k = col + 1; k < i; ++k) {
          const size_t active = std::min<size_t>(k - col, vl);
          const auto* src = reinterpret_cast<const uint16_t*>(attn2 + k * CHUNK_SIZE + col);
          const auto previous = vllm::riscv::gdn::load_bf16(src, active);
          sum = __riscv_vfmacc_vf_f32m8_tu(sum, static_cast<float>(row[k]), previous, active);
        }
        vllm::riscv::gdn::store_bf16(dst, sum, vl);
        col += vl;
      }
    }
    for (int i = 0; i < size; ++i) {
      auto& diagonal = attn2[i * CHUNK_SIZE + i];
      diagonal = at::BFloat16(static_cast<float>(diagonal) + 1.f);
    }
  }
};
#elif defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE>
struct solve_tril_kernel<at::BFloat16, CHUNK_SIZE> {
  static inline void apply(at::BFloat16* __restrict__ attn2, int size) {
    static_assert(CHUNK_SIZE % 16 == 0);

    constexpr int COLS = CHUNK_SIZE / 16;

    __m512 va;
    __m512 vb[COLS];
    __m512 vsum[COLS];

    // for len == 0 and row < size, we don't have to write back zero again
    // as in `apply_mask_kernel`, we already set zero for the upper-triangular region
    for (int i = 1; i < size; ++i) {
      // load row attn[..., i, :i]
      at::BFloat16* __restrict__ row_ptr = attn2 + i * CHUNK_SIZE;
      Unroll<COLS>{}([&](auto col) {
        int len = std::min(i - col * 16, 16);
        if (len > 0) {
          const __mmask16 vmask = (1 << len) - 1;
          vsum[col] = CVT_BF16_TO_FP32(_mm256_maskz_loadu_epi16(vmask, row_ptr + col * 16));
        }
      });

      // row = attn[..., i, :i].clone()
      // sub = attn[..., :i, :i].clone()
      // vsum = row + (row.unsqueeze(-1) * sub).sum(-2)
      for (int k = 0; k < i; ++k) {
        va = _mm512_set1_ps(static_cast<float>(row_ptr[k]));

        const at::BFloat16* __restrict__ row_k_ptr = attn2 + k * CHUNK_SIZE;
        Unroll<COLS>{}([&](auto col) {
          int len = std::min(k - col * 16, 16);
          if (len > 0) {
            const __mmask16 vmask = (1 << len) - 1;
            vb[col] = CVT_BF16_TO_FP32(_mm256_maskz_loadu_epi16(vmask, row_k_ptr + col * 16));
            vsum[col] = _mm512_fmadd_ps(va, vb[col], vsum[col]);
          }
        });
      }

      // attn[..., i, :i] = vsum
      Unroll<COLS>{}([&](auto col) {
        int len = std::min(i - col * 16, 16);
        if (len > 0) {
          const __mmask16 vmask = (1 << len) - 1;
          _mm256_mask_storeu_epi16(row_ptr + col * 16, vmask, (__m256i)(_mm512_cvtneps_pbh(vsum[col])));
        }
      });
    }

    // attn = attn + torch.eye(chunk_size)
    for (int i = 0; i < size; ++i) {
      attn2[i * CHUNK_SIZE + i] += 1.f;
    }
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE, int D, bool has_beta, bool has_g>
struct apply_beta_kernel {
  static inline void apply(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      const scalar_t* __restrict__ beta,
      const float* __restrict__ g,
      int size,
      int ld_src,
      int ld_dst,
      int b_stride) {
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int fVecSize = fVec::size();
    constexpr int bVecSize = bVec::size();

    for (int i = 0; i < size; ++i) {
      float scale = 1.f;
      if constexpr (has_beta) {
        scale *= static_cast<float>(beta[i * b_stride]);
      }
      if constexpr (has_g) {
        scale *= std::exp(g[i]);
      }
      fVec scale_fvec(scale);
      int d = 0;
      for (; d <= D - bVecSize; d += bVecSize) {
        bVec in_bvec = bVec::loadu(input + i * ld_src + d);
        fVec in0, in1;
        std::tie(in0, in1) = at::vec::convert_to_float(in_bvec);
        in0 = in0 * scale_fvec;
        in1 = in1 * scale_fvec;
        bVec out_bvec = at::vec::convert_from_float<scalar_t>(in0, in1);
        out_bvec.store(out + i * ld_dst + d);
      }
      for (; d < D; ++d) {
        out[i * ld_dst + d] = static_cast<scalar_t>(static_cast<float>(input[i * ld_src + d]) * scale);
      }
    }
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, int D, bool has_beta, bool has_g>
struct apply_beta_kernel<at::BFloat16, CHUNK_SIZE, D, has_beta, has_g> {
  static inline void apply(
      at::BFloat16* __restrict__ out,
      const at::BFloat16* __restrict__ input,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ g,
      int size,
      int ld_src,
      int ld_dst,
      int b_stride) {
    static_assert(D % 32 == 0);
    constexpr int COLS = D / 16;

    // get g.exp() and g is padded to CHUNK_SIZE
    alignas(64) float g_arr[CHUNK_SIZE];
    if constexpr (has_g) {
      Unroll<CHUNK_SIZE / 16>{}([&](auto col) {
        __m512 vg = _mm512_loadu_ps(g + col * 16);
        __m512 vg_exp = _mm512_fexp_u20_ps(vg);
        _mm512_storeu_ps(g_arr + col * 16, vg_exp);
      });
    }

    for (int i = 0; i < size; ++i) {
      __m512 vbeta;
      if constexpr (has_beta) {
        vbeta = _mm512_set1_ps(static_cast<float>(beta[i * b_stride]));
      }
      __m512 vg;
      if constexpr (has_g) {
        vg = _mm512_set1_ps(g_arr[i]);
      }

      Unroll<COLS>{}([&](auto col) {
        // load for 0, 2, 4, 6
        if constexpr (col % 2 == 0) {
          __m512i a16 = _mm512_loadu_si512(input + i * ld_src + col * 16);
          __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0));
          __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1));
          if constexpr (has_beta) {
            va0 = _mm512_mul_ps(va0, vbeta);
            va1 = _mm512_mul_ps(va1, vbeta);
          }
          if constexpr (has_g) {
            va0 = _mm512_mul_ps(va0, vg);
            va1 = _mm512_mul_ps(va1, vg);
          }
          _mm512_storeu_si512(out + i * ld_dst + col * 16, (__m512i)(_mm512_cvtne2ps_pbh(va1, va0)));
        }
      });
    }
  }
};
#endif


#if defined(__riscv_v)
template <int CHUNK_SIZE, int D, bool has_beta, bool has_g>
struct apply_beta_kernel<at::BFloat16, CHUNK_SIZE, D, has_beta, has_g> {
  static inline void apply(
      at::BFloat16* __restrict__ out,
      const at::BFloat16* __restrict__ input,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ g,
      int size,
      int ld_src,
      int ld_dst,
      int b_stride) {
    auto* dst_base = reinterpret_cast<uint16_t*>(out);
    const auto* src_base = reinterpret_cast<const uint16_t*>(input);
    const auto* beta_bits = reinterpret_cast<const uint16_t*>(beta);
    for (int i = 0; i < size; ++i) {
      float scale = 1.f;
      if constexpr (has_beta) {
        scale *= gdn_rvv::bf16_to_f32_scalar(beta_bits[static_cast<size_t>(i) * b_stride]);
      }
      if constexpr (has_g) {
        scale *= std::exp(g[i]);
      }
      const uint16_t* src = src_base + static_cast<size_t>(i) * ld_src;
      uint16_t* dst = dst_base + static_cast<size_t>(i) * ld_dst;
      for (int d = 0; d < D; d += 32) {
        const size_t vl = __riscv_vsetvl_e32m8(
            static_cast<size_t>(std::min(32, D - d)));
        auto x = vllm::riscv::gdn::load_bf16(src + d, vl);
        x = __riscv_vfmul_vf_f32m8(x, scale, vl);
        vllm::riscv::gdn::store_bf16(dst + d, x, vl);
      }
    }
  }
};
#endif

template <typename scalar_t, int D>
struct update_kernel {
  static inline void
  apply(scalar_t* __restrict__ out, const float* __restrict__ input, int size, int ld_src, int ld_dst) {
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int fVecSize = fVec::size();
    constexpr int bVecSize = bVec::size();

    for (int i = 0; i < size; ++i) {
      int d = 0;
      for (; d <= D - bVecSize; d += bVecSize) {
        fVec f0 = fVec::loadu(input + i * ld_src + d);
        fVec f1 = fVec::loadu(input + i * ld_src + d + fVecSize);
        bVec out_bvec = at::vec::convert_from_float<scalar_t>(f0, f1);
        out_bvec.store(out + i * ld_dst + d);
      }
      for (; d < D; ++d) {
        out[i * ld_dst + d] = static_cast<scalar_t>(input[i * ld_src + d]);
      }
    }
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int D>
struct update_kernel<at::BFloat16, D> {
  static inline void
  apply(at::BFloat16* __restrict__ out, const float* __restrict__ input, int size, int ld_src, int ld_dst) {
    static_assert(D % 32 == 0);
    constexpr int COLS = D / 16;

    for (int i = 0; i < size; ++i) {
      Unroll<COLS>{}([&](auto col) {
        if constexpr (col % 2 == 0) {
          __m512 va0 = _mm512_loadu_ps(input + i * ld_src + (col + 0) * 16);
          __m512 va1 = _mm512_loadu_ps(input + i * ld_src + (col + 1) * 16);
          __m512i a16 = (__m512i)(_mm512_cvtne2ps_pbh(va1, va0));
          _mm512_storeu_si512(out + i * ld_dst + col * 16, a16);
        }
      });
    }
  }
};
#endif


#if defined(__riscv_v)
template <int D>
struct update_kernel<at::BFloat16, D> {
  static inline void apply(
      at::BFloat16* __restrict__ out,
      const float* __restrict__ input,
      int size,
      int ld_src,
      int ld_dst) {
    auto* dst_base = reinterpret_cast<uint16_t*>(out);
    for (int i = 0; i < size; ++i) {
      const float* src = input + static_cast<size_t>(i) * ld_src;
      uint16_t* dst = dst_base + static_cast<size_t>(i) * ld_dst;
      for (int d = 0; d < D; d += 32) {
        const size_t vl = __riscv_vsetvl_e32m8(
            static_cast<size_t>(std::min(32, D - d)));
        auto x = __riscv_vle32_v_f32m8(src + d, vl);
        vllm::riscv::gdn::store_bf16(dst + d, x, vl);
      }
    }
  }
};
#endif

template <typename scalar_t, int D>
struct update_value_kernel {
  static inline void apply(
      scalar_t* __restrict__ v_prime2,
      const scalar_t* __restrict__ v,
      const float* __restrict__ v_prime,
      int size,
      int padded_size,
      int v_strideT) {
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int fVecSize = fVec::size();
    constexpr int bVecSize = bVec::size();

    // v2' = v - v'
    for (int i = 0; i < size; ++i) {
      int d = 0;
      for (; d <= D - bVecSize; d += bVecSize) {
        bVec v_bvec = bVec::loadu(v + i * v_strideT + d);
        fVec v0, v1;
        std::tie(v0, v1) = at::vec::convert_to_float(v_bvec);
        fVec vp0 = fVec::loadu(v_prime + i * D + d);
        fVec vp1 = fVec::loadu(v_prime + i * D + d + fVecSize);
        v0 = v0 - vp0;
        v1 = v1 - vp1;
        bVec out_bvec = at::vec::convert_from_float<scalar_t>(v0, v1);
        out_bvec.store(v_prime2 + i * D + d);
      }
      for (; d < D; ++d) {
        float val = static_cast<float>(v[i * v_strideT + d]) - v_prime[i * D + d];
        v_prime2[i * D + d] = static_cast<scalar_t>(val);
      }
    }
    // pad the last chunk
    const bVec zero_bvec(static_cast<scalar_t>(0));
    for (int i = size; i < padded_size; ++i) {
      int d = 0;
      for (; d <= D - bVecSize; d += bVecSize) {
        zero_bvec.store(v_prime2 + i * D + d);
      }
      for (; d < D; ++d) {
        v_prime2[i * D + d] = static_cast<scalar_t>(0);
      }
    }
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int D>
struct update_value_kernel<at::BFloat16, D> {
  static inline void apply(
      at::BFloat16* __restrict__ v_prime2,
      const at::BFloat16* __restrict__ v,
      const float* __restrict__ v_prime,
      int size,
      int padded_size,
      int v_strideT) {
    static_assert(D % 32 == 0);
    constexpr int COLS = D / 16;

    // v2' = v - v'
    for (int i = 0; i < size; ++i) {
      Unroll<COLS>{}([&](auto col) {
        // load for 0, 2, 4, 6
        if constexpr (col % 2 == 0) {
          __m512i v16 = _mm512_loadu_si512(v + i * v_strideT + col * 16);
          __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(v16, 0));
          __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(v16, 1));

          __m512 v_prime0 = _mm512_loadu_ps(v_prime + i * D + col * 16);
          __m512 v_prime1 = _mm512_loadu_ps(v_prime + i * D + col * 16 + 16);
          va0 = _mm512_sub_ps(va0, v_prime0);
          va1 = _mm512_sub_ps(va1, v_prime1);
          __m512i o16 = (__m512i)(_mm512_cvtne2ps_pbh(va1, va0));
          _mm512_storeu_si512(v_prime2 + i * D + col * 16, o16);
        }
      });
    }

    // pad the last chunk
    for (int i = size; i < padded_size; ++i) {
      Unroll<COLS>{}([&](auto col) {
        if constexpr (col % 2 == 0) {
          __m512i v16 = _mm512_setzero_si512();
          _mm512_storeu_si512(v_prime2 + i * D + col * 16, v16);
        }
      });
    }
  }
};
#endif


#if defined(__riscv_v)
template <int D>
struct update_value_kernel<at::BFloat16, D> {
  static inline void apply(
      at::BFloat16* __restrict__ v_prime2,
      const at::BFloat16* __restrict__ v,
      const float* __restrict__ v_prime,
      int size,
      int padded_size,
      int v_strideT) {
    auto* dst_base = reinterpret_cast<uint16_t*>(v_prime2);
    const auto* src_base = reinterpret_cast<const uint16_t*>(v);
    for (int i = 0; i < size; ++i) {
      const uint16_t* src = src_base + static_cast<size_t>(i) * v_strideT;
      const float* vp = v_prime + static_cast<size_t>(i) * D;
      uint16_t* dst = dst_base + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; d += 32) {
        const size_t vl = __riscv_vsetvl_e32m8(
            static_cast<size_t>(std::min(32, D - d)));
        auto vv = vllm::riscv::gdn::load_bf16(src + d, vl);
        auto pv = __riscv_vle32_v_f32m8(vp + d, vl);
        auto value = __riscv_vfsub_vv_f32m8(vv, pv, vl);
        vllm::riscv::gdn::store_bf16(dst + d, value, vl);
      }
    }
    for (int i = size; i < padded_size; ++i) {
      uint16_t* dst = dst_base + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; d += 32) {
        const size_t vl = __riscv_vsetvl_e32m8(
            static_cast<size_t>(std::min(32, D - d)));
        gdn_rvv::store_bf16_zero(dst + d, vl);
      }
    }
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE, int D>
struct update_key_kernel {
  static inline void apply(
      scalar_t* __restrict__ k_updated,
      const scalar_t* __restrict__ k,
      const float* __restrict__ g,
      int size,
      int k_strideT,
      scalar_t* /*scratch*/) {
    // k_updated is transposed: [D, CHUNK_SIZE], k_updated[d, t] = k[t, d] * exp(g_last - g[t]).
    // k's D dim is contiguous (vectorize load/compute); k_updated's D dim is
    // strided (CHUNK_SIZE apart), so the store is unpacked per lane.
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int fVecSize = fVec::size();
    constexpr int bVecSize = bVec::size();
    alignas(64) scalar_t lane_buf[bVecSize];

    const float g_last = g[size - 1];
    for (int t = 0; t < size; ++t) {
      float scale = std::exp(g_last - g[t]);
      fVec scale_fvec(scale);
      int d = 0;
      for (; d <= D - bVecSize; d += bVecSize) {
        bVec k_bvec = bVec::loadu(k + t * k_strideT + d);
        fVec k0, k1;
        std::tie(k0, k1) = at::vec::convert_to_float(k_bvec);
        k0 = k0 * scale_fvec;
        k1 = k1 * scale_fvec;
        bVec out_bvec = at::vec::convert_from_float<scalar_t>(k0, k1);
        out_bvec.store(lane_buf);
        for (int lane = 0; lane < bVecSize; ++lane) {
          k_updated[(d + lane) * CHUNK_SIZE + t] = lane_buf[lane];
        }
      }
      for (; d < D; ++d) {
        k_updated[d * CHUNK_SIZE + t] = static_cast<scalar_t>(static_cast<float>(k[t * k_strideT + d]) * scale);
      }
    }
    const bVec zero_bvec(static_cast<scalar_t>(0));
    for (int t = size; t < CHUNK_SIZE; ++t) {
      int d = 0;
      for (; d <= D - bVecSize; d += bVecSize) {
        zero_bvec.store(lane_buf);
        for (int lane = 0; lane < bVecSize; ++lane) {
          k_updated[(d + lane) * CHUNK_SIZE + t] = lane_buf[lane];
        }
      }
      for (; d < D; ++d) {
        k_updated[d * CHUNK_SIZE + t] = static_cast<scalar_t>(0);
      }
    }
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, int D>
struct update_key_kernel<at::BFloat16, CHUNK_SIZE, D> {
  static inline void apply(
      at::BFloat16* __restrict__ k_updated,
      const at::BFloat16* __restrict__ k,
      const float* __restrict__ g,
      int size,
      int k_strideT,
      at::BFloat16* /*scratch*/) {
    static_assert(D % 32 == 0);
    const int MB = div_up(size, 16);
    const int KB = D / 16;

    const float g_last = g[size - 1];
    const __m512 vg_last = _mm512_set1_ps(g_last);

    float scale_arr[16];
    __m256i va[16];

    // from [C, D](MB, KB) to [D, C](KB, MB)
    // pad size to 16 in this kernel so that transpose can be done in one loop
    for (int mb = 0; mb < MB; ++mb) {
      const int mb_size = std::min(size - mb * 16, 16);
      // prepare exp(g_last - g)
      __m512 vg = _mm512_loadu_ps(g + mb * 16);
      _mm512_storeu_ps(scale_arr, _mm512_fexp_u20_ps(_mm512_sub_ps(vg_last, vg)));
      for (int kb = 0; kb < KB; ++kb) {
        const at::BFloat16* __restrict__ k_ptr = k + mb * 16 * k_strideT + kb * 16;
        at::BFloat16* __restrict__ k_updated_ptr = k_updated + kb * 16 * CHUNK_SIZE + mb * 16;
        // load 16 regs
        Unroll<16>{}([&](auto m) {
          if (m < mb_size) {
            __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_ptr + m * k_strideT));
            __m512 v32 = _mm512_mul_ps(CVT_BF16_TO_FP32(v16), _mm512_set1_ps(scale_arr[m]));
            va[m] = (__m256i)_mm512_cvtneps_pbh(v32);
          } else {
            va[m] = _mm256_setzero_si256();
          }
        });
        // transpose 16x16
        transpose_16x16_16bit(va);
        // store 16 regs
        Unroll<16>{}(
            [&](auto k) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(k_updated_ptr + k * CHUNK_SIZE), va[k]); });
      }
    }
  }
};
#endif



#if defined(__riscv_v)
template <int CHUNK_SIZE, int D>
struct update_key_kernel<at::BFloat16, CHUNK_SIZE, D> {
  static inline void apply(
      at::BFloat16* __restrict__ k_updated,
      const at::BFloat16* __restrict__ k,
      const float* __restrict__ g,
      int size,
      int k_strideT,
      at::BFloat16* scratch) {
    static_assert(D % 32 == 0);
    auto* dst = reinterpret_cast<uint16_t*>(k_updated);
    auto* tmp = reinterpret_cast<uint16_t*>(scratch);
    const auto* src_base = reinterpret_cast<const uint16_t*>(k);
    const float g_last = g[size - 1];
    for (int t = 0; t < size; ++t) {
      const float scale = std::exp(g_last - g[t]);
      const uint16_t* src = src_base + static_cast<size_t>(t) * k_strideT;
      uint16_t* row = tmp + static_cast<size_t>(t) * D;
      for (int d = 0; d < D; d += 32) {
        const size_t vl = __riscv_vsetvl_e32m8(
            static_cast<size_t>(std::min(32, D - d)));
        auto x = vllm::riscv::gdn::load_bf16(src + d, vl);
        x = __riscv_vfmul_vf_f32m8(x, scale, vl);
        vllm::riscv::gdn::store_bf16(row + d, x, vl);
      }
    }
    if (size < CHUNK_SIZE) {
      std::memset(tmp + static_cast<size_t>(size) * D, 0,
                  static_cast<size_t>(CHUNK_SIZE - size) * D *
                      sizeof(uint16_t));
    }
    pacc_transpose_e16_zve32x(static_cast<size_t>(CHUNK_SIZE),
                              static_cast<size_t>(D), tmp,
                              static_cast<size_t>(D), dst,
                              static_cast<size_t>(CHUNK_SIZE));
  }
};
#endif

// template head_dim here to reduce extra read
//   * normal approach: read inputs 2 times:
//     - reduce: 1R
//     - scale: 1R + 1W
//   * keep input data in register:
//     - reduce: 1R
//     - scale: 1W
template <typename scalar_t, int D>
void l2norm_fwd_kernel_impl(
    scalar_t* __restrict__ query_norm,
    scalar_t* __restrict__ key_norm,
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ key,
    float eps,
    int64_t T,
    int64_t H,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH) {
  // expected to be contuguous
  int64_t qn_strideH = D;
  int64_t kn_strideH = D;

  // parallel on [B, T, H]
  at::parallel_for(0, T * H, 0, [&](int64_t begin, int64_t end) {
    int64_t t{0}, h{0};
    data_index_init(begin, t, T, h, H);

    for (int64_t i = begin; i < end; ++i) {
      const scalar_t* __restrict__ q_ptr = query + t * q_strideT + h * q_strideH;
      const scalar_t* __restrict__ k_ptr = key + t * k_strideT + h * k_strideH;
      scalar_t* __restrict__ qn_ptr = query_norm + i * qn_strideH;
      scalar_t* __restrict__ kn_ptr = key_norm + i * kn_strideH;

      l2norm_kernel<scalar_t, D, true>::apply(qn_ptr, q_ptr, eps);
      l2norm_kernel<scalar_t, D, false>::apply(kn_ptr, k_ptr, eps);

      // move to the next index
      data_index_step(t, T, h, H);
    }
  });
}

// g  : [B, T, Hv]
// g_ : [B, Hv, NT, C] -> [B, NT, HB, BLOCK_H, C]
// cu_seqlens : [num_seqs + 1]
// chunk_indices : [NT * 2]
template <typename scalar_t, int CHUNK_SIZE>
void chunk_local_cumsum_kernel_impl(
    scalar_t* __restrict__ g_,
    const scalar_t* __restrict__ g,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    int64_t Hv,
    int64_t NT) {
  constexpr int BLOCK_H = 16;
  int64_t HB = div_up(Hv, int64_t(BLOCK_H));

  // parallel on [NT * HB] to increase parallelism
  at::parallel_for(0, NT * HB, 0, [&](int64_t begin, int64_t end) {
    int64_t nt{0}, hb{0};
    data_index_init(begin, nt, NT, hb, HB);

    for (int64_t i = begin; i < end; ++i) {
      int32_t bs = chunk_indices[nt * 2 + 0];
      int32_t batch_offset = cu_seqlens[bs];
      int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      int64_t mb_start = chunk_indices[nt * 2 + 1] * CHUNK_SIZE;
      int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
      int64_t hb_size = std::min(Hv - hb * BLOCK_H, int64_t(BLOCK_H));

      const scalar_t* __restrict__ g_ptr = g + (batch_offset + mb_start) * Hv + hb * BLOCK_H;
      scalar_t* __restrict__ gsum_ptr = g_ + nt * (Hv * CHUNK_SIZE) + hb * (BLOCK_H * CHUNK_SIZE);
      cumsum_kernel<scalar_t, CHUNK_SIZE, BLOCK_H>::apply(gsum_ptr, g_ptr, mb_size, hb_size, Hv, CHUNK_SIZE);

      // move to the next index
      data_index_step(nt, NT, hb, HB);
    }
  });
}

#define DECL_BUF(type, name, size_expr) alignas(64) type name[(size_expr)]
#define DECL_ZERO_BUF(type, name, size_expr) \
  DECL_BUF(type, name, size_expr);           \
  fill_stub<type, (size_expr)>(name, 0.f)

inline void prefault_gdn_buffer(at::Tensor& buffer, int64_t tokens) {
#if defined(__linux__) && defined(__riscv_v)
  if (tokens < 256 || buffer.nbytes() < 1024 * 1024) {
    return;
  }
  // Head-parallel kernels write different parts of the same output page.
  // Give each page a single first writer before those kernels run.
  static const size_t page_size = getpagesize();
  auto* data = static_cast<volatile unsigned char*>(buffer.mutable_data_ptr());
  const size_t offset = reinterpret_cast<uintptr_t>(data) % page_size;
  const int64_t pages = (buffer.nbytes() + offset + page_size - 1) / page_size;
  at::parallel_for(0, pages, 8, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      data[i == 0 ? 0 : i * page_size - offset] = 0;
    }
  });
#else
  (void)buffer;
  (void)tokens;
#endif
}

// w : [B, T, Hv, D]
// u : [B, T, Hv, Dv]
// d : [B, NT, Hv, C, C]
// k : [B, T, H, D]
// v : [B, T, Hv, Dv]
// g : [B, NT, Hv, C]
// beta : [B, T, Hv]
// cu_seqlens : [num_seqs + 1]
// chunk_indices : [NT * 2]
template <typename scalar_t, int D, int CHUNK_SIZE>
void chunk_gated_delta_rule_fwd_intra_kernel_impl(
    scalar_t* __restrict__ w,
    scalar_t* __restrict__ u,
    float* __restrict__ d,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const float* __restrict__ g,
    const scalar_t* __restrict__ beta,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    int64_t H,
    int64_t Hv,
    int64_t NT,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t v_strideT,
    int64_t v_strideH) {
  // head group, expect to be 1，2，4 for qwen3.5
  const int64_t HG = Hv / H;

  // strides
  const int64_t w_strideT = Hv * D;
  const int64_t w_strideH = D;
  const int64_t u_strideT = Hv * D;
  const int64_t u_strideH = D;

  // [NB]: parallel on [NT, H]
  //   * parallel on num_heads and go sequential on num_heads_v,
  //   * avoid instantialize k_beta (beta * k)
  //   * compute key @ key^T * beta instead of k_beta @ key^T, same as triton impl
  //   * compute key @ key^T once for each k head index and reuse for v head index
  at::parallel_for(0, NT * H, 0, [&](int64_t begin, int64_t end) {
    int64_t nt{0}, h{0};
    data_index_init(begin, nt, NT, h, H);

    // thread local temp buffer
    DECL_ZERO_BUF(scalar_t, tmp, CHUNK_SIZE * D);
    DECL_ZERO_BUF(scalar_t, tmp2, CHUNK_SIZE * D);
    DECL_ZERO_BUF(float, attn, CHUNK_SIZE* CHUNK_SIZE);
    DECL_ZERO_BUF(scalar_t, attn2, CHUNK_SIZE * CHUNK_SIZE);
    DECL_ZERO_BUF(float, tmp3, CHUNK_SIZE* D);

    // alias
    scalar_t* __restrict__ k_packed = tmp;
    scalar_t* __restrict__ k_beta = tmp;
    scalar_t* __restrict__ v_beta = tmp;
    scalar_t* __restrict__ k_beta_packed = tmp2;
    scalar_t* __restrict__ v_beta_packed = tmp2;
    float* __restrict__ k_updated = tmp3;
    float* __restrict__ v_updated = tmp3;

    for (int64_t i = begin; i < end; ++i) {
      int32_t bs = chunk_indices[nt * 2 + 0];
      int32_t batch_offset = cu_seqlens[bs];
      int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      int64_t mb_start = chunk_indices[nt * 2 + 1] * CHUNK_SIZE;
      int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));

      // mb_size` is K in 5.c, 5.g, pad to TILE_K;
      const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;

      // step 1: decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
      for (int64_t hv = h * HG; hv < h * HG + HG; ++hv) {
        const float* __restrict__ g_ptr = g + nt * (Hv * CHUNK_SIZE) + hv * CHUNK_SIZE;
        float* __restrict__ d_ptr = d + nt * (Hv * CHUNK_SIZE * CHUNK_SIZE) + hv * (CHUNK_SIZE * CHUNK_SIZE);
        decay_mask_kernel<float, CHUNK_SIZE>::apply(d_ptr, g_ptr, mb_size);
      }

      // step 2: attn = key @ key^T
      const scalar_t* __restrict__ k_ptr = k + (batch_offset + mb_start) * k_strideT + h * k_strideH;
      if constexpr (brgemm_supported()) {
        pack_vnni<scalar_t>(
            /*    dst */ k_packed,
            /*    src */ k_ptr,
            /*     N  */ mb_size,
            /*     K  */ D,
            /* ld_src */ k_strideT,
            /* ld_dst */ CHUNK_SIZE);

        at::native::cpublas::brgemm(
            /*     M */ mb_size,
            /*     N */ mb_size,
            /*     K */ D,
            /*   lda */ k_strideT,
            /*   ldb */ CHUNK_SIZE,
            /*   ldc */ CHUNK_SIZE,
            /* add_C */ false,
            /*     A */ k_ptr,
            /*     B */ k_packed,
            /*     C */ attn);
      } else {
#if defined(VLLM_RISCV_SBGEMM)
        if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
          vllm_riscv_gemm::riscv_sbgemm_tn_causal_lower(
              static_cast<int>(mb_size), static_cast<int>(mb_size),
              static_cast<int>(D), reinterpret_cast<const uint16_t*>(k_ptr),
              static_cast<int>(k_strideT),
              reinterpret_cast<const uint16_t*>(k_ptr),
              static_cast<int>(k_strideT), attn, static_cast<int>(CHUNK_SIZE));
        } else
#endif
        {
          blas_gemm(
              at::native::TransposeType::Transpose,
              at::native::TransposeType::NoTranspose,
              mb_size,
              mb_size,
              D,
              1.0f,
              k_ptr,
              k_strideT,
              k_ptr,
              k_strideT,
              0.0f,
              attn,
              CHUNK_SIZE);
        }
      }

      for (int64_t hv = h * HG; hv < h * HG + HG; ++hv) {
        // step 3: attn2 = -attn * beta * d
        const scalar_t* __restrict__ beta_ptr = beta + (batch_offset + mb_start) * Hv + hv;
        const float* __restrict__ d_ptr = d + nt * (Hv * CHUNK_SIZE * CHUNK_SIZE) + hv * (CHUNK_SIZE * CHUNK_SIZE);
        apply_mask_kernel<scalar_t, CHUNK_SIZE, true>::apply(attn2, attn, beta_ptr, d_ptr, mb_size, Hv);

        // step 4: solve_tril(attn2) -> (I + L)^{-1}, L = strict-lower from step 3
        //   for i in 1..C-1: attn2[i, :i] += (attn2[i, :i] * attn2[:i, :i]).sum(-1)
        //   attn2 += eye(C)
        solve_tril_kernel<scalar_t, CHUNK_SIZE>::apply(attn2, mb_size);

        // step 5: recompute_w_u
        //   w = attn2 @ (k_beta * g.exp().unsqueeze(-1))
        //   u = attn2 @ value * beta.unsqueeze(-1)
        const float* __restrict__ g_ptr = g + nt * (Hv * CHUNK_SIZE) + hv * CHUNK_SIZE;
        const scalar_t* __restrict__ v_ptr = v + (batch_offset + mb_start) * v_strideT + hv * v_strideH;

        //  5.a key = key * beta * g.exp
        apply_beta_kernel<scalar_t, CHUNK_SIZE, D, true, true>::apply(
            k_beta, k_ptr, beta_ptr, g_ptr, mb_size, k_strideT, D, Hv);

        //  5.b pack key
        if constexpr (brgemm_supported()) {
          pack_vnni2<scalar_t>(
              /*    dst */ k_beta_packed,
              /*    src */ k_beta,
              /*     K  */ mb_size,
              /*     N  */ D,
              /* ld_src */ D,
              /* ld_dst */ D);

          // 5.c w = attn2 @ k_beta
          at::native::cpublas::brgemm(
              /*     M */ mb_size,
              /*     N */ D,
              /*     K */ padded_mb_size,  // mb_size
              /*   lda */ CHUNK_SIZE,
              /*   ldb */ D,
              /*   ldc */ D,
              /* add_C */ false,
              /*     A */ attn2,
              /*     B */ k_beta_packed,
              /*     C */ k_updated);
        } else {
#if defined(VLLM_RISCV_SBGEMM)
          if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
            vllm_riscv_gemm::riscv_sbgemm_nn_tri_b_lower(
                static_cast<int>(mb_size), static_cast<int>(padded_mb_size),
                reinterpret_cast<const uint16_t*>(k_beta),
                static_cast<int>(D),
                reinterpret_cast<const uint16_t*>(attn2),
                static_cast<int>(CHUNK_SIZE), 0.0f, k_updated,
                static_cast<int>(D));
          } else
#endif
          {
            blas_gemm(
                at::native::TransposeType::NoTranspose,
                at::native::TransposeType::NoTranspose,
                D,
                mb_size,
                padded_mb_size,
                1.0f,
                k_beta,
                D,
                attn2,
                CHUNK_SIZE,
                0.0f,
                k_updated,
                D);
          }
        }

        // 5.d k_updated -> w
        scalar_t* __restrict__ w_ptr = w + (batch_offset + mb_start) * w_strideT + hv * w_strideH;
        update_kernel<scalar_t, D>::apply(w_ptr, k_updated, mb_size, D, w_strideT);

        // 5.e value = value * beta
        apply_beta_kernel<scalar_t, CHUNK_SIZE, D, true, false>::apply(
            v_beta, v_ptr, beta_ptr, nullptr, mb_size, v_strideT, D, Hv);

        // 5.f pack value
        if constexpr (brgemm_supported()) {
          pack_vnni2<scalar_t>(
              /*    dst */ v_beta_packed,
              /*    src */ v_beta,
              /*     K  */ mb_size,
              /*     N  */ D,
              /* ld_src */ D,
              /* ld_dst */ D);

          // 5.g u = attn2 @ v_beta
          at::native::cpublas::brgemm(
              /*     M */ mb_size,
              /*     N */ D,
              /*     K */ padded_mb_size,  // mb_size
              /*   lda */ CHUNK_SIZE,
              /*   ldb */ D,
              /*   ldc */ D,
              /* add_C */ false,
              /*     A */ attn2,
              /*     B */ v_beta_packed,
              /*     C */ v_updated);
        } else {
#if defined(VLLM_RISCV_SBGEMM)
          if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
            vllm_riscv_gemm::riscv_sbgemm_nn_tri_b_lower(
                static_cast<int>(mb_size), static_cast<int>(padded_mb_size),
                reinterpret_cast<const uint16_t*>(v_beta),
                static_cast<int>(D),
                reinterpret_cast<const uint16_t*>(attn2),
                static_cast<int>(CHUNK_SIZE), 0.0f, v_updated,
                static_cast<int>(D));
          } else
#endif
          {
            blas_gemm(
                at::native::TransposeType::NoTranspose,
                at::native::TransposeType::NoTranspose,
                D,
                mb_size,
                padded_mb_size,
                1.0f,
                v_beta,
                D,
                attn2,
                CHUNK_SIZE,
                0.0f,
                v_updated,
                D);
          }
        }

        // 5.h v_updated -> u
        scalar_t* __restrict__ u_ptr = u + (batch_offset + mb_start) * u_strideT + hv * u_strideH;
        update_kernel<scalar_t, D>::apply(u_ptr, v_updated, mb_size, D, u_strideT);
      }

      // move to the next index
      data_index_step(nt, NT, h, H);
    }
    at::native::cpublas::brgemm_release();
  });
}

//
// out           : [B, T, Hv, Dv]
// state         : [num_seqs, Hv, Dv, D]
// q             : [B, T, H, D]
// k             : [B, T, H, D]
// w             : [B, T, Hv, D]
// u             : [B, T, Hv, Dv]
// g             : [B, NT, Hv, C]
// d             : [B, NT, Hv, C, C]
// cu_seqlens    : [num_seqs + 1]
// chunk_offsets : [num_seqs + 1]
template <typename scalar_t, typename state_t, int D, int CHUNK_SIZE>
void chunk_gated_delta_rule_fwd_inter_kernel_impl(
    scalar_t* __restrict__ out,
    state_t* __restrict__ state,
    const int32_t* __restrict__ indices,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ w,
    const scalar_t* __restrict__ u,
    const float* __restrict__ g,
    const float* __restrict__ d,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    int64_t H,
    int64_t Hv,
    int64_t num_seqs,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t state_strideS) {
  // head group, expect to be 1，2，4 for qwen3.5
  const int64_t HG = Hv / H;

  // strides
  const int64_t w_strideT = Hv * D;
  const int64_t w_strideH = D;
  const int64_t u_strideT = Hv * D;
  const int64_t u_strideH = D;
  const int64_t o_strideT = Hv * D;
  const int64_t o_strideH = D;

  // [NB]: parallel on [num_seqs, Hv]
  //  * choose to parallel on Hv instead of H, though this means q @ kT has duplicated compute
  //  * H might be 16 which is not enough to use 32C when num_seqs is small
  at::parallel_for(0, num_seqs * Hv, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, hv{0};
    data_index_init(begin, bs, num_seqs, hv, Hv);

    // thread local temp buffer
    DECL_ZERO_BUF(scalar_t, tmp, CHUNK_SIZE * D);
    DECL_ZERO_BUF(scalar_t, tmp2, D * D);
    DECL_ZERO_BUF(float, state_tmp, D * D);
    DECL_ZERO_BUF(float, tmp3, CHUNK_SIZE* D);
    DECL_ZERO_BUF(scalar_t, tmp4, CHUNK_SIZE * D);
    DECL_ZERO_BUF(float, attn, CHUNK_SIZE* CHUNK_SIZE);
    DECL_ZERO_BUF(scalar_t, attn2, CHUNK_SIZE * CHUNK_SIZE);

    // alias
    scalar_t* __restrict__ k_packed = tmp;
    scalar_t* __restrict__ s_packed = tmp2;
    float* __restrict__ v_prime = tmp3;
    scalar_t* __restrict__ v_prime2 = tmp;
    float* __restrict__ attn_inter = tmp3;
    scalar_t* __restrict__ qg_exp = tmp4;
    scalar_t* __restrict__ v_packed = tmp4;
    scalar_t* __restrict__ k_updated = tmp;

    for (int64_t i = begin; i < end; ++i) {
      int64_t h = hv / HG;
      int32_t batch_offset = cu_seqlens[bs];
      int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      int64_t nt = chunk_offsets[bs];

      for (int64_t mb_start = 0; mb_start < seqlen; mb_start += CHUNK_SIZE, ++nt) {
        int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));

        // mb_size` is K in 4.a, pad to TILE_K;
        const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;

        // step 1.a: attn = query @ key^T
        // attn_i = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        const scalar_t* __restrict__ q_ptr = q + (batch_offset + mb_start) * q_strideT + h * q_strideH;
        const scalar_t* __restrict__ k_ptr = k + (batch_offset + mb_start) * k_strideT + h * k_strideH;
        if constexpr (brgemm_supported()) {
          pack_vnni<scalar_t>(
              /*    dst */ k_packed,
              /*    src */ k_ptr,
              /*     N  */ mb_size,
              /*     K  */ D,
              /* ld_src */ k_strideT,
              /* ld_dst */ CHUNK_SIZE);

          at::native::cpublas::brgemm(
              /*     M */ mb_size,
              /*     N */ mb_size,
              /*     K */ D,
              /*   lda */ q_strideT,
              /*   ldb */ CHUNK_SIZE,
              /*   ldc */ CHUNK_SIZE,
              /* add_C */ false,
              /*     A */ q_ptr,
              /*     B */ k_packed,
              /*     C */ attn);
        } else {
#if defined(VLLM_RISCV_SBGEMM)
          if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
            vllm_riscv_gemm::riscv_sbgemm_tn_causal_lower(
                static_cast<int>(mb_size), static_cast<int>(mb_size),
                static_cast<int>(D), reinterpret_cast<const uint16_t*>(k_ptr),
                static_cast<int>(k_strideT),
                reinterpret_cast<const uint16_t*>(q_ptr),
                static_cast<int>(q_strideT), attn, static_cast<int>(CHUNK_SIZE));
          } else
#endif
          {
            blas_gemm(
                at::native::TransposeType::Transpose,
                at::native::TransposeType::NoTranspose,
                mb_size,
                mb_size,
                D,
                1.0f,
                k_ptr,
                k_strideT,
                q_ptr,
                q_strideT,
                0.0f,
                attn,
                CHUNK_SIZE);
          }
        }

        // step 1.b: attn = attn * decay_mask.masked_fill_(mask, 0)
        const float* __restrict__ d_ptr = d + nt * (Hv * CHUNK_SIZE * CHUNK_SIZE) + hv * (CHUNK_SIZE * CHUNK_SIZE);
        apply_mask_kernel<scalar_t, CHUNK_SIZE, false>::apply(attn2, attn, nullptr, d_ptr, mb_size);

        // step 2.a: v' = w @ state (fuse state *= exp(g_last) with packing)
        state_t* __restrict__ state_slot =
            state + indices[bs] * state_strideS + hv * (D * D);
        float* s_ptr;
        if constexpr (std::is_same_v<state_t, float>) {
          s_ptr = state_slot;
        } else {
          using bVec = at::vec::Vectorized<state_t>;
          using fVec = at::vec::Vectorized<float>;
          constexpr int kVecSize = bVec::size();
          constexpr int fVecSize = fVec::size();
          int64_t d0 = 0;
          for (; d0 + kVecSize <= D * D; d0 += kVecSize) {
            auto [state_vec0, state_vec1] = load_float_vec2(state_slot + d0);
            state_vec0.store(state_tmp + d0);
            state_vec1.store(state_tmp + d0 + fVecSize);
          }
          for (; d0 < D * D; ++d0) {
            state_tmp[d0] = static_cast<float>(state_slot[d0]);
          }
          s_ptr = state_tmp;
        }
        const float* __restrict__ g_ptr = g + nt * (Hv * CHUNK_SIZE) + hv * (CHUNK_SIZE);
        float g_last = g_ptr[mb_size - 1];
        const scalar_t* __restrict__ w_ptr = w + (batch_offset + mb_start) * w_strideT + hv * w_strideH;
        if constexpr (brgemm_supported()) {
          pack_vnni2<scalar_t, D, D>(
              /*    dst */ s_packed,
              /*    src */ s_ptr,
              /* g_last */ g_last,
              /* ld_src */ D,
              /* ld_dst */ D);

          at::native::cpublas::brgemm(
              /*     M */ mb_size,
              /*     N */ D,
              /*     K */ D,
              /*   lda */ w_strideT,
              /*   ldb */ D,
              /*   ldc */ D,
              /* add_C */ false,
              /*     A */ w_ptr,
              /*     B */ s_packed,
              /*     C */ v_prime);
        } else {
          // brgemm_supported()==false path: pack_vnni2 above packs the
          // *unscaled* state into its dst (for this GEMM's B operand) while
          // separately scaling src in place by exp(g_last) (consumed later,
          // at step 5.3's state accumulation). Replicate both halves in the
          // same order: snapshot s_ptr into s_packed BEFORE scaling s_ptr,
          // not after, since the GEMM below needs the pre-scale state.
          float g_last_scale = std::exp(g_last);
#if defined(__riscv_v)
          if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
            auto* dst = reinterpret_cast<uint16_t*>(s_packed);
            int64_t d0 = 0;
            while (d0 < D * D) {
              const size_t vl = __riscv_vsetvl_e32m8(D * D - d0);
              auto x = __riscv_vle32_v_f32m8(s_ptr + d0, vl);
              vllm::riscv::gdn::store_bf16(dst + d0, x, vl);
              x = __riscv_vfmul_vf_f32m8(x, g_last_scale, vl);
              __riscv_vse32_v_f32m8(s_ptr + d0, x, vl);
              d0 += static_cast<int64_t>(vl);
            }
          } else
#endif
          {
            for (int64_t d0 = 0; d0 < D * D; ++d0) {
              s_packed[d0] = static_cast<scalar_t>(s_ptr[d0]);
              s_ptr[d0] *= g_last_scale;
            }
          }
          blas_gemm(
              at::native::TransposeType::NoTranspose,
              at::native::TransposeType::NoTranspose,
              D,
              mb_size,
              D,
              1.0f,
              s_packed,
              D,
              w_ptr,
              w_strideT,
              0.0f,
              v_prime,
              D);
        }

        // step 2.b: v2' = u - v'
        const scalar_t* __restrict__ u_ptr = u + (batch_offset + mb_start) * u_strideT + hv * u_strideH;
        update_value_kernel<scalar_t, D>::apply(v_prime2, u_ptr, v_prime, mb_size, padded_mb_size, u_strideT);

        // step 3.a: qg_exp = q * exp(g)
        apply_beta_kernel<scalar_t, CHUNK_SIZE, D, false, true>::apply(
            qg_exp, q_ptr, nullptr, g_ptr, mb_size, q_strideT, D, /*b_stride*/ 0);

        // step 3.b: attn_inter = qg_exp @ state
        if constexpr (brgemm_supported()) {
          at::native::cpublas::brgemm(
              /*     M */ mb_size,
              /*     N */ D,
              /*     K */ D,
              /*   lda */ D,
              /*   ldb */ D,
              /*   ldc */ D,
              /* add_C */ false,
              /*     A */ qg_exp,
              /*     B */ s_packed,
              /*     C */ attn_inter);
        } else {
          blas_gemm(
              at::native::TransposeType::NoTranspose,
              at::native::TransposeType::NoTranspose,
              D,
              mb_size,
              D,
              1.0f,
              s_packed,
              D,
              qg_exp,
              D,
              0.0f,
              attn_inter,
              D);
        }

        // step 4.a: attn_inter += attn2 @ v2'
        if constexpr (brgemm_supported()) {
          pack_vnni2<scalar_t>(
              /*    dst */ v_packed,
              /*    src */ v_prime2,
              /*     K  */ padded_mb_size,
              /*     N  */ D,
              /* ld_src */ D,
              /* ld_dst */ D);

          at::native::cpublas::brgemm(
              /*     M */ mb_size,
              /*     N */ D,
              /*     K */ padded_mb_size,
              /*   lda */ CHUNK_SIZE,
              /*   ldb */ D,
              /*   ldc */ D,
              /* add_C */ true,
              /*     A */ attn2,
              /*     B */ v_packed,
              /*     C */ attn_inter);
        } else {
#if defined(VLLM_RISCV_SBGEMM)
          if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
            vllm_riscv_gemm::riscv_sbgemm_nn_tri_b_lower(
                static_cast<int>(mb_size), static_cast<int>(padded_mb_size),
                reinterpret_cast<const uint16_t*>(v_prime2),
                static_cast<int>(D),
                reinterpret_cast<const uint16_t*>(attn2),
                static_cast<int>(CHUNK_SIZE), 1.0f, attn_inter,
                static_cast<int>(D));
          } else
#endif
          {
            blas_gemm(
                at::native::TransposeType::NoTranspose,
                at::native::TransposeType::NoTranspose,
                D,
                mb_size,
                padded_mb_size,
                1.0f,
                v_prime2,
                D,
                attn2,
                CHUNK_SIZE,
                1.0f,
                attn_inter,
                D);
          }
        }

        // step 4.b: write attn_inter -> out
        scalar_t* __restrict__ o_ptr = out + (batch_offset + mb_start) * o_strideT + hv * o_strideH;
        update_kernel<scalar_t, D>::apply(o_ptr, attn_inter, mb_size, D, o_strideT);

        // brgemm_supported()==false path: step 5.2 below overwrites k_updated,
        // which aliases the same buffer as v_prime2 (both are `tmp`). Snapshot
        // v_prime2 into v_packed (otherwise brgemm-only, and free by now since
        // qg_exp was consumed at step 3.b) before that happens, so step 5.3
        // doesn't read k_updated's data under the v_prime2 name.
        if constexpr (!brgemm_supported()) {
          std::copy(v_prime2, v_prime2 + padded_mb_size * D, v_packed);
        }

        // step 5: update state
        //   state_new = state * exp(g_last) + (k * exp(g_last - g)).T @ v2'

        // step 5.1 state *= exp(g_last) fused with step 2.a

        // step 5.2 k' = k * exp(g_last - g).T; TODO: fuse this with 1.a
        update_key_kernel<scalar_t, CHUNK_SIZE, D>::apply(
            k_updated, k_ptr, g_ptr, mb_size, k_strideT,
            reinterpret_cast<scalar_t*>(tmp3));

        // step 5.3 state += k' @ v2'
        if constexpr (brgemm_supported()) {
          at::native::cpublas::brgemm(
              /*     M */ D,
              /*     N */ D,
              /*     K */ padded_mb_size,  // mb_size
              /*   lda */ CHUNK_SIZE,
              /*   ldb */ D,
              /*   ldc */ D,
              /* add_C */ true,
              /*     A */ k_updated,
              /*     B */ v_packed,
              /*     C */ s_ptr);
        } else {
          blas_gemm(
              at::native::TransposeType::NoTranspose,
              at::native::TransposeType::NoTranspose,
              D,
              D,
              padded_mb_size,
              1.0f,
              v_packed,
              D,
              k_updated,
              CHUNK_SIZE,
              1.0f,
              s_ptr,
              D);
        }

        if constexpr (!std::is_same_v<state_t, float>) {
          using bVec = at::vec::Vectorized<state_t>;
          using fVec = at::vec::Vectorized<float>;
          constexpr int kVecSize = bVec::size();
          constexpr int fVecSize = fVec::size();
          int64_t d0 = 0;
          for (; d0 + kVecSize <= D * D; d0 += kVecSize) {
            fVec state_vec0 = fVec::loadu(s_ptr + d0);
            fVec state_vec1 = fVec::loadu(s_ptr + d0 + fVecSize);
            store_state_vec2<state_t>(state_slot + d0, state_vec0, state_vec1);
          }
          for (; d0 < D * D; ++d0) {
            state_slot[d0] = static_cast<state_t>(s_ptr[d0]);
          }
        }
      }

      // move to the next index
      data_index_step(bs, num_seqs, hv, Hv);
    }
    at::native::cpublas::brgemm_release();
  });
}

inline float softplus(float x, double threshold = 20.0) {
  if (x > threshold)
    return x;
  else if (x < -threshold)
    return std::exp(x);
  else
    return std::log1p(std::exp(x));
}

inline at::vec::Vectorized<float> softplus(const at::vec::Vectorized<float>& x, double threshold = 20.0) {
  using Vec = at::vec::Vectorized<float>;
  Vec mask_hi = x > Vec(threshold);
  Vec mask_lo = x < Vec(-threshold);

  Vec expx = x.exp_u20();
  Vec log1pex = (expx + Vec(1.0f)).log();

  return Vec::blendv(Vec::blendv(log1pex, expx, mask_lo), x, mask_hi);
}

template <typename scalar_t>
inline std::pair<float, float> decode_qk_scale(
    const scalar_t* q, const scalar_t* k, int64_t dim) {
  using Vec = at::vec::Vectorized<float>;
  constexpr int64_t lanes = at::vec::Vectorized<scalar_t>::size();
  float sum_q = 0.0f, sum_k = 0.0f;
  Vec q_vec(0.0f), k_vec(0.0f);
  int64_t d = 0;
#pragma GCC unroll 4
  for (; d <= dim - lanes; d += lanes) {
    auto [q_lo, q_hi] = load_float_vec2(q + d);
    q_vec += q_lo * q_lo;
    q_vec += q_hi * q_hi;
    auto [k_lo, k_hi] = load_float_vec2(k + d);
    k_vec += k_lo * k_lo;
    k_vec += k_hi * k_hi;
  }
  for (; d < dim; ++d) {
    const float q_val = static_cast<float>(q[d]);
    const float k_val = static_cast<float>(k[d]);
    sum_q += q_val * q_val;
    sum_k += k_val * k_val;
  }
  sum_q += vec_reduce_sum(q_vec);
  sum_k += vec_reduce_sum(k_vec);
  return {1.0f / std::sqrt(sum_q + 1e-5f),
          1.0f / std::sqrt(sum_k + 1e-5f)};
}

#if defined(__riscv_v)
inline bool rvv_gdn_decode_enabled() {
  // Read per call so the baseline and candidate can run in the same process.
  const char* value = std::getenv("VLLM_RVV_GDN_DECODE");
  return value && std::atoi(value) != 0;
}

struct RvvGdnQueryKey {
  float q[vllm::riscv::gdn::kHeadDim];
  float k[vllm::riscv::gdn::kHeadDim];
};

inline void rvv_gdn_normalize(const at::BFloat16* q, const at::BFloat16* k,
                              RvvGdnQueryKey& normalized) {
  constexpr int dim = vllm::riscv::gdn::kHeadDim;
  const auto [q_scale, k_scale] = decode_qk_scale(q, k, dim);
  for (int d = 0; d < dim; ++d) {
    normalized.q[d] = static_cast<float>(q[d]) * q_scale;
    normalized.k[d] = static_cast<float>(k[d]) * k_scale;
  }
}

inline void rvv_gdn_update_head(const RvvGdnQueryKey& normalized,
                                const at::BFloat16* v, float a, at::BFloat16 b,
                                float log, float bias, double softplus_threshold,
                                float* state, at::BFloat16* out) {
  using namespace vllm::riscv::gdn;
  const float g = -std::exp(log) * softplus(a + bias, softplus_threshold);
  // Keep the BF16 overload and rounding used by the original Decode path.
  const float beta = 1 / (1 + std::exp(-b));
  const float scale = 1 / std::sqrt(kHeadDim);
  update_head(normalized.q, normalized.k, reinterpret_cast<const uint16_t*>(v),
              std::exp(g), beta, scale, state, reinterpret_cast<uint16_t*>(out));
}

void rvv_gdn_decode(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& A_log,
    const at::Tensor& dt_bias, float* state, at::BFloat16* out,
    int64_t num_heads, int64_t v_heads, double softplus_threshold) {
  using namespace vllm::riscv::gdn;
  using bf16 = at::BFloat16;
  const auto* q_data = q.const_data_ptr<bf16>();
  const auto* k_data = k.const_data_ptr<bf16>();
  const auto* v_data = v.const_data_ptr<bf16>();
  const auto* a_data = a.const_data_ptr<bf16>();
  const auto* b_data = b.const_data_ptr<bf16>();
  const auto* bias_data = dt_bias.const_data_ptr<bf16>();
  const auto* log_f32 = A_log.scalar_type() == at::kFloat
      ? A_log.const_data_ptr<float>() : nullptr;
  const auto* log_bf16 = log_f32 ? nullptr : A_log.const_data_ptr<bf16>();
  const int64_t group_size = v_heads / num_heads;
  const int64_t q_stride = q.stride(2);
  const int64_t k_stride = k.stride(2);
  const int64_t v_stride = v.stride(2);
  // Normalize once per value head in the same parallel region as its update.
  // Sharing the scales across grouped heads would require a separate barrier.
  at::parallel_for(0, v_heads, 1, [&](int64_t begin, int64_t end) {
    for (int64_t h = begin; h < end; ++h) {
      const int64_t group = h / group_size;
      const auto* q_head = q_data + group * q_stride;
      const auto* k_head = k_data + group * k_stride;
      RvvGdnQueryKey normalized;
      rvv_gdn_normalize(q_head, k_head, normalized);
      const float log = log_f32 ? log_f32[h] : static_cast<float>(log_bf16[h]);
      rvv_gdn_update_head(normalized, v_data + h * v_stride, a_data[h], b_data[h],
                          log, bias_data[h], softplus_threshold,
                          state + h * kHeadDim * kHeadDim, out + h * kHeadDim);
    }
  });
}

struct RvvGdnInputProjection {
  const at::Tensor& hidden;
  const at::Tensor& qkvz_weight;
  const at::Tensor& ba_weight;
#if defined(__riscv_zvfbfwma)
  const vllm::riscv::gdn::LosslessWeights* lossless = nullptr;
#endif
};

bool try_rvv_gdn_single_decode(
    const at::Tensor& mixed_qkv, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& conv_weight, at::Tensor& conv_state, at::Tensor& ssm_state,
    const at::Tensor& slots, const at::Tensor& starts, const at::Tensor& A_log,
    const at::Tensor& dt_bias, at::Tensor& out,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& norm_weight, double epsilon,
    int64_t activation, const at::Tensor* projection_weight = nullptr,
    const RvvGdnInputProjection* input_projection = nullptr) {
  using bf16 = at::BFloat16;
  using vllm::riscv::kPackTile;
  using vllm::riscv::gdn::kHeadDim;
  constexpr int64_t kKeyHeads = 16;
  constexpr int64_t kValueHeads = 32;
  constexpr int64_t kValueDim = kValueHeads * kHeadDim;
  constexpr int64_t kOutputDim = 2048;
  constexpr int64_t kQ = kKeyHeads * kHeadDim;
  constexpr int64_t kQkv = 2 * kQ + kValueHeads * kHeadDim;
  constexpr int64_t kQkvz = kQkv + kValueDim;
  constexpr int64_t kStateSize = kValueHeads * kHeadDim * kHeadDim;
  const auto dense = [](const at::Tensor& t, at::IntArrayRef shape,
                        at::ScalarType dtype) {
    return t.is_cpu() && t.is_contiguous() && t.scalar_type() == dtype &&
           t.sizes() == shape;
  };
  if (!rvv_gdn_decode_enabled() || at::get_num_threads() != kValueHeads ||
      at::in_parallel_region() ||
      !dense(conv_weight, {kQkv / kPackTile, 4, kPackTile}, at::kBFloat16) ||
      !dense(dt_bias, {kValueHeads}, at::kBFloat16) ||
      !(dense(A_log, {kValueHeads}, at::kFloat) ||
        dense(A_log, {kValueHeads}, at::kBFloat16)) ||
      !dense(slots, {1}, at::kInt) || !dense(starts, {2}, at::kInt)) {
    return false;
  }
  if (input_projection) {
#if defined(__riscv_zvfbfwma)
    using vllm::riscv::gdn::kInputHidden;
    if (!projection_weight || z || !norm_weight ||
        !dense(input_projection->hidden, {1, kInputHidden}, at::kBFloat16) ||
        !dense(input_projection->qkvz_weight,
               {kQkvz / kPackTile, kInputHidden, kPackTile}, at::kBFloat16) ||
        !(dense(input_projection->ba_weight, {1, kInputHidden, kPackTile},
                at::kBFloat16) ||
          dense(input_projection->ba_weight,
                {vllm::riscv::gdn::kInputWorkers / 4, vllm::riscv::gdn::kInputHidden, vllm::riscv::gdn::kInputWorkers / 4},
                at::kBFloat16))) {
      return false;
    }
#else
    return false;
#endif
  } else if (!dense(mixed_qkv, {1, kQkv}, at::kBFloat16) ||
             !dense(a, {1, kValueHeads}, at::kBFloat16) ||
             !dense(b, {1, kValueHeads}, at::kBFloat16)) {
    return false;
  }
  if (projection_weight) {
#if defined(__riscv_zvfbfwma)
    if ((!z && !input_projection) || !vllm::riscv::outer_m1_enabled() ||
        !dense(*projection_weight, {kOutputDim / kPackTile, kValueDim, kPackTile},
               at::kBFloat16) ||
        !dense(out, {1, kOutputDim}, at::kBFloat16)) {
      return false;
    }
#else
    return false;
#endif
  } else if (!dense(out, {1, kValueHeads, kHeadDim}, at::kBFloat16)) {
    return false;
  }
  if ((z.has_value() || input_projection) != norm_weight.has_value() ||
      (z && !dense(*z, {1, kValueHeads, kHeadDim}, at::kBFloat16)) ||
      (norm_weight && (!dense(*norm_weight, {kHeadDim}, at::kBFloat16) ||
                       (activation != 0 && activation != 1)))) {
    return false;
  }
  const bool conv_dim_last =
      conv_state.dim() == 3 && conv_state.size(1) == 3 &&
      conv_state.size(2) == kQkv && conv_state.stride(0) >= 3 * kQkv &&
      conv_state.stride(1) == kQkv && conv_state.stride(2) == 1;
  const bool conv_head_layout =
      conv_state.dim() == 3 && conv_state.size(1) == kQkv &&
      conv_state.size(2) == 3 && conv_state.stride(0) >= 3 * kQkv &&
      ((conv_state.stride(1) == 3 && conv_state.stride(2) == 1) ||
       (conv_state.stride(1) == 1 && conv_state.stride(2) == kQkv));
  if (!conv_state.is_cpu() || conv_state.scalar_type() != at::kBFloat16 ||
      !(conv_dim_last || conv_head_layout) ||
      !ssm_state.is_cpu() || ssm_state.scalar_type() != at::kFloat ||
      ssm_state.dim() != 4 ||
      ssm_state.sizes().slice(1) != at::IntArrayRef({kValueHeads, kHeadDim, kHeadDim}) ||
      ssm_state.stride(0) < kStateSize ||
      ssm_state.strides().slice(1) != at::IntArrayRef({kHeadDim * kHeadDim, kHeadDim, 1})) {
    return false;
  }
  const int64_t slot = slots.const_data_ptr<int32_t>()[0];
  const auto* offsets = starts.const_data_ptr<int32_t>();
  if (offsets[0] != 0 || offsets[1] != 1 || slot < 0 ||
      slot >= conv_state.size(0) || slot >= ssm_state.size(0)) {
    return false;
  }

  const auto bf16_bits = [](const at::Tensor& tensor) {
    return reinterpret_cast<const uint16_t*>(tensor.const_data_ptr<bf16>());
  };
  alignas(64) bf16 qkvz[kQkvz];
  alignas(64) bf16 ba[2 * kValueHeads];
  const auto* x = input_projection ? reinterpret_cast<const uint16_t*>(qkvz)
                                   : bf16_bits(mixed_qkv);
  const int64_t x_stride = input_projection ? kQkvz : mixed_qkv.stride(0);
  const auto* weights = bf16_bits(conv_weight);
  auto* conv = reinterpret_cast<uint16_t*>(conv_state.mutable_data_ptr<bf16>()) +
               slot * conv_state.stride(0);
  const bool conv_sd = conv_state.size(1) == 3;
  const int64_t sd = conv_sd ? conv_state.stride(2) : conv_state.stride(1);
  const int64_t st = conv_sd ? conv_state.stride(1) : conv_state.stride(2);
  auto* state = ssm_state.mutable_data_ptr<float>() + slot * ssm_state.stride(0);
  const auto* a_data = input_projection ? ba + kValueHeads : a.const_data_ptr<bf16>();
  const auto* b_data = input_projection ? ba : b.const_data_ptr<bf16>();
  const auto* bias = dt_bias.const_data_ptr<bf16>();
  const auto* log_f32 = A_log.scalar_type() == at::kFloat
      ? A_log.const_data_ptr<float>() : nullptr;
  const auto* log_bf16 = log_f32 ? nullptr : A_log.const_data_ptr<bf16>();
  auto* output = out.mutable_data_ptr<bf16>();
  alignas(64) bf16 normed[kValueDim];
  auto* core_output = projection_weight ? normed : output;
#if defined(__riscv_zvfbfwma)
  const auto* projection = projection_weight ? bf16_bits(*projection_weight) : nullptr;
  const auto* hidden = input_projection ? bf16_bits(input_projection->hidden) : nullptr;
  const auto* qkvz_weight = input_projection
      ? bf16_bits(input_projection->qkvz_weight) : nullptr;
  const auto* ba_weight = input_projection ? bf16_bits(input_projection->ba_weight) : nullptr;
  const auto* lossless = input_projection ? input_projection->lossless : nullptr;
  const bool narrow_ba = input_projection &&
      input_projection->ba_weight.dim() == 3 &&
      input_projection->ba_weight.size(0) == 8 &&
      input_projection->ba_weight.size(2) == 8;
#endif
  const auto* gates = input_projection ? qkvz + kQkv
                                        : (z ? z->const_data_ptr<bf16>() : nullptr);
  const auto* norm = norm_weight ? norm_weight->const_data_ptr<bf16>() : nullptr;
  const float eps = static_cast<float>(epsilon);
  const auto* decode_table = std::fegetround() == FE_TONEAREST
      ? vllm::riscv::sigmoid_lut::table().data() : nullptr;

  alignas(64) bf16 conv_qkv[kQkv];
  auto* conv_output = reinterpret_cast<uint16_t*>(conv_qkv);
  RvvGdnQueryKey normalized[kKeyHeads];
#pragma omp parallel
  {
    const float* table = decode_table && std::fegetround() == FE_TONEAREST
        ? decode_table : nullptr;
    const auto convolve = [&](int64_t first, int64_t last) {
      for (int64_t d = first; d < last; d += kPackTile) {
        vllm::riscv::conv4::run<false>(
            x, x_stride, weights, conv, sd, st, true, conv_output,
            kQkv, 1, d, d + kPackTile, nullptr, 0, 1, table);
      }
    };
#pragma omp for schedule(static)
    for (int64_t worker = 0; worker < kValueHeads; ++worker) {
#if defined(__riscv_zvfbfwma)
      if (hidden) {
        vllm::riscv::gdn::project_input_worker<true>(
            hidden, qkvz_weight, ba_weight, worker,
            reinterpret_cast<uint16_t*>(qkvz), reinterpret_cast<uint16_t*>(ba),
            lossless ? &lossless->qkvz : nullptr, narrow_ba);
      }
#endif
      if (worker < kKeyHeads) {
        const int64_t first = worker * kHeadDim;
        convolve(first, first + kHeadDim);
        convolve(kQ + first, kQ + first + kHeadDim);
        rvv_gdn_normalize(conv_qkv + first, conv_qkv + kQ + first,
                          normalized[worker]);
      } else {
        const int64_t first = 2 * kQ + (worker - kKeyHeads) * 2 * kHeadDim;
        convolve(first, first + 2 * kHeadDim);
      }
    }
#pragma omp for schedule(static)
    for (int64_t h = 0; h < kValueHeads; ++h) {
      const float log = log_f32 ? log_f32[h] : static_cast<float>(log_bf16[h]);
      bf16 recurrent[kHeadDim];
      auto* head_out = core_output + h * kHeadDim;
      rvv_gdn_update_head(normalized[h / 2], conv_qkv + 2 * kQ + h * kHeadDim,
                          a_data[h], b_data[h], log, bias[h], 20.0,
                          state + h * kHeadDim * kHeadDim,
                          gates ? recurrent : head_out);
      if (gates) {
        const auto* gate = gates + h * kHeadDim;
        if (activation == 1) {
          vllm::cpu::rms_norm_gated_row<bf16, 1>(
              head_out, recurrent, gate, norm, eps, kHeadDim, true, true);
        } else {
          vllm::cpu::rms_norm_gated_row<bf16, 0>(
              head_out, recurrent, gate, norm, eps, kHeadDim, true, true);
        }
      }
    }
#if defined(__riscv_zvfbfwma)
    if (projection) {
      // The recurrence loop's barrier publishes all normalized heads to GEMV.
#pragma omp for schedule(static) nowait
      for (int64_t col = 0; col < kOutputDim; col += kPackTile) {
        const auto* x_bits = reinterpret_cast<const uint16_t*>(normed);
        auto* y_bits = reinterpret_cast<uint16_t*>(output);
        if (lossless) {
          lossless->output.project_tile(x_bits, col, y_bits);
        } else {
          alignas(64) float scratch[kPackTile];
          vllm::riscv::packed_outer_columns(x_bits, projection, kValueDim,
                                           col, kPackTile, {}, scratch, y_bits);
        }
      }
    }
#endif
  }
  return true;
}

bool rvv_gdn_single_decode(
    const at::Tensor& qkv, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& conv_weight, at::Tensor& conv_state, at::Tensor& ssm_state,
    const at::Tensor& slots, const at::Tensor& starts, const at::Tensor& A_log,
    const at::Tensor& dt_bias, at::Tensor& out) {
  return try_rvv_gdn_single_decode(qkv, a, b, conv_weight, conv_state, ssm_state,
                                   slots, starts, A_log, dt_bias, out,
                                   std::nullopt, std::nullopt, 0.0, 0);
}

bool rvv_gdn_single_decode_gated(
    const at::Tensor& qkv, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& conv_weight, at::Tensor& conv_state, at::Tensor& ssm_state,
    const at::Tensor& slots, const at::Tensor& starts, const at::Tensor& A_log,
    const at::Tensor& dt_bias, at::Tensor& out,
    const std::optional<at::Tensor>& z, const std::optional<at::Tensor>& norm,
    double epsilon, int64_t activation) {
  return try_rvv_gdn_single_decode(qkv, a, b, conv_weight, conv_state, ssm_state,
                                   slots, starts, A_log, dt_bias, out, z, norm,
                                   epsilon, activation);
}

#if defined(__riscv_zvfbfwma)
bool rvv_gdn_single_decode_projected(
    const at::Tensor& qkv, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& conv_weight, at::Tensor& conv_state, at::Tensor& ssm_state,
    const at::Tensor& slots, const at::Tensor& starts, const at::Tensor& A_log,
    const at::Tensor& dt_bias, at::Tensor& out,
    const std::optional<at::Tensor>& z, const std::optional<at::Tensor>& norm,
    double epsilon, int64_t activation, const at::Tensor& projection_weight) {
  return try_rvv_gdn_single_decode(qkv, a, b, conv_weight, conv_state, ssm_state,
                                   slots, starts, A_log, dt_bias, out, z, norm,
                                   epsilon, activation, &projection_weight);
}

bool rvv_gdn_single_decode_layer(
    const at::Tensor& hidden, const at::Tensor& qkvz_weight,
    const at::Tensor& ba_weight, const at::Tensor& conv_weight,
    at::Tensor& conv_state, at::Tensor& ssm_state, const at::Tensor& slots,
    const at::Tensor& starts, const at::Tensor& A_log, const at::Tensor& dt_bias,
    at::Tensor& out, const at::Tensor& norm, double epsilon, int64_t activation,
    const at::Tensor& projection_weight) {
  const RvvGdnInputProjection input{hidden, qkvz_weight, ba_weight};
  return try_rvv_gdn_single_decode({}, {}, {}, conv_weight, conv_state, ssm_state,
                                   slots, starts, A_log, dt_bias, out, std::nullopt,
                                   norm, epsilon, activation, &projection_weight,
                                   &input);
}

std::optional<at::Tensor> try_rvv_gdn_decode_layer_impl(
    const at::Tensor& hidden, const at::Tensor& qkvz_weight,
    const at::Tensor& ba_weight, const at::Tensor& conv_weight,
    const at::Tensor& conv_cache, at::Tensor& ssm_state, const at::Tensor& slots,
    const at::Tensor& starts, const at::Tensor& A_log, const at::Tensor& dt_bias,
    const at::Tensor& norm, double epsilon, int64_t activation,
    const at::Tensor& projection_weight, bool conv_dim_first,
    const vllm::riscv::gdn::LosslessWeights* lossless) {
  if (conv_cache.dim() != 3 || hidden.sizes() != at::IntArrayRef({1, 2048})) {
    return std::nullopt;
  }
  (void)conv_dim_first;
  at::Tensor conv_state = conv_cache;
  static thread_local at::Tensor out_cache;
  if (!out_cache.defined() || out_cache.scalar_type() != hidden.scalar_type() ||
      out_cache.sizes() != hidden.sizes() || out_cache.device() != hidden.device()) {
    out_cache = at::empty_like(hidden);
  }
  auto& out = out_cache;
  const RvvGdnInputProjection input{hidden, qkvz_weight, ba_weight, lossless};
  if (!try_rvv_gdn_single_decode({}, {}, {}, conv_weight, conv_state, ssm_state,
                                 slots, starts, A_log, dt_bias, out, std::nullopt,
                                 norm, epsilon, activation, &projection_weight, &input)) {
    return std::nullopt;
  }
  return out;
}

std::optional<at::Tensor> try_rvv_gdn_decode_layer(
    const at::Tensor& hidden, const at::Tensor& qkvz_weight,
    const at::Tensor& ba_weight, const at::Tensor& conv_weight,
    const at::Tensor& conv_cache, at::Tensor& ssm_state, const at::Tensor& slots,
    const at::Tensor& starts, const at::Tensor& A_log, const at::Tensor& dt_bias,
    const at::Tensor& norm, double epsilon, int64_t activation,
    const at::Tensor& projection_weight, bool conv_dim_first) {
  return try_rvv_gdn_decode_layer_impl(hidden, qkvz_weight, ba_weight, conv_weight,
      conv_cache, ssm_state, slots, starts, A_log, dt_bias, norm, epsilon,
      activation, projection_weight, conv_dim_first, nullptr);
}
#endif
#endif

template <typename scalar_t, typename param_t, typename state_t>
void fused_sigmoid_gating_delta_rule_update_kernel_impl(
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const param_t* __restrict__ A_log_ptr,
    const scalar_t* __restrict__ a_ptr,
    const scalar_t* __restrict__ dt_bias_ptr,
    const scalar_t* __restrict__ b_ptr,
    const int32_t* __restrict__ indices_ptr,
    state_t* __restrict__ state_ptr,
    scalar_t* __restrict__ o_ptr,
    float* __restrict__ qk_scale_buf,
    int64_t seq_len,
    int64_t batch_size,
    int64_t num_heads,
    int64_t head_dim,
    int64_t v_num_heads,
    int64_t v_head_dim,
    int64_t q_strideB,
    int64_t q_strideS,
    int64_t q_strideH,
    int64_t k_strideB,
    int64_t k_strideS,
    int64_t k_strideH,
    int64_t v_strideB,
    int64_t v_strideS,
    int64_t v_strideH,
    int64_t state_slot_stride,
    bool use_qk_l2norm_in_kernel,
    double softplus_threshold) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  constexpr int64_t VecSize = bVec::size();
  constexpr int64_t fVecSize = fVec::size();
  int64_t group_size = v_num_heads / num_heads;
  double scale = 1 / std::sqrt(head_dim);
  fVec scale_vec = fVec(scale);
  if (use_qk_l2norm_in_kernel) {
    at::parallel_for(0, batch_size * seq_len * num_heads, 0, [&](int64_t begin, int64_t end) {
      int64_t bi{0}, si{0}, ni{0};
      data_index_init(begin, bi, batch_size, si, seq_len, ni, num_heads);
      for (int64_t i = begin; i < end; ++i) {
        const int64_t q_offset = bi * q_strideB + si * q_strideS + ni * q_strideH;
        const int64_t k_offset = bi * k_strideB + si * k_strideS + ni * k_strideH;
        const int64_t q_scale_offset = bi * seq_len * num_heads + si * num_heads + ni;
        const int64_t k_scale_offset = q_scale_offset + batch_size * seq_len * num_heads;
        const auto [q_scale, k_scale] =
            decode_qk_scale(q_ptr + q_offset, k_ptr + k_offset, head_dim);
        qk_scale_buf[q_scale_offset] = q_scale;
        qk_scale_buf[k_scale_offset] = k_scale;

        data_index_step(bi, batch_size, si, seq_len, ni, num_heads);
      }
    });
  }
  at::parallel_for(0, batch_size * seq_len * v_num_heads, 0, [&](int64_t begin, int64_t end) {
    int64_t bi{0}, si{0}, ni{0};
    data_index_init(begin, bi, batch_size, si, seq_len, ni, v_num_heads);
    for (int64_t i = begin; i < end; ++i) {
      int64_t cache_index = indices_ptr[bi];
      int64_t state_offset = cache_index * state_slot_stride + ni * head_dim * v_head_dim;
      float g_val = -std::exp(float(A_log_ptr[ni])) *
                    softplus(float(a_ptr[bi * v_num_heads + ni]) + float(dt_bias_ptr[ni]), softplus_threshold);
      float g_val_exp = std::exp(g_val);
      fVec g_val_exp_vec = fVec(g_val_exp);
      int64_t q_offset = si * q_strideS + bi * q_strideB + (ni / group_size) * q_strideH;
      int64_t k_offset = si * k_strideS + bi * k_strideB + (ni / group_size) * k_strideH;
      int64_t q_scale_offset = bi * seq_len * num_heads + si * num_heads + (ni / group_size);
      int64_t k_scale_offset = q_scale_offset + batch_size * seq_len * num_heads;
      float q_scale = use_qk_l2norm_in_kernel ? qk_scale_buf[q_scale_offset] : 1.0f;
      float k_scale = use_qk_l2norm_in_kernel ? qk_scale_buf[k_scale_offset] : 1.0f;
      int64_t v_offset = si * v_strideS + bi * v_strideB + ni * v_strideH;
      int64_t o_offset = ((bi * seq_len + si) * v_num_heads + ni) * v_head_dim;
      // See: https://github.com/sgl-project/sglang/pull/26634
      float beta_val = 1 / (1 + std::exp(-b_ptr[bi * v_num_heads + ni]));
      fVec beta_vec = fVec(beta_val);
      int64_t dvi = 0;
      for (; dvi <= v_head_dim - VecSize; dvi += VecSize) {
        fVec kv_mem_vec0 = fVec(float(0));
        fVec kv_mem_vec1 = fVec(float(0));
        for (int di = 0; di < head_dim; ++di) {
          fVec k_val_vec = fVec(k_ptr[k_offset + di] * k_scale);
          auto [state_vec0, state_vec1] = load_float_vec2(state_ptr + state_offset + di * v_head_dim + dvi);
          kv_mem_vec0 = kv_mem_vec0 + state_vec0 * g_val_exp_vec * k_val_vec;
          kv_mem_vec1 = kv_mem_vec1 + state_vec1 * g_val_exp_vec * k_val_vec;
        }
        auto [v_vec0, v_vec1] = load_float_vec2(v_ptr + v_offset + dvi);
        fVec dt_vec0 = (v_vec0 - kv_mem_vec0) * beta_vec;
        fVec dt_vec1 = (v_vec1 - kv_mem_vec1) * beta_vec;
        fVec o_vec0 = fVec(float(0));
        fVec o_vec1 = fVec(float(0));
        for (int di = 0; di < head_dim; ++di) {
          fVec q_vec = fVec(q_ptr[q_offset + di] * q_scale);
          fVec k_vec = fVec(k_ptr[k_offset + di] * k_scale);
          auto [state_vec0, state_vec1] = load_float_vec2(state_ptr + state_offset + di * v_head_dim + dvi);
          state_vec0 = state_vec0 * g_val_exp_vec + k_vec * dt_vec0;
          state_vec1 = state_vec1 * g_val_exp_vec + k_vec * dt_vec1;
          o_vec0 = o_vec0 + state_vec0 * q_vec * scale_vec;
          o_vec1 = o_vec1 + state_vec1 * q_vec * scale_vec;
          store_state_vec2<state_t>(
              state_ptr + state_offset + di * v_head_dim + dvi,
              state_vec0,
              state_vec1);
        }
        bVec o_vec = at::vec::convert_from_float<scalar_t>(o_vec0, o_vec1);
        o_vec.store(o_ptr + o_offset + dvi);
      }
      for (; dvi < v_head_dim; ++dvi) {
        float kv_mem_val = 0;
        for (int di = 0; di < head_dim; ++di) {
          float k_val = k_ptr[k_offset + di] * k_scale;
          float state_val =
              static_cast<float>(state_ptr[state_offset + di * v_head_dim + dvi]) *
              g_val_exp;
          kv_mem_val += state_val * k_val;
        }
        float v_val = v_ptr[v_offset + dvi];
        float dt_val = (v_val - kv_mem_val) * beta_val;
        float o_val = 0;
        for (int di = 0; di < head_dim; ++di) {
          float q_val = q_ptr[q_offset + di] * q_scale;
          float k_val = k_ptr[k_offset + di] * k_scale;
          float state_val =
              static_cast<float>(state_ptr[state_offset + di * v_head_dim + dvi]) *
              g_val_exp;
          state_val += k_val * dt_val;
          state_ptr[state_offset + di * v_head_dim + dvi] =
              static_cast<state_t>(state_val);
          o_val += state_val * q_val * scale;
        }
        o_ptr[o_offset + dvi] = o_val;
      }
      data_index_step(bi, batch_size, si, seq_len, ni, v_num_heads);
    }
  });
}

// Speculative-decode variant: processes a varlen batch where each sequence has
// ``q_len`` draft tokens, runs the recurrence sequentially over those tokens
// (inside the kernel, so one dispatch handles the whole draft block), reads the
// initial state from cache slot ``num_accepted-1`` and stores the state *after*
// token ``t`` into cache slot ``t`` (multi-slot rollback, matching the GPU
// kernel). Parallelized over (sequence, v_head, value-column block); the
// per-sequence token loop is sequential as required by the recurrence.
template <typename scalar_t, typename param_t, typename state_t>
void fused_sigmoid_gating_delta_rule_update_spec_kernel_impl(
    const scalar_t* __restrict__ q_ptr,  // [T, HK, EK]
    const scalar_t* __restrict__ k_ptr,  // [T, HK, EK]
    const scalar_t* __restrict__ v_ptr,  // [T, HV, EV]
    const param_t* __restrict__ A_log_ptr,
    const scalar_t* __restrict__ a_ptr,  // [T, HV]
    const scalar_t* __restrict__ dt_bias_ptr,
    const scalar_t* __restrict__ b_ptr,  // [T, HV]
    const int32_t* __restrict__ spec_indices_ptr,  // [N, S]
    const int32_t* __restrict__ num_accepted_ptr,  // [N]
    const int32_t* __restrict__ cu_seqlens_ptr,     // [N + 1]
    state_t* __restrict__ state_ptr,
    scalar_t* __restrict__ o_ptr,  // [T, HV, EV]
    float* __restrict__ qk_scale_buf,  // [2, T, HK]
    int64_t total_tokens,
    int64_t batch_size,
    int64_t spec_stride,
    int64_t num_heads,
    int64_t head_dim,
    int64_t v_num_heads,
    int64_t v_head_dim,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t v_strideT,
    int64_t v_strideH,
    int64_t state_slot_stride,
    bool use_qk_l2norm_in_kernel,
    double softplus_threshold) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t VecSize = bVec::size();
  constexpr int64_t fVecSize = fVec::size();
  static_assert(VecSize == 2 * fVecSize);
  int64_t group_size = v_num_heads / num_heads;
  const float scale = 1.f / std::sqrt((float)head_dim);

  if (use_qk_l2norm_in_kernel) {
    float eps = 1e-5f;
    at::parallel_for(0, total_tokens * num_heads, 0, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        int64_t ti = i / num_heads;
        int64_t ni = i % num_heads;
        const scalar_t* qp = q_ptr + ti * q_strideT + ni * q_strideH;
        const scalar_t* kp = k_ptr + ti * k_strideT + ni * k_strideH;
        float sq = 0.f, sk = 0.f;
        for (int64_t d = 0; d < head_dim; ++d) {
          float qv = (float)qp[d];
          sq += qv * qv;
          float kv = (float)kp[d];
          sk += kv * kv;
        }
        qk_scale_buf[ti * num_heads + ni] = 1.f / std::sqrt(sq + eps);
        qk_scale_buf[total_tokens * num_heads + ti * num_heads + ni] = 1.f / std::sqrt(sk + eps);
      }
    });
  }

  // Columns of the state are independent, so each work item owns one
  // [head_dim, block_v] column block of one head and carries it in fp32
  // across the draft tokens: the cache slot is read once per step and each
  // intermediate state is only written. Two vectors per item (64 columns on
  // AVX-512) measured fastest on Xeon, vs. one vector or a whole head.
  constexpr int64_t block_v = 2 * VecSize;
  const int64_t num_v_blocks = div_up(v_head_dim, block_v);
  at::parallel_for(0, batch_size * v_num_heads * num_v_blocks, 0, [&](int64_t begin, int64_t end) {
    std::vector<float> scratch(head_dim * (block_v + 2));
    float* __restrict__ h = scratch.data();
    float* __restrict__ q_f = h + head_dim * block_v;
    float* __restrict__ k_f = q_f + head_dim;
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t bi = idx / (v_num_heads * num_v_blocks);
      const int64_t ni = (idx / num_v_blocks) % v_num_heads;
      const int64_t dv_begin = (idx % num_v_blocks) * block_v;
      const int64_t dv_size = std::min(block_v, v_head_dim - dv_begin);
      const int64_t kh = ni / group_size;
      const int64_t q_start = cu_seqlens_ptr[bi];
      const int64_t q_len = cu_seqlens_ptr[bi + 1] - q_start;
      if (q_len <= 0) {
        continue;
      }
      const int64_t acc = (int64_t)num_accepted_ptr[bi];
      // Clamp acc-1 to >=0: when num_accepted is 0 the unclamped index reads
      // out of bounds and yields an arbitrary prev_slot used to index the SSM
      // state. Mirrors the GPU guard tl.maximum(num_accepted - 1, 0).
      const int64_t prev_slot =
          (int64_t)spec_indices_ptr[bi * spec_stride + (acc > 0 ? acc - 1 : 0)];
      const int64_t block_offset = ni * head_dim * v_head_dim + dv_begin;
      const state_t* src = state_ptr + prev_slot * state_slot_stride + block_offset;
      for (int64_t di = 0; di < head_dim; ++di) {
        int64_t c = 0;
        for (; c + VecSize <= dv_size; c += VecSize) {
          auto [s0, s1] = load_float_vec2(src + di * v_head_dim + c);
          s0.store(h + di * block_v + c);
          s1.store(h + di * block_v + c + fVecSize);
        }
        for (; c < dv_size; ++c) {
          h[di * block_v + c] = static_cast<float>(src[di * v_head_dim + c]);
        }
      }

      for (int64_t t = 0; t < q_len; ++t) {
        const int64_t token = q_start + t;
        const int64_t cur_slot = (int64_t)spec_indices_ptr[bi * spec_stride + t];
        state_t* dst = state_ptr + cur_slot * state_slot_stride + block_offset;
        const float g_val = -std::exp((float)A_log_ptr[ni]) *
            softplus((float)a_ptr[token * v_num_heads + ni] + (float)dt_bias_ptr[ni], softplus_threshold);
        const float g_val_exp = std::exp(g_val);
        const float beta_val = 1.f / (1.f + std::exp(-(float)b_ptr[token * v_num_heads + ni]));
        const float q_scale =
            (use_qk_l2norm_in_kernel ? qk_scale_buf[token * num_heads + kh] : 1.f) * scale;
        const float k_scale =
            use_qk_l2norm_in_kernel ? qk_scale_buf[total_tokens * num_heads + token * num_heads + kh] : 1.f;
        const scalar_t* q_tok = q_ptr + token * q_strideT + kh * q_strideH;
        const scalar_t* k_tok = k_ptr + token * k_strideT + kh * k_strideH;
        for (int64_t di = 0; di < head_dim; ++di) {
          q_f[di] = (float)q_tok[di] * q_scale;
          k_f[di] = (float)k_tok[di] * k_scale;
        }
        const scalar_t* v_tok = v_ptr + token * v_strideT + ni * v_strideH + dv_begin;
        scalar_t* o_tok = o_ptr + (token * v_num_heads + ni) * v_head_dim + dv_begin;
        const fVec g_vec(g_val_exp);
        const fVec beta_vec(beta_val);

        int64_t c0 = 0;
        for (; c0 + VecSize <= dv_size; c0 += VecSize) {
          fVec kv0(0.f), kv1(0.f);
          for (int64_t di = 0; di < head_dim; ++di) {
            const fVec k_vec(k_f[di]);
            const float* hp = h + di * block_v + c0;
            kv0 = at::vec::fmadd(fVec::loadu(hp), k_vec, kv0);
            kv1 = at::vec::fmadd(fVec::loadu(hp + fVecSize), k_vec, kv1);
          }
          auto [v0, v1] = load_float_vec2(v_tok + c0);
          const fVec dt0 = (v0 - kv0 * g_vec) * beta_vec;
          const fVec dt1 = (v1 - kv1 * g_vec) * beta_vec;
          fVec o0(0.f), o1(0.f);
          for (int64_t di = 0; di < head_dim; ++di) {
            const fVec k_vec(k_f[di]);
            const fVec q_vec(q_f[di]);
            float* hp = h + di * block_v + c0;
            const fVec s0 = at::vec::fmadd(fVec::loadu(hp), g_vec, k_vec * dt0);
            const fVec s1 = at::vec::fmadd(fVec::loadu(hp + fVecSize), g_vec, k_vec * dt1);
            s0.store(hp);
            s1.store(hp + fVecSize);
            o0 = at::vec::fmadd(s0, q_vec, o0);
            o1 = at::vec::fmadd(s1, q_vec, o1);
            stream_state_vec2<state_t>(dst + di * v_head_dim + c0, s0, s1);
          }
          at::vec::convert_from_float<scalar_t>(o0, o1).store(o_tok + c0);
        }
        for (int64_t c = c0; c < dv_size; ++c) {
          float kv_mem = 0.f;
          for (int64_t di = 0; di < head_dim; ++di) {
            kv_mem += h[di * block_v + c] * k_f[di];
          }
          const float dt = ((float)v_tok[c] - kv_mem * g_val_exp) * beta_val;
          float o_val = 0.f;
          for (int64_t di = 0; di < head_dim; ++di) {
            const float s = h[di * block_v + c] * g_val_exp + k_f[di] * dt;
            h[di * block_v + c] = s;
            dst[di * v_head_dim + c] = static_cast<state_t>(s);
            o_val += s * q_f[di];
          }
          o_tok[c] = static_cast<scalar_t>(o_val);
        }
      }
    }
#if defined(CPU_CAPABILITY_AVX512)
    // Streaming stores are weakly ordered; drain them before the join.
    _mm_sfence();
#endif
  });
}

template <typename scalar_t, typename param_t>
void fused_gdn_gating_kernel_impl(
    const param_t* __restrict__ A_log,
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ dt_bias,
    float* __restrict__ out,
    scalar_t* __restrict__ beta,
    int64_t batch,
    int64_t num_heads,
    int64_t a_stride,
    int64_t b_stride) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int vec_size = bVec::size();
  constexpr int fvec_size = fVec::size();
  const fVec neg_one(-1.0f);
  at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
    int64_t j = 0;
    for (; j + vec_size <= num_heads; j += vec_size) {
      const auto [a_log0, a_log1] = load_float_vec2(A_log + j);
      const auto [bias0, bias1] = load_float_vec2(dt_bias + j);
      const fVec decay0 = neg_one * a_log0.exp_u20();
      const fVec decay1 = neg_one * a_log1.exp_u20();
      for (int64_t i = begin; i < end; ++i) {
        const int64_t offset = i * num_heads + j;
        const auto [a0, a1] = load_float_vec2(a + i * a_stride + j);
        const auto [b0, b1] = load_float_vec2(b + i * b_stride + j);
        (decay0 * softplus(a0 + bias0)).store(out + offset);
        (decay1 * softplus(a1 + bias1)).store(out + offset + fvec_size);
        at::vec::convert_from_float<scalar_t>(fast_sigmoid(b0), fast_sigmoid(b1))
            .store(beta + offset);
      }
    }
    for (; j < num_heads; ++j) {
      const float decay = -std::exp(float(A_log[j]));
      const float bias = float(dt_bias[j]);
      for (int64_t i = begin; i < end; ++i) {
        const int64_t offset = i * num_heads + j;
        out[offset] = decay * softplus(float(a[i * a_stride + j]) + bias);
        beta[offset] = 1 / (1 + std::exp(-b[i * b_stride + j]));
      }
    }
  });
}

}  // anonymous namespace

#if defined(__riscv_zvfbfwma)
std::optional<at::Tensor> vllm::riscv::gdn::decode_layer_lossless(
    const at::Tensor& hidden, const at::Tensor& qkvz_weight,
    const at::Tensor& ba_weight, const at::Tensor& conv_weight,
    const at::Tensor& conv_cache, at::Tensor& ssm_state, const at::Tensor& slots,
    const at::Tensor& starts, const at::Tensor& A_log, const at::Tensor& dt_bias,
    const at::Tensor& norm, double epsilon, int64_t activation,
    const at::Tensor& projection_weight, bool conv_dim_first,
    const LosslessWeights& lossless) {
  return try_rvv_gdn_decode_layer_impl(hidden, qkvz_weight, ba_weight, conv_weight,
      conv_cache, ssm_state, slots, starts, A_log, dt_bias, norm, epsilon,
      activation, projection_weight, conv_dim_first, &lossless);
}
#endif

template <int CHUNK_SIZE>
std::tuple<at::Tensor, at::Tensor> prepare_chunk_indices(const at::Tensor& cu_seqlens) {
  struct ChunkPlan {
    std::vector<int32_t> sequence_offsets;
    at::Tensor indices;
    at::Tensor offsets;
  };

  // The same token layout recurs across the GDN layers of a forward pass.
  // Compare the offset contents because a caller may reuse the source tensor.
  static thread_local ChunkPlan plan;
  const int32_t* offsets_data = cu_seqlens.const_data_ptr<int32_t>();
  const int64_t num_offsets = cu_seqlens.size(0);
  if (std::equal(offsets_data, offsets_data + num_offsets,
                 plan.sequence_offsets.begin(), plan.sequence_offsets.end())) {
    return {plan.indices, plan.offsets};
  }

  const int64_t num_seqs = num_offsets - 1;
  at::Tensor chunk_offsets = at::empty({num_seqs + 1}, cu_seqlens.options());
  auto* chunk_offsets_data = chunk_offsets.data_ptr<int32_t>();
  int32_t num_chunks = 0;
  chunk_offsets_data[0] = 0;
  for (int64_t row = 0; row < num_seqs; ++row) {
    num_chunks += div_up(offsets_data[row + 1] - offsets_data[row], CHUNK_SIZE);
    chunk_offsets_data[row + 1] = num_chunks;
  }
  at::Tensor chunk_indices = at::empty({num_chunks, 2}, cu_seqlens.options());
  int32_t* indices_data = chunk_indices.data_ptr<int32_t>();

  int64_t idx = 0;
  for (int32_t row = 0; row < num_seqs; ++row) {
    const int32_t num_chunks = chunk_offsets_data[row + 1] - chunk_offsets_data[row];

    for (int32_t col = 0; col < num_chunks; ++col) {
      indices_data[idx * 2 + 0] = row;
      indices_data[idx * 2 + 1] = col;
      idx++;
    }
  }
  plan = {std::vector<int32_t>(offsets_data, offsets_data + num_offsets),
          std::move(chunk_indices), std::move(chunk_offsets)};
  return {plan.indices, plan.offsets};
}

#define DISPATCH_HEAD_DIM_CASE(launch_macro, hd) \
  case hd: {                                     \
    launch_macro(hd);                            \
    break;                                       \
  }

// [NB]: add new head_dim support here
#define DISPATCH_HEAD_DIM(dim, launch_macro)                 \
  switch (dim) {                                             \
    DISPATCH_HEAD_DIM_CASE(launch_macro, 64)                 \
    DISPATCH_HEAD_DIM_CASE(launch_macro, 128)                \
    default:                                                 \
      TORCH_CHECK(false, "Unexpected head dim size, ", dim); \
  }

#define LAUNCH_L2NORM_KERNEL(HD)        \
  l2norm_fwd_kernel_impl<scalar_t, HD>( \
      query_norm.data_ptr<scalar_t>(),  \
      key_norm.data_ptr<scalar_t>(),    \
      query.data_ptr<scalar_t>(),       \
      key.data_ptr<scalar_t>(),         \
      eps,                              \
      T,                                \
      H,                                \
      query.stride(1),                  \
      query.stride(2),                  \
      key.stride(1),                    \
      key.stride(2));

std::tuple<at::Tensor, at::Tensor> l2norm_fwd(const at::Tensor& query, const at::Tensor& key, double eps) {
  int64_t B = query.size(0);
  int64_t T = query.size(1);
  int64_t H = query.size(2);
  int64_t D = query.size(3);

  at::Tensor query_norm = at::empty(query.sizes(), query.options());
  at::Tensor key_norm = at::empty(key.sizes(), key.options());

  AT_DISPATCH_REDUCED_FLOATING_TYPES(
      query.scalar_type(), "l2norm_fwd", [&] { DISPATCH_HEAD_DIM(D, LAUNCH_L2NORM_KERNEL); });

  return std::make_tuple(query_norm, key_norm);
}

// [NB]: instantiate decay_mask to avoid heavy recomputation in the kernel with exp
template <int CHUNK_SIZE>
at::Tensor chunk_local_cumsum(const at::Tensor& g, const at::Tensor& cu_seqlens, const at::Tensor& chunk_indices) {
  int64_t B = g.size(0);
  // int64_t T = g.size(1);
  int64_t Hv = g.size(2);
  int64_t NT = chunk_indices.size(0);

  at::Tensor g_ = at::empty({B, NT, Hv, CHUNK_SIZE}, g.options());
  AT_DISPATCH_FLOATING_TYPES(g.scalar_type(), "chunk_local_cumsum", [&] {
    chunk_local_cumsum_kernel_impl<scalar_t, CHUNK_SIZE>(
        g_.data_ptr<scalar_t>(),
        g.data_ptr<scalar_t>(),
        cu_seqlens.data_ptr<int32_t>(),
        chunk_indices.data_ptr<int32_t>(),
        Hv,
        NT);
  });
  return g_;
}

#define LAUNCH_CHUNK_GATED_DELTA_RULE_FWD_INTRA_KERNEL(HD)                \
  chunk_gated_delta_rule_fwd_intra_kernel_impl<scalar_t, HD, CHUNK_SIZE>( \
      w.data_ptr<scalar_t>(),                                             \
      u.data_ptr<scalar_t>(),                                             \
      decay_mask.data_ptr<float>(),                                       \
      k.data_ptr<scalar_t>(),                                             \
      v.data_ptr<scalar_t>(),                                             \
      g.data_ptr<float>(),                                                \
      beta.data_ptr<scalar_t>(),                                          \
      cu_seqlens.data_ptr<int32_t>(),                                     \
      chunk_indices.data_ptr<int32_t>(),                                  \
      H,                                                                  \
      Hv,                                                                 \
      NT,                                                                 \
      k.stride(1),                                                        \
      k.stride(2),                                                        \
      v.stride(1),                                                        \
      v.stride(2));

template <int CHUNK_SIZE>
std::tuple<at::Tensor, at::Tensor, at::Tensor> chunk_gated_delta_rule_fwd_intra(
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& chunk_indices) {
  int64_t B = k.size(0);
  int64_t T = k.size(1);
  int64_t H = k.size(2);
  int64_t D = k.size(3);
  int64_t Hv = v.size(2);
  int64_t Dv = v.size(3);
  int64_t NT = chunk_indices.size(0);

  at::Tensor w = at::empty({B, T, Hv, D}, k.options());                                 // BFloat16
  at::Tensor u = at::empty({B, T, Hv, Dv}, k.options());                                // BFloat16
  at::Tensor decay_mask = at::empty({B, NT, Hv, CHUNK_SIZE, CHUNK_SIZE}, g.options());  // Float
  AT_DISPATCH_REDUCED_FLOATING_TYPES(k.scalar_type(), "chunk_gated_delta_rule_fwd_intra", [&] {
    DISPATCH_HEAD_DIM(D, LAUNCH_CHUNK_GATED_DELTA_RULE_FWD_INTRA_KERNEL);
  });

  return std::make_tuple(w, u, decay_mask);
}

#define LAUNCH_CHUNK_GATED_DELTA_RULE_FWD_INTER_KERNEL(HD)                    \
  chunk_gated_delta_rule_fwd_inter_kernel_impl<scalar_t, state_t, HD, CHUNK_SIZE>( \
      o.data_ptr<scalar_t>(),                                             \
      initial_state.data_ptr<state_t>(),                                  \
      initial_state_indices.data_ptr<int32_t>(),                          \
      q.data_ptr<scalar_t>(),                                             \
      k.data_ptr<scalar_t>(),                                             \
      w.data_ptr<scalar_t>(),                                             \
      u.data_ptr<scalar_t>(),                                             \
      g.data_ptr<float>(),                                                \
      decay_mask.data_ptr<float>(),                                       \
      cu_seqlens.data_ptr<int32_t>(),                                     \
      chunk_offsets.data_ptr<int32_t>(),                                  \
      H,                                                                  \
      Hv,                                                                 \
      num_seqs,                                                           \
      q.stride(1),                                                        \
      q.stride(2),                                                        \
      k.stride(1),                                                        \
      k.stride(2),                                                        \
      initial_state.stride(0));

template <typename state_t, int CHUNK_SIZE>
std::tuple<at::Tensor, at::Tensor> chunk_gated_delta_rule_fwd_inter(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& w,
    const at::Tensor& u,
    const at::Tensor& g,
    const at::Tensor& decay_mask,
    const at::Tensor& initial_state,
    bool output_final_state,
    const at::Tensor& cu_seqlens,
    const at::Tensor& chunk_offsets,
    const at::Tensor& initial_state_indices) {
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  const int64_t Hv = w.size(2);
  const int64_t Dv = u.size(3);
  const int64_t num_seqs = initial_state_indices.size(0);

  at::Tensor o = at::empty({B, T, Hv, Dv}, q.options());
  AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "chunk_gated_delta_rule_fwd_inter", [&] {
    DISPATCH_HEAD_DIM(D, LAUNCH_CHUNK_GATED_DELTA_RULE_FWD_INTER_KERNEL);
  });

  return std::make_tuple(o, initial_state);
}

// [NB]: Support only varlen inputs
//   B: packed batch dim of q/k/v (== 1)
//   num_seqs: number of variable-length sequences
//
//   query: [B, T, H, D]
//   key: [B, T, H, D]
//   value: [B, T, Hv, Dv]
//   g: [B, T, Hv] FP32
//   beta: [B, T, Hv]
//   initial_state: [num_seqs, Hv, Dv, D] FP16, BF16, or FP32 persisted state
//   cu_seqlens: [num_seqs + 1] INT32
//

namespace {
inline double gdn_now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
inline bool gdn_timing_enabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("VLLM_CPU_GDN_TIMING");
    return value != nullptr && std::atoi(value) != 0;
  }();
  return enabled;
}
}  // namespace

std::tuple<at::Tensor, at::Tensor> chunk_gated_delta_rule_cpu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    bool output_final_state,
    const at::Tensor& cu_seqlens,
    bool head_first,
    bool use_qk_l2norm_in_kernel,
    const at::Tensor& initial_state_indices,
    double eps = 1e-6) {
  TORCH_CHECK(!head_first, "chunk_gated_delta_rule_cpu: does not support head first");

  int64_t B = query.size(0);
  int64_t T = query.size(1);
  int64_t H = query.size(2);
  int64_t D = query.size(3);
  int64_t Hv = value.size(2);
  int64_t Dv = value.size(3);
  int64_t num_seqs = initial_state_indices.size(0);

  TORCH_CHECK(B == 1, __func__, ": expect batch size to be 1");
  TORCH_CHECK(Hv % H == 0, __func__, ": expect num_heads_kv multiple of num_heads.");
  TORCH_CHECK(D % 32 == 0, __func__, ": expect head_dim to be multiples of 32.");
  TORCH_CHECK(Dv % 32 == 0, __func__, ": expect head_dim_v to be multiples of 32.");
  TORCH_CHECK(D == Dv, __func__, ": expect head_dim to be equal to head_dim_v.");
  CHECK_INPUT_SHAPE_DTYPE<true>(query, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(key, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(value, {B, T, Hv, Dv}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<false>(g, {B, T, Hv}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(beta, {B, T, Hv}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<false>(cu_seqlens, {num_seqs + 1}, at::kInt);
  TORCH_CHECK(initial_state.sizes() == at::IntArrayRef({initial_state.size(0), Hv, Dv, D}),
              "chunk_gated_delta_rule_cpu: initial_state shape mismatch, got ", initial_state.sizes());
  TORCH_CHECK(
      initial_state.scalar_type() == at::kFloat ||
          initial_state.scalar_type() == at::kBFloat16 ||
          initial_state.scalar_type() == at::kHalf,
      "chunk_gated_delta_rule_cpu: initial_state dtype must be float16, "
      "bfloat16, or float32");
  CHECK_CPU(initial_state);
  // initial_state may be a pooled/paged buffer with padding between slots
  // (e.g. mamba cache-align mode), so only the per-slot (Hv, Dv, D) layout
  // needs to be densely packed; dim 0's stride is read at runtime instead of
  // assumed, mirroring conv.cpp's conv_state_slot_stride handling.
  TORCH_CHECK(initial_state.stride(-1) == 1 && initial_state.stride(-2) == D &&
                  initial_state.stride(-3) == Dv * D,
              "chunk_gated_delta_rule_cpu: expect initial_state to be contiguous per pool slot.");
  CHECK_INPUT_SHAPE_DTYPE<false>(initial_state_indices, {num_seqs}, at::kInt);

  constexpr int CHUNK_SIZE = 64;
  const bool timing = gdn_timing_enabled();
  const double t_start = timing ? gdn_now_us() : 0.0;
  double t_prepare = 0.0, t_l2 = 0.0, t_cumsum = 0.0, t_intra = 0.0;

  // prepare chunk indices
  auto [chunk_indices, chunk_offsets] = prepare_chunk_indices<CHUNK_SIZE>(cu_seqlens);
  if (timing) {
    const double t = gdn_now_us();
    t_prepare = t - t_start;
  }

  float scale = 1.0 / std::sqrt(D);
  const double t_l2_start = timing ? gdn_now_us() : 0.0;
  auto [query_, key_] = use_qk_l2norm_in_kernel ? l2norm_fwd(query, key, eps) : std::make_tuple(query.mul(scale), key);
  if (timing) {
    const double t = gdn_now_us();
    t_l2 = t - t_l2_start;
  }

  const double t_cs_start = timing ? gdn_now_us() : 0.0;
  auto g_ = chunk_local_cumsum<CHUNK_SIZE>(g, cu_seqlens, chunk_indices);
  if (timing) {
    const double t = gdn_now_us();
    t_cumsum = t - t_cs_start;
  }

  // fused kkt + solve_tril + recompute_w_u
  const double t_intra_start = timing ? gdn_now_us() : 0.0;
  auto [w, u, decay_mask] =
      chunk_gated_delta_rule_fwd_intra<CHUNK_SIZE>(key_, value, g_, beta, cu_seqlens, chunk_indices);
  if (timing) {
    const double t = gdn_now_us();
    t_intra = t - t_intra_start;
  }

  // fused `chunk_gated_delta_rule_fwd_h` + `chunk_fwd_o`
  auto launch_inter = [local_query = query_,
                       local_key = key_,
                       local_w = w,
                       local_u = u,
                       local_decay_mask = decay_mask,
                       local_chunk_offsets = chunk_offsets,
                       g_,
                       initial_state,
                       output_final_state,
                       cu_seqlens,
                       initial_state_indices](auto state_tag) {
    using state_t = decltype(state_tag);
    return chunk_gated_delta_rule_fwd_inter<state_t, CHUNK_SIZE>(
        local_query,
        local_key,
        local_w,
        local_u,
        g_,
        local_decay_mask,
        initial_state,
        output_final_state,
        cu_seqlens,
        local_chunk_offsets,
        initial_state_indices);
  };




  const double t_inter_start = timing ? gdn_now_us() : 0.0;
  auto output_and_state =
      initial_state.scalar_type() == at::kFloat
          ? launch_inter(float{})
          : initial_state.scalar_type() == at::kBFloat16
              ? launch_inter(at::BFloat16{})
              : launch_inter(at::Half{});
  auto [output, final_state] = output_and_state;
  if (timing) {
    const double t = gdn_now_us();
    std::fprintf(stderr,
                 "[GDN-T] T=%lld prep=%.1f l2=%.1f cumsum=%.1f intra=%.1f "
                 "inter=%.1f total=%.1f us\n",
                 (long long)T, t_prepare, t_l2, t_cumsum, t_intra,
                 t - t_inter_start, t - t_start);
  }

  return std::make_tuple(output, final_state);
}

// A_log: [v_num_heads]
// dt_bias: [v_num_heads]
// query: [seq_len, batch_size, num_heads, head_dim]
// key: [seq_len, batch_size, num_heads, head_dim]
// value: [seq_len, batch_size, v_num_heads, v_head_dim]
// a: [batch_size, v_num_heads]
// b: [batch_size, v_num_heads]
// initial_state_source:[num_tokens, v_num_heads, head_dim, v_head_dim]
//   FP16, BF16, or FP32 persisted state; recurrent arithmetic remains FP32.
// initial_state_indices: [batch_size]
// cu_seqlens: [batch_size + 1]
at::Tensor fused_sigmoid_gating_delta_rule_update_cpu(
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& initial_state_source,
    const at::Tensor& initial_state_indices,
    const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel,
    double softplus_beta = 1.0,
    double softplus_threshold = 20.0) {
  CHECK_DIM(4, q);
  CHECK_DIM(4, v);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  int64_t seq_len = q.size(0);
  int64_t batch_size = q.size(1);
  int64_t num_heads = q.size(2);
  int64_t head_dim = q.size(3);
  int64_t v_num_heads = v.size(2);
  int64_t v_head_dim = v.size(3);
  CHECK_INPUT_SHAPE_DTYPE<true>(k, {seq_len, batch_size, num_heads, head_dim}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(v, {seq_len, batch_size, v_num_heads, v_head_dim}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(a, {batch_size, v_num_heads}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(dt_bias, {v_num_heads}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(b, {batch_size, v_num_heads}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(initial_state_indices, {batch_size}, at::kInt);
  CHECK_INPUT_SHAPE_DTYPE<true>(cu_seqlens, {batch_size + 1}, at::kInt);
  TORCH_CHECK(
      initial_state_source.scalar_type() == at::kFloat ||
          initial_state_source.scalar_type() == at::kBFloat16 ||
          initial_state_source.scalar_type() == at::kHalf,
      "fused_sigmoid_gating_delta_rule_update_cpu: initial_state dtype must "
      "be float16, bfloat16, or float32");
  TORCH_CHECK(
      initial_state_source.sizes() ==
          at::IntArrayRef(
              {initial_state_source.size(0), v_num_heads, head_dim, v_head_dim}),
      "Input tensor shape mismatch for initial_state_source");
  CHECK_CPU(initial_state_source);
  TORCH_CHECK(
      initial_state_source.stride(-1) == 1 &&
          initial_state_source.stride(-2) == v_head_dim &&
          initial_state_source.stride(-3) == head_dim * v_head_dim,
      "fused_sigmoid_gating_delta_rule_update_cpu: expect initial_state_source "
      "to be contiguous per pool slot.");
  CHECK(initial_state_source.size(0) >= batch_size);
  CHECK_EQ(v_num_heads % num_heads, 0);
  TORCH_CHECK(
      A_log.sizes() == at::IntArrayRef({v_num_heads}),
      "Input tensor shape mismatch: expected ",
      at::IntArrayRef({v_num_heads}),
      ", got ",
      A_log.sizes());

  int64_t q_strideB = q.stride(1);
  int64_t q_strideS = q.stride(0);
  int64_t q_strideH = q.stride(2);
  int64_t k_strideB = k.stride(1);
  int64_t k_strideS = k.stride(0);
  int64_t k_strideH = k.stride(2);
  int64_t v_strideB = v.stride(1);
  int64_t v_strideS = v.stride(0);
  int64_t v_strideH = v.stride(2);
  // IMPORTANT: To make the kernal compatible with vLLM KV cache layout 
  int64_t state_slot_stride = initial_state_source.stride(0);
  at::Tensor core_attn_out = at::empty({batch_size, seq_len, v_num_heads, v_head_dim}, q.options());
#if defined(__riscv_v)
  if (seq_len == 1 && batch_size == 1 && use_qk_l2norm_in_kernel &&
      head_dim == vllm::riscv::gdn::kHeadDim &&
      v_head_dim == vllm::riscv::gdn::kHeadDim &&
      q.scalar_type() == at::kBFloat16 &&
      initial_state_source.scalar_type() == at::kFloat &&
      (A_log.scalar_type() == at::kFloat ||
       A_log.scalar_type() == at::kBFloat16) &&
      A_log.is_cpu() && A_log.is_contiguous() && rvv_gdn_decode_enabled()) {
    const int64_t slot = initial_state_indices.const_data_ptr<int32_t>()[0];
    TORCH_CHECK(slot >= 0 && slot < initial_state_source.size(0),
                "Invalid GDN decode state slot");
    rvv_gdn_decode(q, k, v, a, b, A_log, dt_bias,
                   initial_state_source.mutable_data_ptr<float>() +
                       slot * state_slot_stride,
                   core_attn_out.mutable_data_ptr<at::BFloat16>(),
                   num_heads, v_num_heads, softplus_threshold);
    return core_attn_out;
  }
#endif
  at::Tensor qk_scale_buf = at::empty({2 * batch_size, seq_len, num_heads}, at::kFloat);

  auto launch = [&](auto state_tag) {
    using state_t = decltype(state_tag);
    CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(
        q.scalar_type(), A_log.scalar_type(),
        "fused_sigmoid_gating_delta_rule_update_kernel_impl", [&] {
          fused_sigmoid_gating_delta_rule_update_kernel_impl<scalar_t, param_t, state_t>(
              q.data_ptr<scalar_t>(),
              k.data_ptr<scalar_t>(),
              v.data_ptr<scalar_t>(),
              A_log.data_ptr<param_t>(),
              a.data_ptr<scalar_t>(),
              dt_bias.data_ptr<scalar_t>(),
              b.data_ptr<scalar_t>(),
              initial_state_indices.data_ptr<int32_t>(),
              initial_state_source.data_ptr<state_t>(),
              core_attn_out.data_ptr<scalar_t>(),
              qk_scale_buf.data_ptr<float>(),
              seq_len,
              batch_size,
              num_heads,
              head_dim,
              v_num_heads,
              v_head_dim,
              q_strideB,
              q_strideS,
              q_strideH,
              k_strideB,
              k_strideS,
              k_strideH,
              v_strideB,
              v_strideS,
              v_strideH,
              state_slot_stride,
              use_qk_l2norm_in_kernel,
              softplus_threshold);
        });
  };
  if (initial_state_source.scalar_type() == at::kFloat) {
    launch(float());
  } else if (initial_state_source.scalar_type() == at::kBFloat16) {
    launch(at::BFloat16());
  } else if (initial_state_source.scalar_type() == at::kHalf) {
    launch(at::Half());
  } else {
    TORCH_CHECK(
        false,
        "fused_sigmoid_gating_delta_rule_update_cpu: initial_state dtype must "
        "be float16, bfloat16, or float32");
  }
  return core_attn_out;
}

// Speculative-decode update (multi-token, multi-slot rollback).
// q: [T, HK, EK]  k: [T, HK, EK]  v: [T, HV, EV]
// a: [T, HV]  b: [T, HV]
// initial_state_source: [N_slots, HV, EK, EV] FP16, BF16, or FP32 persisted state
// (updated in place; recurrent arithmetic remains FP32)
// spec_state_indices: [batch, S] INT32 (S = num_spec + 1)
// num_accepted_tokens: [batch] INT32
// cu_seqlens: [batch + 1] INT32
// Returns output: [T, HV, EV]
at::Tensor fused_sigmoid_gating_delta_rule_update_spec_cpu(
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& initial_state_source,
    const at::Tensor& spec_state_indices,
    const at::Tensor& num_accepted_tokens,
    const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel,
    double softplus_beta = 1.0,
    double softplus_threshold = 20.0) {
  CHECK_DIM(3, q);
  CHECK_DIM(3, v);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  int64_t total_tokens = q.size(0);
  int64_t num_heads = q.size(1);
  int64_t head_dim = q.size(2);
  int64_t v_num_heads = v.size(1);
  int64_t v_head_dim = v.size(2);
  CHECK_INPUT_SHAPE_DTYPE<true>(k, {total_tokens, num_heads, head_dim}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(v, {total_tokens, v_num_heads, v_head_dim}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(a, {total_tokens, v_num_heads}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(b, {total_tokens, v_num_heads}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(dt_bias, {v_num_heads}, q.scalar_type());
  CHECK_DIM(1, cu_seqlens);
  int64_t batch_size = cu_seqlens.size(0) - 1;
  CHECK_INPUT_SHAPE_DTYPE<true>(num_accepted_tokens, {batch_size}, at::kInt);
  CHECK_INPUT_SHAPE_DTYPE<true>(cu_seqlens, {batch_size + 1}, at::kInt);
  CHECK_DIM(2, spec_state_indices);
  CHECK_CPU(spec_state_indices);
  TORCH_CHECK(
      spec_state_indices.scalar_type() == at::kInt,
      "spec_state_indices must be an int32 CPU tensor");
  TORCH_CHECK(
      spec_state_indices.size(0) == batch_size,
      "spec_state_indices first dimension must equal batch_size");
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(spec_state_indices);
  const int32_t* cu_seqlens_ptr = cu_seqlens.data_ptr<int32_t>();
  int64_t max_seq_len = 0;
  for (int64_t i = 0; i < batch_size; ++i) {
    int64_t span = static_cast<int64_t>(cu_seqlens_ptr[i + 1]) -
        static_cast<int64_t>(cu_seqlens_ptr[i]);
    TORCH_CHECK(
        span >= 0,
        "cu_seqlens must be non-decreasing at index ",
        i);
    if (span > max_seq_len) {
      max_seq_len = span;
    }
  }
  TORCH_CHECK(
      spec_state_indices.size(1) >= max_seq_len,
      "spec_state_indices second dimension must be at least the longest "
      "cu_seqlens span; got ",
      spec_state_indices.size(1),
      " but required ",
      max_seq_len);
  int64_t spec_stride = spec_state_indices.stride(0);
  CHECK_EQ(v_num_heads % num_heads, 0);
  TORCH_CHECK(A_log.sizes() == at::IntArrayRef({v_num_heads}));
  TORCH_CHECK(
      initial_state_source.scalar_type() == at::kFloat ||
          initial_state_source.scalar_type() == at::kBFloat16 ||
          initial_state_source.scalar_type() == at::kHalf,
      "fused_sigmoid_gating_delta_rule_update_spec_cpu: initial_state dtype "
      "must be float16, bfloat16, or float32");
  TORCH_CHECK(
      initial_state_source.sizes() ==
          at::IntArrayRef(
              {initial_state_source.size(0), v_num_heads, head_dim, v_head_dim}),
      "Input tensor shape mismatch for initial_state_source");
  CHECK_CPU(initial_state_source);
  TORCH_CHECK(
      initial_state_source.stride(-1) == 1 &&
          initial_state_source.stride(-2) == v_head_dim &&
          initial_state_source.stride(-3) == head_dim * v_head_dim,
      "fused_sigmoid_gating_delta_rule_update_spec_cpu: expect "
      "initial_state_source to be contiguous per pool slot.");
  TORCH_CHECK(initial_state_source.size(0) >= batch_size,
      "initial_state_source capacity too small: size(0)=",
      initial_state_source.size(0), ", batch_size=", batch_size);

  int64_t q_strideT = q.stride(0);
  int64_t q_strideH = q.stride(1);
  int64_t k_strideT = k.stride(0);
  int64_t k_strideH = k.stride(1);
  int64_t v_strideT = v.stride(0);
  int64_t v_strideH = v.stride(1);
  int64_t state_slot_stride = initial_state_source.stride(0);

  at::Tensor o = at::empty({total_tokens, v_num_heads, v_head_dim}, q.options());
  at::Tensor qk_scale_buf = at::empty({2, total_tokens, num_heads}, at::kFloat);

  auto launch = [&](auto state_tag) {
    using state_t = decltype(state_tag);
    CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(
        q.scalar_type(), A_log.scalar_type(),
        "fused_sigmoid_gating_delta_rule_update_spec_kernel_impl", [&] {
          fused_sigmoid_gating_delta_rule_update_spec_kernel_impl<
              scalar_t, param_t, state_t>(
              q.data_ptr<scalar_t>(),
              k.data_ptr<scalar_t>(),
              v.data_ptr<scalar_t>(),
              A_log.data_ptr<param_t>(),
              a.data_ptr<scalar_t>(),
              dt_bias.data_ptr<scalar_t>(),
              b.data_ptr<scalar_t>(),
              spec_state_indices.data_ptr<int32_t>(),
              num_accepted_tokens.data_ptr<int32_t>(),
              cu_seqlens.data_ptr<int32_t>(),
              initial_state_source.data_ptr<state_t>(),
              o.data_ptr<scalar_t>(),
              qk_scale_buf.data_ptr<float>(),
              total_tokens,
              batch_size,
              spec_stride,
              num_heads,
              head_dim,
              v_num_heads,
              v_head_dim,
              q_strideT,
              q_strideH,
              k_strideT,
              k_strideH,
              v_strideT,
              v_strideH,
              state_slot_stride,
              use_qk_l2norm_in_kernel,
              softplus_threshold);
        });
  };
  if (initial_state_source.scalar_type() == at::kFloat) {
    launch(float());
  } else if (initial_state_source.scalar_type() == at::kBFloat16) {
    launch(at::BFloat16());
  } else if (initial_state_source.scalar_type() == at::kHalf) {
    launch(at::Half());
  } else {
    TORCH_CHECK(
        false,
        "fused_sigmoid_gating_delta_rule_update_spec_cpu: initial_state "
        "dtype must be float16, bfloat16, or float32");
  }
  return o;
}

// A_log: [num_v_heads]
// a: [batch, num_v_heads]
// b: [batch, num_v_heads]
// dt_bias: [num_v_heads]
// -A_log.float().exp() * F.softplus(a.float() + dt_bias)
std::tuple<at::Tensor, at::Tensor>
fused_gdn_gating_cpu(const at::Tensor& A_log, const at::Tensor& a, const at::Tensor& b, const at::Tensor& dt_bias) {
  CHECK_DIM(1, A_log);
  CHECK_DIM(2, a);
  CHECK_DIM(2, b);
  CHECK_DIM(1, dt_bias);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(a);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(b);
  CHECK_EQ(A_log.size(0), a.size(1));
  CHECK_EQ(A_log.size(0), dt_bias.size(0));
  int batch = a.size(0);
  int num_heads = a.size(1);
  CHECK_EQ(b.size(0), batch);
  CHECK_EQ(b.size(1), num_heads);
  at::Tensor out = at::empty({1, batch, num_heads}, a.options().dtype(at::kFloat));
  at::Tensor beta = at::empty({1, batch, num_heads}, b.options());
  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(a.scalar_type(), A_log.scalar_type(), "fused_gdn_gating_kernel", [&] {
    fused_gdn_gating_kernel_impl<scalar_t>(
        A_log.data_ptr<param_t>(),
        a.data_ptr<scalar_t>(),
        b.data_ptr<scalar_t>(),
        dt_bias.data_ptr<scalar_t>(),
        out.data_ptr<float>(),
        beta.data_ptr<scalar_t>(),
        batch,
        num_heads,
        a.stride(0),
        b.stride(0));
  });
  return std::make_tuple(out, beta);
}

#if defined(__riscv_v)
void zero_state_slots(at::Tensor& state, const at::Tensor& indices) {
  TORCH_CHECK(state.is_cpu() && state.dim() >= 2,
              "riscv_zero_state_slots expects CPU state");
  TORCH_CHECK(indices.is_cpu() && indices.dim() == 1 &&
                  indices.scalar_type() == at::kInt,
              "riscv_zero_state_slots expects CPU int32 slot indices");
  const int64_t slots = state.size(0);
  const int64_t dims = state.dim();
  TORCH_CHECK(state.stride(dims - 1) == 1,
              "riscv_zero_state_slots expects contiguous inner dimensions");
  int64_t inner = state.size(dims - 1);
  for (int64_t i = dims - 2; i >= 1; --i) {
    TORCH_CHECK(state.stride(i) == inner,
                "riscv_zero_state_slots expects contiguous inner dimensions");
    inner *= state.size(i);
  }
  const int64_t elem = state.element_size();
  const int64_t bytes = inner * elem;
  const int64_t slot_stride = state.stride(0) * elem;
  auto* base = static_cast<char*>(state.mutable_data_ptr());
  const auto* slot_ptr = indices.const_data_ptr<int32_t>();
  for (int64_t i = 0; i < indices.numel(); ++i) {
    const int64_t slot = slot_ptr[i];
    TORCH_CHECK(slot >= 0 && slot < slots,
                "riscv_zero_state_slots slot out of range");
    std::memset(base + slot * slot_stride, 0, static_cast<size_t>(bytes));
  }
}

TORCH_LIBRARY_FRAGMENT(_C, rvv_gdn_single_decode_ops) {
  rvv_gdn_single_decode_ops.def(
      "riscv_gdn_single_decode(Tensor qkv, Tensor a, Tensor b, Tensor conv_weight, "
      "Tensor(a!) conv_state, Tensor(b!) ssm_state, Tensor slots, Tensor starts, "
      "Tensor A_log, Tensor dt_bias, Tensor(c!) out) -> bool");
  rvv_gdn_single_decode_ops.def(
      "riscv_gdn_single_decode.gated(Tensor qkv, Tensor a, Tensor b, "
      "Tensor conv_weight, Tensor(a!) conv_state, Tensor(b!) ssm_state, "
      "Tensor slots, Tensor starts, Tensor A_log, Tensor dt_bias, Tensor(c!) out, "
      "Tensor? z, Tensor? norm_weight, float epsilon, int activation) -> bool");
  rvv_gdn_single_decode_ops.impl("riscv_gdn_single_decode", c10::DispatchKey::CPU,
                                 &rvv_gdn_single_decode);
  rvv_gdn_single_decode_ops.impl("riscv_gdn_single_decode.gated",
                                 c10::DispatchKey::CPU, &rvv_gdn_single_decode_gated);
#if defined(__riscv_zvfbfwma)
  rvv_gdn_single_decode_ops.def(
      "riscv_gdn_single_decode.projected(Tensor qkv, Tensor a, Tensor b, "
      "Tensor conv_weight, Tensor(a!) conv_state, Tensor(b!) ssm_state, "
      "Tensor slots, Tensor starts, Tensor A_log, Tensor dt_bias, Tensor(c!) out, "
      "Tensor? z, Tensor? norm_weight, float epsilon, int activation, "
      "Tensor projection_weight) -> bool");
  rvv_gdn_single_decode_ops.impl("riscv_gdn_single_decode.projected",
                                 c10::DispatchKey::CPU,
                                 &rvv_gdn_single_decode_projected);
  rvv_gdn_single_decode_ops.def(
      "riscv_gdn_single_decode.layer(Tensor hidden, Tensor qkvz_weight, "
      "Tensor ba_weight, Tensor conv_weight, Tensor(a!) conv_state, "
      "Tensor(b!) ssm_state, Tensor slots, Tensor starts, Tensor A_log, "
      "Tensor dt_bias, Tensor(c!) out, Tensor norm_weight, float epsilon, "
      "int activation, Tensor projection_weight) -> bool");
  rvv_gdn_single_decode_ops.impl("riscv_gdn_single_decode.layer",
                                 c10::DispatchKey::CPU, &rvv_gdn_single_decode_layer);
  rvv_gdn_single_decode_ops.def(
      "try_rvv_gdn_decode_layer(Tensor hidden, Tensor qkvz_weight, "
      "Tensor ba_weight, Tensor conv_weight, Tensor(a!) conv_cache, "
      "Tensor(b!) ssm_state, Tensor slots, Tensor starts, Tensor A_log, "
      "Tensor dt_bias, Tensor norm_weight, float epsilon, int activation, "
      "Tensor projection_weight, bool conv_dim_first) -> Tensor?");
  rvv_gdn_single_decode_ops.impl("try_rvv_gdn_decode_layer", c10::DispatchKey::CPU,
                                 &try_rvv_gdn_decode_layer);
#endif
  rvv_gdn_single_decode_ops.def(
      "riscv_zero_state_slots(Tensor(a!) state, Tensor indices) -> ()");
  rvv_gdn_single_decode_ops.impl("riscv_zero_state_slots",
                                 c10::DispatchKey::CPU, &zero_state_slots);
}
#endif
