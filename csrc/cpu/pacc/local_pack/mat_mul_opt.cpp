// SPDX-License-Identifier: Apache-2.0
// Ported from kimi-2.6-new ggml/src/ggml-cpu/pacc_v0.
// PACC 本地 pack GEMM 优化内核。
// 分发、优化项、精度与刻意不做的部分见 mat_mul_opt.h 开头。
#include "mat_mul_opt.h"

#include <string.h>

#include <riscv_vector.h>

#include "ggml_compat.h"

#include "mat_mul_base.h"

// 必须与 mat_mul_base.cpp 的常量一致
#define PACC_OPT_KTILES_F32  32
#define PACC_OPT_KTILES_BF16 32
#define PACC_OPT_KTILES_F16  8

static inline size_t pacc_opt_kstep(size_t K, size_t tiles) {
    const size_t s = (K + tiles - 1) / tiles;
    return s ? s : 1;
}

static inline int64_t pacc_opt_step(int64_t j, int64_t j1, int64_t kn) {
    const int64_t tile_end = ((j >> 6) + 1) << 6;
    const int64_t end = tile_end < j1 ? tile_end : j1;
    return MIN(end - j, kn);
}

static inline float pacc_opt_load_f16(const int8_t * p) {
    uint16_t h;
    memcpy(&h, p, sizeof(h));
    _Float16 x;
    memcpy(&x, &h, sizeof(x));
    return (float) x;
}

// ---------------------------------------------------------------------------
// 浮点 RM=2：两行共享 B load，K 分块与 base 相同
// ---------------------------------------------------------------------------
struct PaccOptF32 {
    using Scalar = float;
    using BVec   = vfloat32m4_t;
    static inline int64_t kn() { return (int64_t) __riscv_vlenb(); }
    static inline size_t kstep(size_t K) { return pacc_opt_kstep(K, PACC_OPT_KTILES_F32); }
    static inline BVec load(const Scalar * p, int64_t n) { return __riscv_vle32_v_f32m4(p, n); }
    static inline vfloat32m4_t macc(vfloat32m4_t acc, const Scalar * a, size_t k, BVec b, int64_t n) {
        return __riscv_vfmacc_vf_f32m4(acc, a[k], b, n);
    }
};

struct PaccOptBF16 {
    using Scalar = __bf16;
    using BVec   = vbfloat16m2_t;
    static inline int64_t kn() { return (int64_t) __riscv_vlenb(); }
    static inline size_t kstep(size_t K) { return pacc_opt_kstep(K, PACC_OPT_KTILES_BF16); }
    static inline BVec load(const Scalar * p, int64_t n) { return __riscv_vle16_v_bf16m2(p, n); }
    static inline vfloat32m4_t macc(vfloat32m4_t acc, const Scalar * a, size_t k, BVec b, int64_t n) {
        return __riscv_vfwmaccbf16_vf_f32m4(acc, a[k], b, n);
    }
};

struct PaccOptF16 {
    using Scalar = _Float16;
    using BVec   = vfloat16m2_t;
    static inline int64_t kn() { return (int64_t) __riscv_vlenb(); }
    static inline size_t kstep(size_t K) { return pacc_opt_kstep(K, PACC_OPT_KTILES_F16); }
    static inline BVec load(const Scalar * p, int64_t n) { return __riscv_vle16_v_f16m2(p, n); }
    static inline vfloat32m4_t macc(vfloat32m4_t acc, const Scalar * a, size_t k, BVec b, int64_t n) {
        return __riscv_vfwmacc_vf_f32m4(acc, a[k], b, n);
    }
};

template <typename OPS>
static void pacc_opt_float_row2(size_t K, int64_t j0, int64_t j1,
                                const void * a0_v, const void * a1_v,
                                float * c0, float * c1, const void * B) {
    const typename OPS::Scalar * a0 = (const typename OPS::Scalar *) a0_v;
    const typename OPS::Scalar * a1 = (const typename OPS::Scalar *) a1_v;
    const int64_t kn = OPS::kn();
    const size_t k_step = OPS::kstep(K);
    const typename OPS::Scalar * b_base = (const typename OPS::Scalar *) B;

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, kn);
        const typename OPS::Scalar * b = b_base + (size_t) (j >> 6) * 64 * K + (j & 63);

        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);

        for (size_t k0 = 0; k0 < K; ) {
            const size_t k1 = MIN(K, k0 + k_step);
            vfloat32m4_t tmp0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            vfloat32m4_t tmp1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            for (size_t k = k0; k < k1; k++) {
                typename OPS::BVec vb = OPS::load(b + k * 64, vlen);
                tmp0 = OPS::macc(tmp0, a0, k, vb, vlen);
                tmp1 = OPS::macc(tmp1, a1, k, vb, vlen);
            }
            acc0 = __riscv_vfadd_vv_f32m4(acc0, tmp0, vlen);
            acc1 = __riscv_vfadd_vv_f32m4(acc1, tmp1, vlen);
            k0 = k1;
        }

        __riscv_vse32_v_f32m4(c0 + j, acc0, vlen);
        __riscv_vse32_v_f32m4(c1 + j, acc1, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// Q4_0 RM=2：16 列/步，i32 整数和（与 base 的 64 列版本同语义）
// ---------------------------------------------------------------------------
static void pacc_opt_q4_row2(size_t K, int64_t j0, int64_t j1,
                             const void * a0_v, const void * a1_v,
                             float * c0, float * c1, const void * Bv) {
    const int8_t * a0 = (const int8_t *) a0_v;
    const int8_t * a1 = (const int8_t *) a1_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 1152;
    const int64_t kn = (int64_t) __riscv_vlenb();

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, kn);
        const int64_t ncol = j & 63;
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const uint8_t *  vp = tile + cb * 1152 + ncol;
            const _Float16 * sp = (const _Float16 *) (tile + cb * 1152 + 1024) + ncol;
            const int8_t *   q0 = a0 + cb * 34 + 2;
            const int8_t *   q1 = a1 + cb * 34 + 2;
            const vfloat32m4_t d4 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(sp, vlen), vlen);

            vint32m4_t s00 = __riscv_vmv_v_x_i32m4(0, vlen);
            vint32m4_t s10 = __riscv_vmv_v_x_i32m4(0, vlen);
            vint32m4_t s01 = __riscv_vmv_v_x_i32m4(0, vlen);
            vint32m4_t s11 = __riscv_vmv_v_x_i32m4(0, vlen);

            for (size_t jj = 0; jj < 16; jj++) {
                const vuint8m1_t raw = __riscv_vle8_v_u8m1(vp + jj * 64, vlen);
                const vint8m1_t lo = __riscv_vreinterpret_v_u8m1_i8m1(
                    __riscv_vsub_vx_u8m1(__riscv_vand_vx_u8m1(raw, 0x0F, vlen), 8, vlen));
                const vint8m1_t hi = __riscv_vreinterpret_v_u8m1_i8m1(
                    __riscv_vsub_vx_u8m1(__riscv_vsrl_vx_u8m1(raw, 4, vlen), 8, vlen));
                const vint16m2_t lo16 = __riscv_vsext_vf2_i16m2(lo, vlen);
                const vint16m2_t hi16 = __riscv_vsext_vf2_i16m2(hi, vlen);

                s00 = __riscv_vwmacc_vx_i32m4(s00, q0[2 * jj],     lo16, vlen);
                s10 = __riscv_vwmacc_vx_i32m4(s10, q0[2 * jj + 1], hi16, vlen);
                s01 = __riscv_vwmacc_vx_i32m4(s01, q1[2 * jj],     lo16, vlen);
                s11 = __riscv_vwmacc_vx_i32m4(s11, q1[2 * jj + 1], hi16, vlen);
            }

            {
                const vint32m4_t si = __riscv_vadd_vv_i32m4(s00, s10, vlen);
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a0 + cb * 34), vlen);
                acc0 = __riscv_vfmacc_vv_f32m4(acc0, __riscv_vfcvt_f_x_v_f32m4(si, vlen), d, vlen);
            }
            {
                const vint32m4_t si = __riscv_vadd_vv_i32m4(s01, s11, vlen);
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a1 + cb * 34), vlen);
                acc1 = __riscv_vfmacc_vv_f32m4(acc1, __riscv_vfcvt_f_x_v_f32m4(si, vlen), d, vlen);
            }
        }

        __riscv_vse32_v_f32m4(c0 + j, acc0, vlen);
        __riscv_vse32_v_f32m4(c1 + j, acc1, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// Q8_0 RM=2：16 列/步，i32 整数和
// ---------------------------------------------------------------------------
static void pacc_opt_q8_row2(size_t K, int64_t j0, int64_t j1,
                             const void * a0_v, const void * a1_v,
                             float * c0, float * c1, const void * Bv) {
    const int8_t * a0 = (const int8_t *) a0_v;
    const int8_t * a1 = (const int8_t *) a1_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 2176;
    const int64_t kn = (int64_t) __riscv_vlenb();

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, kn);
        const int64_t ncol = j & 63;
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const int8_t *   vb = (const int8_t *) (tile + cb * 2176 + ncol);
            const _Float16 * sp = (const _Float16 *) (tile + cb * 2176 + 2048) + ncol;
            const int8_t *   q0 = a0 + cb * 34 + 2;
            const int8_t *   q1 = a1 + cb * 34 + 2;
            const vfloat32m4_t d4 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(sp, vlen), vlen);

            vint32m4_t s0 = __riscv_vmv_v_x_i32m4(0, vlen);
            vint32m4_t s1 = __riscv_vmv_v_x_i32m4(0, vlen);

            for (size_t k = 0; k < 32; k++) {
                const vint16m2_t w16 = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(vb + k * 64, vlen), vlen);
                s0 = __riscv_vwmacc_vx_i32m4(s0, (int16_t) q0[k], w16, vlen);
                s1 = __riscv_vwmacc_vx_i32m4(s1, (int16_t) q1[k], w16, vlen);
            }

            {
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a0 + cb * 34), vlen);
                acc0 = __riscv_vfmacc_vv_f32m4(acc0, __riscv_vfcvt_f_x_v_f32m4(s0, vlen), d, vlen);
            }
            {
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a1 + cb * 34), vlen);
                acc1 = __riscv_vfmacc_vv_f32m4(acc1, __riscv_vfcvt_f_x_v_f32m4(s1, vlen), d, vlen);
            }
        }

        __riscv_vse32_v_f32m4(c0 + j, acc0, vlen);
        __riscv_vse32_v_f32m4(c1 + j, acc1, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// Q4 M=1：整 64 列 tile，i16 双链 + 块级标量修正
//   sum((q-8)*a) = sum(q*a) - 8*sum(a)，省掉每轮的 vsub；
//   最后按 base 的 sumi*(d4*d8) 顺序累加，保持逐位一致。
// ---------------------------------------------------------------------------
static void pacc_opt_q4_row1_m8b(size_t K, int64_t j0, int64_t j1,
                                 const void * a_v, float * c, const void * Bv) {
    const int8_t * a = (const int8_t *) a_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 1152;

    for (int64_t j = j0; j < j1; j += 64) {
        const uint8_t * b_tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m8_t acc_l = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        vfloat32m8_t acc_h = __riscv_vfmv_v_f_f32m8(0.0f, 32);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const uint8_t * tile = b_tile + cb * 1152;
            const int8_t * a8 = a + cb * 34 + 2;
            const float dy = pacc_opt_load_f16(a + cb * 34);

            const vint16m1_t asum = __riscv_vwredsum_vs_i8m2_i16m1(
                __riscv_vle8_v_i8m2(a8, 32), __riscv_vmv_v_x_i16m1(0, 1), 32);
            const vfloat32m8_t corr = __riscv_vfmv_v_f_f32m8(
                8.0f * (float) __riscv_vmv_x_s_i16m1_i16(asum), 32);

            vint16m8_t a0 = __riscv_vmv_v_x_i16m8(0, 64);
            vint16m8_t a1 = __riscv_vmv_v_x_i16m8(0, 64);
            for (size_t cc = 0; cc < 16; cc += 2) {
                {
                    const vuint8m4_t raw = __riscv_vle8_v_u8m4(tile + cc * 64, 64);
                    const vint8m4_t lo = __riscv_vreinterpret_v_u8m4_i8m4(
                        __riscv_vand_vx_u8m4(raw, 0x0F, 64));
                    const vint8m4_t hi = __riscv_vreinterpret_v_u8m4_i8m4(
                        __riscv_vsrl_vx_u8m4(raw, 4, 64));
                    a0 = __riscv_vwmacc_vx_i16m8(a0, a8[2 * cc],     lo, 64);
                    a0 = __riscv_vwmacc_vx_i16m8(a0, a8[2 * cc + 1], hi, 64);
                }
                {
                    const vuint8m4_t raw = __riscv_vle8_v_u8m4(tile + (cc + 1) * 64, 64);
                    const vint8m4_t lo = __riscv_vreinterpret_v_u8m4_i8m4(
                        __riscv_vand_vx_u8m4(raw, 0x0F, 64));
                    const vint8m4_t hi = __riscv_vreinterpret_v_u8m4_i8m4(
                        __riscv_vsrl_vx_u8m4(raw, 4, 64));
                    a1 = __riscv_vwmacc_vx_i16m8(a1, a8[2 * cc + 2], lo, 64);
                    a1 = __riscv_vwmacc_vx_i16m8(a1, a8[2 * cc + 3], hi, 64);
                }
            }

            {
                const vfloat32m8_t f0 = __riscv_vfwcvt_f_x_v_f32m8(
                    __riscv_vlmul_trunc_v_i16m8_i16m4(a0), 32);
                const vfloat32m8_t f1 = __riscv_vfwcvt_f_x_v_f32m8(
                    __riscv_vlmul_trunc_v_i16m8_i16m4(a1), 32);
                const vfloat32m8_t sumi = __riscv_vfsub_vv_f32m8(
                    __riscv_vfadd_vv_f32m8(f0, f1, 32), corr, 32);
                const vfloat32m8_t dw = __riscv_vfwcvt_f_f_v_f32m8(
                    __riscv_vle16_v_f16m4((const _Float16 *) (tile + 1024), 32), 32);
                const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(dw, dy, 32);
                acc_l = __riscv_vfmacc_vv_f32m8(acc_l, sumi, d, 32);
            }
            {
                const vint16m4_t h0 = __riscv_vlmul_trunc_v_i16m8_i16m4(
                    __riscv_vslidedown_vx_i16m8(a0, 32, 64));
                const vint16m4_t h1 = __riscv_vlmul_trunc_v_i16m8_i16m4(
                    __riscv_vslidedown_vx_i16m8(a1, 32, 64));
                const vfloat32m8_t f0 = __riscv_vfwcvt_f_x_v_f32m8(h0, 32);
                const vfloat32m8_t f1 = __riscv_vfwcvt_f_x_v_f32m8(h1, 32);
                const vfloat32m8_t sumi = __riscv_vfsub_vv_f32m8(
                    __riscv_vfadd_vv_f32m8(f0, f1, 32), corr, 32);
                const vfloat32m8_t dw = __riscv_vfwcvt_f_f_v_f32m8(
                    __riscv_vle16_v_f16m4((const _Float16 *) (tile + 1024 + 64), 32), 32);
                const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(dw, dy, 32);
                acc_h = __riscv_vfmacc_vv_f32m8(acc_h, sumi, d, 32);
            }
        }

        __riscv_vse32_v_f32m8(c + j,      acc_l, 32);
        __riscv_vse32_v_f32m8(c + j + 32, acc_h, 32);
    }
}

// ---------------------------------------------------------------------------
// Q4 M=1：32 列/步（u8m2），用于非 64 对齐的 chunk/尾块
// ---------------------------------------------------------------------------
static void pacc_opt_q4_row1_32(size_t K, int64_t j0, int64_t j1,
                                const void * a_v, float * c, const void * Bv) {
    const int8_t * a = (const int8_t *) a_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 1152;
    const int64_t kn = 32;

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, kn);
        const int64_t ncol = j & 63;
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vlen);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const uint8_t *  vp = tile + cb * 1152 + ncol;
            const _Float16 * sp = (const _Float16 *) (tile + cb * 1152 + 1024) + ncol;
            const int8_t *   q  = a + cb * 34 + 2;
            const vfloat32m8_t d4 = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(sp, vlen), vlen);

            vint16m4_t s0 = __riscv_vmv_v_x_i16m4(0, vlen);
            vint16m4_t s1 = __riscv_vmv_v_x_i16m4(0, vlen);

            for (size_t jj = 0; jj < 16; jj++) {
                const vuint8m2_t raw = __riscv_vle8_v_u8m2(vp + jj * 64, vlen);
                const vint8m2_t lo = __riscv_vreinterpret_v_u8m2_i8m2(
                    __riscv_vsub_vx_u8m2(__riscv_vand_vx_u8m2(raw, 0x0F, vlen), 8, vlen));
                const vint8m2_t hi = __riscv_vreinterpret_v_u8m2_i8m2(
                    __riscv_vsub_vx_u8m2(__riscv_vsrl_vx_u8m2(raw, 4, vlen), 8, vlen));
                s0 = __riscv_vwmacc_vx_i16m4(s0, q[2 * jj],     lo, vlen);
                s1 = __riscv_vwmacc_vx_i16m4(s1, q[2 * jj + 1], hi, vlen);
            }

            const vfloat32m8_t si = __riscv_vfadd_vv_f32m8(
                __riscv_vfwcvt_f_x_v_f32m8(s0, vlen), __riscv_vfwcvt_f_x_v_f32m8(s1, vlen), vlen);
            const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(d4, pacc_opt_load_f16(a + cb * 34), vlen);
            acc = __riscv_vfmacc_vv_f32m8(acc, si, d, vlen);
        }

        __riscv_vse32_v_f32m8(c + j, acc, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// Q8 M=1：整 64 列 tile，i32 双半区。每个 k 块的两半消费同一条 64B
// cacheline，避免整 K 两趟重读；按 base 的 sumi*(d4*d8) 顺序累加。
// ---------------------------------------------------------------------------
void pacc_opt_q8_row1_64(size_t K, int64_t j0, int64_t j1,
                         const void * a_v, float * c, const void * Bv) {
    const int8_t * a = (const int8_t *) a_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 2176;

    for (int64_t j = j0; j < j1; j += 64) {
        const uint8_t * b_tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m8_t acc_l = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        vfloat32m8_t acc_h = __riscv_vfmv_v_f_f32m8(0.0f, 32);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const uint8_t * tile = b_tile + cb * 2176;
            const int8_t * a8 = a + cb * 34 + 2;
            const float dy = pacc_opt_load_f16(a + cb * 34);

            {
                vint32m8_t s = __riscv_vmv_v_x_i32m8(0, 32);
                for (size_t k = 0; k < 32; k++) {
                    const vint8m2_t w = __riscv_vle8_v_i8m2((const int8_t *) (tile + k * 64), 32);
                    s = __riscv_vwmacc_vx_i32m8(s, (int16_t) a8[k], __riscv_vsext_vf2_i16m4(w, 32), 32);
                }
                const vfloat32m8_t d4 = __riscv_vfwcvt_f_f_v_f32m8(
                    __riscv_vle16_v_f16m4((const _Float16 *) (tile + 2048), 32), 32);
                const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(d4, dy, 32);
                acc_l = __riscv_vfmacc_vv_f32m8(acc_l, __riscv_vfcvt_f_x_v_f32m8(s, 32), d, 32);
            }
            {
                vint32m8_t s = __riscv_vmv_v_x_i32m8(0, 32);
                for (size_t k = 0; k < 32; k++) {
                    const vint8m2_t w = __riscv_vle8_v_i8m2((const int8_t *) (tile + 32 + k * 64), 32);
                    s = __riscv_vwmacc_vx_i32m8(s, (int16_t) a8[k], __riscv_vsext_vf2_i16m4(w, 32), 32);
                }
                const vfloat32m8_t d4 = __riscv_vfwcvt_f_f_v_f32m8(
                    __riscv_vle16_v_f16m4((const _Float16 *) (tile + 2048 + 64), 32), 32);
                const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(d4, dy, 32);
                acc_h = __riscv_vfmacc_vv_f32m8(acc_h, __riscv_vfcvt_f_x_v_f32m8(s, 32), d, 32);
            }
        }

        __riscv_vse32_v_f32m8(c + j,      acc_l, 32);
        __riscv_vse32_v_f32m8(c + j + 32, acc_h, 32);
    }
}

// Q8 M=1 整 64 列 tile，K 块两两并行：两条独立的 vwmacc 链交替执行，
// 隐藏跨块累加依赖；每个输出列的累加顺序与 pacc_opt_q8_row1_64 相同。
void pacc_opt_q8_row1_64_ilp2(size_t K, int64_t j0, int64_t j1,
                              const void * a_v, float * c, const void * Bv) {
    const int8_t * a = (const int8_t *) a_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 2176;
    const size_t nb = K / 32;

    for (int64_t j = j0; j < j1; j += 64) {
        const uint8_t * b_tile = B + (size_t) (j >> 6) * tile_bytes;

        for (size_t half = 0; half < 2; half++) {
            const size_t hoff = half * 32;
            vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, 32);

            for (size_t cb = 0; cb < nb; cb += 2) {
                const size_t cb1 = cb + 1 < nb ? cb + 1 : cb;
                const uint8_t * t0 = b_tile + cb * 2176;
                const uint8_t * t1 = b_tile + cb1 * 2176;
                const int8_t * a0 = a + cb * 34 + 2;
                const int8_t * a1 = a + cb1 * 34 + 2;
                const float dy0 = pacc_opt_load_f16(a + cb * 34);
                const float dy1 = pacc_opt_load_f16(a + cb1 * 34);

                vint32m8_t s0 = __riscv_vmv_v_x_i32m8(0, 32);
                vint32m8_t s1 = __riscv_vmv_v_x_i32m8(0, 32);
                for (size_t k = 0; k < 32; k++) {
                    const vint8m2_t w0 = __riscv_vle8_v_i8m2((const int8_t *) (t0 + hoff + k * 64), 32);
                    s0 = __riscv_vwmacc_vx_i32m8(s0, (int16_t) a0[k], __riscv_vsext_vf2_i16m4(w0, 32), 32);
                    const vint8m2_t w1 = __riscv_vle8_v_i8m2((const int8_t *) (t1 + hoff + k * 64), 32);
                    s1 = __riscv_vwmacc_vx_i32m8(s1, (int16_t) a1[k], __riscv_vsext_vf2_i16m4(w1, 32), 32);
                }

                const vfloat32m8_t d4_0 = __riscv_vfwcvt_f_f_v_f32m8(
                    __riscv_vle16_v_f16m4((const _Float16 *) (t0 + 2048 + hoff), 32), 32);
                const vfloat32m8_t d0 = __riscv_vfmul_vf_f32m8(d4_0, dy0, 32);
                acc = __riscv_vfmacc_vv_f32m8(acc, __riscv_vfcvt_f_x_v_f32m8(s0, 32), d0, 32);

                if (cb1 != cb) {
                    const vfloat32m8_t d4_1 = __riscv_vfwcvt_f_f_v_f32m8(
                        __riscv_vle16_v_f16m4((const _Float16 *) (t1 + 2048 + hoff), 32), 32);
                    const vfloat32m8_t d1 = __riscv_vfmul_vf_f32m8(d4_1, dy1, 32);
                    acc = __riscv_vfmacc_vv_f32m8(acc, __riscv_vfcvt_f_x_v_f32m8(s1, 32), d1, 32);
                }
            }

            __riscv_vse32_v_f32m8(c + j + hoff, acc, 32);
        }
    }
}

// Q8 M=1 partial over K blocks [kb0, kb1) for one 64-column tile.
void pacc_opt_q8_row1_64_partial(size_t K, size_t kb0, size_t kb1,
                                 const void * a_v, float * c, const void * b_tile_v) {
    GGML_UNUSED(K);
    const int8_t * a = (const int8_t *) a_v;
    const uint8_t * b_tile = (const uint8_t *) b_tile_v;

    vfloat32m8_t acc_l = __riscv_vfmv_v_f_f32m8(0.0f, 32);
    vfloat32m8_t acc_h = __riscv_vfmv_v_f_f32m8(0.0f, 32);

    for (size_t cb = kb0; cb < kb1; cb++) {
        const uint8_t * tile = b_tile + cb * 2176;
        const int8_t * a8 = a + cb * 34 + 2;
        const float dy = pacc_opt_load_f16(a + cb * 34);

        {
            vint32m8_t s = __riscv_vmv_v_x_i32m8(0, 32);
            for (size_t k = 0; k < 32; k++) {
                const vint8m2_t w = __riscv_vle8_v_i8m2((const int8_t *) (tile + k * 64), 32);
                s = __riscv_vwmacc_vx_i32m8(s, (int16_t) a8[k], __riscv_vsext_vf2_i16m4(w, 32), 32);
            }
            const vfloat32m8_t d4 = __riscv_vfwcvt_f_f_v_f32m8(
                __riscv_vle16_v_f16m4((const _Float16 *) (tile + 2048), 32), 32);
            const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(d4, dy, 32);
            acc_l = __riscv_vfmacc_vv_f32m8(acc_l, __riscv_vfcvt_f_x_v_f32m8(s, 32), d, 32);
        }
        {
            vint32m8_t s = __riscv_vmv_v_x_i32m8(0, 32);
            for (size_t k = 0; k < 32; k++) {
                const vint8m2_t w = __riscv_vle8_v_i8m2((const int8_t *) (tile + 32 + k * 64), 32);
                s = __riscv_vwmacc_vx_i32m8(s, (int16_t) a8[k], __riscv_vsext_vf2_i16m4(w, 32), 32);
            }
            const vfloat32m8_t d4 = __riscv_vfwcvt_f_f_v_f32m8(
                __riscv_vle16_v_f16m4((const _Float16 *) (tile + 2048 + 64), 32), 32);
            const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(d4, dy, 32);
            acc_h = __riscv_vfmacc_vv_f32m8(acc_h, __riscv_vfcvt_f_x_v_f32m8(s, 32), d, 32);
        }
    }

    __riscv_vse32_v_f32m8(c,      acc_l, 32);
    __riscv_vse32_v_f32m8(c + 32, acc_h, 32);
}

// Q8 M=1：32 列/步，用于非 64 对齐的 chunk/尾块
static void pacc_opt_q8_row1_32(size_t K, int64_t j0, int64_t j1,
                                const void * a_v, float * c, const void * Bv) {
    const int8_t * a = (const int8_t *) a_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 2176;

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, 32);
        const int64_t ncol = j & 63;
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vlen);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const int8_t *   vb = (const int8_t *) (tile + cb * 2176 + ncol);
            const _Float16 * sp = (const _Float16 *) (tile + cb * 2176 + 2048) + ncol;
            const int8_t *   q  = a + cb * 34 + 2;
            const vfloat32m8_t d4 = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(sp, vlen), vlen);

            vint32m8_t s = __riscv_vmv_v_x_i32m8(0, vlen);
            for (size_t k = 0; k < 32; k++) {
                const vint8m2_t w = __riscv_vle8_v_i8m2(vb + k * 64, vlen);
                s = __riscv_vwmacc_vx_i32m8(s, (int16_t) q[k], __riscv_vsext_vf2_i16m4(w, vlen), vlen);
            }

            const vfloat32m8_t d = __riscv_vfmul_vf_f32m8(d4, pacc_opt_load_f16(a + cb * 34), vlen);
            acc = __riscv_vfmacc_vv_f32m8(acc, __riscv_vfcvt_f_x_v_f32m8(s, vlen), d, vlen);
        }

        __riscv_vse32_v_f32m8(c + j, acc, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// RM=3：3 行共享 B load
// ---------------------------------------------------------------------------
template <typename OPS>
static void pacc_opt_float_row3(size_t K, int64_t j0, int64_t j1,
                                const void * a0_v, const void * a1_v, const void * a2_v,
                                float * c0, float * c1, float * c2, const void * B) {
    const typename OPS::Scalar * a0 = (const typename OPS::Scalar *) a0_v;
    const typename OPS::Scalar * a1 = (const typename OPS::Scalar *) a1_v;
    const typename OPS::Scalar * a2 = (const typename OPS::Scalar *) a2_v;
    const int64_t kn = OPS::kn();
    const size_t k_step = OPS::kstep(K);
    const typename OPS::Scalar * b_base = (const typename OPS::Scalar *) B;

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, kn);
        const typename OPS::Scalar * b = b_base + (size_t) (j >> 6) * 64 * K + (j & 63);

        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc2 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);

        for (size_t k0 = 0; k0 < K; ) {
            const size_t k1 = MIN(K, k0 + k_step);
            vfloat32m4_t tmp0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            vfloat32m4_t tmp1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            vfloat32m4_t tmp2 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            for (size_t k = k0; k < k1; k++) {
                typename OPS::BVec vb = OPS::load(b + k * 64, vlen);
                tmp0 = OPS::macc(tmp0, a0, k, vb, vlen);
                tmp1 = OPS::macc(tmp1, a1, k, vb, vlen);
                tmp2 = OPS::macc(tmp2, a2, k, vb, vlen);
            }
            acc0 = __riscv_vfadd_vv_f32m4(acc0, tmp0, vlen);
            acc1 = __riscv_vfadd_vv_f32m4(acc1, tmp1, vlen);
            acc2 = __riscv_vfadd_vv_f32m4(acc2, tmp2, vlen);
            k0 = k1;
        }

        __riscv_vse32_v_f32m4(c0 + j, acc0, vlen);
        __riscv_vse32_v_f32m4(c1 + j, acc1, vlen);
        __riscv_vse32_v_f32m4(c2 + j, acc2, vlen);
        j += vlen;
    }
}

static void pacc_opt_q4_row3(size_t K, int64_t j0, int64_t j1,
                             const void * a0_v, const void * a1_v, const void * a2_v,
                             float * c0, float * c1, float * c2, const void * Bv) {
    const int8_t * a0 = (const int8_t *) a0_v;
    const int8_t * a1 = (const int8_t *) a1_v;
    const int8_t * a2 = (const int8_t *) a2_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 1152;
    const int64_t kn = (int64_t) __riscv_vlenb();

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, kn);
        const int64_t ncol = j & 63;
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc2 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const uint8_t *  vp = tile + cb * 1152 + ncol;
            const _Float16 * sp = (const _Float16 *) (tile + cb * 1152 + 1024) + ncol;
            const int8_t *   q0 = a0 + cb * 34 + 2;
            const int8_t *   q1 = a1 + cb * 34 + 2;
            const int8_t *   q2 = a2 + cb * 34 + 2;
            const vfloat32m4_t d4 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(sp, vlen), vlen);

            vint16m2_t s00 = __riscv_vmv_v_x_i16m2(0, vlen), s10 = s00;
            vint16m2_t s01 = s00, s11 = s00;
            vint16m2_t s02 = s00, s12 = s00;

            for (size_t jj = 0; jj < 16; jj++) {
                const vuint8m1_t raw = __riscv_vle8_v_u8m1(vp + jj * 64, vlen);
                const vint8m1_t lo = __riscv_vreinterpret_v_u8m1_i8m1(
                    __riscv_vsub_vx_u8m1(__riscv_vand_vx_u8m1(raw, 0x0F, vlen), 8, vlen));
                const vint8m1_t hi = __riscv_vreinterpret_v_u8m1_i8m1(
                    __riscv_vsub_vx_u8m1(__riscv_vsrl_vx_u8m1(raw, 4, vlen), 8, vlen));
                s00 = __riscv_vwmacc_vx_i16m2(s00, q0[2 * jj],     lo, vlen);
                s10 = __riscv_vwmacc_vx_i16m2(s10, q0[2 * jj + 1], hi, vlen);
                s01 = __riscv_vwmacc_vx_i16m2(s01, q1[2 * jj],     lo, vlen);
                s11 = __riscv_vwmacc_vx_i16m2(s11, q1[2 * jj + 1], hi, vlen);
                s02 = __riscv_vwmacc_vx_i16m2(s02, q2[2 * jj],     lo, vlen);
                s12 = __riscv_vwmacc_vx_i16m2(s12, q2[2 * jj + 1], hi, vlen);
            }

            {
                const vfloat32m4_t si = __riscv_vfadd_vv_f32m4(
                    __riscv_vfwcvt_f_x_v_f32m4(s00, vlen), __riscv_vfwcvt_f_x_v_f32m4(s10, vlen), vlen);
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a0 + cb * 34), vlen);
                acc0 = __riscv_vfmacc_vv_f32m4(acc0, si, d, vlen);
            }
            {
                const vfloat32m4_t si = __riscv_vfadd_vv_f32m4(
                    __riscv_vfwcvt_f_x_v_f32m4(s01, vlen), __riscv_vfwcvt_f_x_v_f32m4(s11, vlen), vlen);
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a1 + cb * 34), vlen);
                acc1 = __riscv_vfmacc_vv_f32m4(acc1, si, d, vlen);
            }
            {
                const vfloat32m4_t si = __riscv_vfadd_vv_f32m4(
                    __riscv_vfwcvt_f_x_v_f32m4(s02, vlen), __riscv_vfwcvt_f_x_v_f32m4(s12, vlen), vlen);
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a2 + cb * 34), vlen);
                acc2 = __riscv_vfmacc_vv_f32m4(acc2, si, d, vlen);
            }
        }

        __riscv_vse32_v_f32m4(c0 + j, acc0, vlen);
        __riscv_vse32_v_f32m4(c1 + j, acc1, vlen);
        __riscv_vse32_v_f32m4(c2 + j, acc2, vlen);
        j += vlen;
    }
}

static void pacc_opt_q8_row3(size_t K, int64_t j0, int64_t j1,
                             const void * a0_v, const void * a1_v, const void * a2_v,
                             float * c0, float * c1, float * c2, const void * Bv) {
    const int8_t * a0 = (const int8_t *) a0_v;
    const int8_t * a1 = (const int8_t *) a1_v;
    const int8_t * a2 = (const int8_t *) a2_v;
    const uint8_t * B = (const uint8_t *) Bv;
    const size_t tile_bytes = (K / 32) * 2176;
    const int64_t kn = (int64_t) __riscv_vlenb();

    for (int64_t j = j0; j < j1; ) {
        const int64_t vlen = pacc_opt_step(j, j1, kn);
        const int64_t ncol = j & 63;
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        vfloat32m4_t acc2 = __riscv_vfmv_v_f_f32m4(0.0f, vlen);

        for (size_t cb = 0; cb < K / 32; cb++) {
            const int8_t *   vb = (const int8_t *) (tile + cb * 2176 + ncol);
            const _Float16 * sp = (const _Float16 *) (tile + cb * 2176 + 2048) + ncol;
            const int8_t *   q0 = a0 + cb * 34 + 2;
            const int8_t *   q1 = a1 + cb * 34 + 2;
            const int8_t *   q2 = a2 + cb * 34 + 2;
            const vfloat32m4_t d4 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(sp, vlen), vlen);

            vint32m4_t s0 = __riscv_vmv_v_x_i32m4(0, vlen);
            vint32m4_t s1 = s0, s2 = s0;

            for (size_t k = 0; k < 32; k++) {
                const vint16m2_t w16 = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(vb + k * 64, vlen), vlen);
                s0 = __riscv_vwmacc_vx_i32m4(s0, (int16_t) q0[k], w16, vlen);
                s1 = __riscv_vwmacc_vx_i32m4(s1, (int16_t) q1[k], w16, vlen);
                s2 = __riscv_vwmacc_vx_i32m4(s2, (int16_t) q2[k], w16, vlen);
            }

            {
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a0 + cb * 34), vlen);
                acc0 = __riscv_vfmacc_vv_f32m4(acc0, __riscv_vfcvt_f_x_v_f32m4(s0, vlen), d, vlen);
            }
            {
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a1 + cb * 34), vlen);
                acc1 = __riscv_vfmacc_vv_f32m4(acc1, __riscv_vfcvt_f_x_v_f32m4(s1, vlen), d, vlen);
            }
            {
                const vfloat32m4_t d = __riscv_vfmul_vf_f32m4(d4, pacc_opt_load_f16(a2 + cb * 34), vlen);
                acc2 = __riscv_vfmacc_vv_f32m4(acc2, __riscv_vfcvt_f_x_v_f32m4(s2, vlen), d, vlen);
            }
        }

        __riscv_vse32_v_f32m4(c0 + j, acc0, vlen);
        __riscv_vse32_v_f32m4(c1 + j, acc1, vlen);
        __riscv_vse32_v_f32m4(c2 + j, acc2, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// RM=2 行对入口
// ---------------------------------------------------------------------------
typedef void (*pacc_opt_row2_fn)(size_t, int64_t, int64_t,
                                 const void *, const void *,
                                 float *, float *, const void *);
typedef void (*pacc_opt_row3_fn)(size_t, int64_t, int64_t,
                                 const void *, const void *, const void *,
                                 float *, float *, float *, const void *);

static pacc_opt_row2_fn pacc_opt_row2_for(int wtype) {
    switch (wtype) {
        case GGML_TYPE_F32:  return pacc_opt_float_row2<PaccOptF32>;
        case GGML_TYPE_BF16: return pacc_opt_float_row2<PaccOptBF16>;
        case GGML_TYPE_F16:  return pacc_opt_float_row2<PaccOptF16>;
        case GGML_TYPE_Q4_0: return pacc_opt_q4_row2;
        case GGML_TYPE_Q8_0: return pacc_opt_q8_row2;
        default:             return nullptr;
    }
}

static pacc_opt_row3_fn pacc_opt_row3_for(int wtype) {
    switch (wtype) {
        case GGML_TYPE_F32:  return pacc_opt_float_row3<PaccOptF32>;
        case GGML_TYPE_BF16: return pacc_opt_float_row3<PaccOptBF16>;
        case GGML_TYPE_F16:  return pacc_opt_float_row3<PaccOptF16>;
        case GGML_TYPE_Q4_0: return pacc_opt_q4_row3;
        case GGML_TYPE_Q8_0: return pacc_opt_q8_row3;
        default:             return nullptr;
    }
}

int pacc_gemm_opt_dense(int wtype, size_t N, size_t K,
                        int64_t j0, int64_t j1,
                        int64_t i0, int64_t i1,
                        const void * A, size_t rsa,
                        const void * B, float * C, size_t rsc) {
    if (i1 - i0 == 1) {
        // Q4/Q8 M=1 快路径：64 列 tile 走整块内核，其余走 32 列
        if ((wtype == GGML_TYPE_Q4_0 || wtype == GGML_TYPE_Q8_0) && j1 > j0) {
            const void * a = (const char *) A + (size_t) i0 * rsa;
            float * c = C + (size_t) i0 * rsc;
            if ((j0 & 63) == 0 && (j1 & 63) == 0) {
                if (wtype == GGML_TYPE_Q4_0) {
                    pacc_opt_q4_row1_m8b(K, j0, j1, a, c, B);
                } else {
                    pacc_opt_q8_row1_64(K, j0, j1, a, c, B);
                }
            } else {
                if (wtype == GGML_TYPE_Q4_0) {
                    pacc_opt_q4_row1_32(K, j0, j1, a, c, B);
                } else {
                    pacc_opt_q8_row1_32(K, j0, j1, a, c, B);
                }
            }
            return 1;
        }
        return 0;
    }
    pacc_opt_row2_fn row2 = pacc_opt_row2_for(wtype);
    pacc_opt_row3_fn row3 = pacc_opt_row3_for(wtype);
    if (row2 == nullptr || row3 == nullptr) {
        return 0;
    }

    int64_t i = i0;
    for (; i + 3 <= i1; i += 3) {
        row3(K, j0, j1,
             (const char *) A + (size_t) i * rsa,
             (const char *) A + (size_t) (i + 1) * rsa,
             (const char *) A + (size_t) (i + 2) * rsa,
             C + (size_t) i * rsc,
             C + (size_t) (i + 1) * rsc,
             C + (size_t) (i + 2) * rsc,
             B);
    }
    for (; i + 2 <= i1; i += 2) {
        row2(K, j0, j1,
             (const char *) A + (size_t) i * rsa,
             (const char *) A + (size_t) (i + 1) * rsa,
             C + (size_t) i * rsc,
             C + (size_t) (i + 1) * rsc,
             B);
    }
    if (i < i1) {
        pacc_gemm_base_dense(wtype, N, K, j0, j1, i, i + 1, A, rsa, B, C, rsc);
    }
    return 1;
}

int pacc_gemm_opt_rows(int wtype, size_t N, size_t K,
                       int64_t j0, int64_t j1,
                       int64_t i0, int64_t i1,
                       const void *const * a_rows, void *const * c_rows,
                       const void * B) {
    if (i1 - i0 == 1) {
        if ((wtype == GGML_TYPE_Q4_0 || wtype == GGML_TYPE_Q8_0) && j1 > j0) {
            if ((j0 & 63) == 0 && (j1 & 63) == 0) {
                if (wtype == GGML_TYPE_Q4_0) {
                    pacc_opt_q4_row1_m8b(K, j0, j1, a_rows[i0], (float *) c_rows[i0], B);
                } else {
                    pacc_opt_q8_row1_64(K, j0, j1, a_rows[i0], (float *) c_rows[i0], B);
                }
            } else {
                if (wtype == GGML_TYPE_Q4_0) {
                    pacc_opt_q4_row1_32(K, j0, j1, a_rows[i0], (float *) c_rows[i0], B);
                } else {
                    pacc_opt_q8_row1_32(K, j0, j1, a_rows[i0], (float *) c_rows[i0], B);
                }
            }
            return 1;
        }
        return 0;
    }
    pacc_opt_row2_fn row2 = pacc_opt_row2_for(wtype);
    pacc_opt_row3_fn row3 = pacc_opt_row3_for(wtype);
    if (row2 == nullptr || row3 == nullptr) {
        return 0;
    }

    int64_t i = i0;
    for (; i + 3 <= i1; i += 3) {
        row3(K, j0, j1, a_rows[i], a_rows[i + 1], a_rows[i + 2],
             (float *) c_rows[i], (float *) c_rows[i + 1], (float *) c_rows[i + 2], B);
    }
    for (; i + 2 <= i1; i += 2) {
        row2(K, j0, j1, a_rows[i], a_rows[i + 1], (float *) c_rows[i], (float *) c_rows[i + 1], B);
    }
    if (i < i1) {
        pacc_gemm_base_rows(wtype, N, K, j0, j1, i, i + 1, a_rows, c_rows, B);
    }
    return 1;
}
