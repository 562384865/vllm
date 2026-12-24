// SPDX-License-Identifier: Apache-2.0
// Ported from kimi-2.6-new ggml/src/ggml-cpu/pacc_v0.
// PACC 本地 pack GEMM 的 base 实现。
//
// v1 base版本实现：
//   - 浮点（f32/bf16/f16）：逐行、K 分块 fp32 累加。分块数取原生 dot 的
//     lane 数（f32/bf16: 32，f16: 8），使每列累加链长与原生 dot 一致；
//     无 RM、无 shape 特化
//   - Q4/Q8：逐行、整 64 列 tile 处理（一个 k-pair 读 64B，正好一个 cacheline），
//     i32 整数累加；scale 64 个一起读入；按 block 链累加，与原生 dot 同序
//   - 优化路径（RM、d128、m8b 等）见 mat_mul_opt.cpp
//
// 注意：Q4/Q8 的 64 列内核按本板 VLEN=128（vlenb=16）实现（64 列 = u8m4）；
//       浮点内核按 vlenb 自适应。
#include "mat_mul_base.h"

#include <string.h>

#include <riscv_vector.h>

#include "ggml_compat.h"

static inline float pacc_gemm_base_load_f16(const int8_t * p) {
    uint16_t h;
    memcpy(&h, p, sizeof(h));
    _Float16 x;
    memcpy(&x, &h, sizeof(x));
    return (float) x;
}

// 当前 64 列 tile 内的向量步长（不跨 tile 边界）
static inline int64_t pacc_gemm_base_step(int64_t j, int64_t j1, int64_t kn) {
    const int64_t tile_end = ((j >> 6) + 1) << 6;
    const int64_t end = tile_end < j1 ? tile_end : j1;
    return MIN(end - j, kn);
}

// ---------------------------------------------------------------------------
// 浮点 K 分块：分块数取原生 dot 的并行 lane 数（f32/bf16: 32, f16: 8），
// 让每列累加链长与原生 dot 的"K 分 lane + 横向归约"接近，精度一致。
// ---------------------------------------------------------------------------
#define PACC_GEMM_BASE_KTILES_F32  32
#define PACC_GEMM_BASE_KTILES_BF16 32
#define PACC_GEMM_BASE_KTILES_F16  8

static inline size_t pacc_gemm_base_kstep(size_t K, size_t tiles) {
    const size_t s = (K + tiles - 1) / tiles;
    return s ? s : 1;
}

// ---------------------------------------------------------------------------
// F32：B = [ceil(N/64)][K][64]，C[j] = sum_k A[k] * B[k][j]
// ---------------------------------------------------------------------------
// 一个 64 列整 tile（2 组 x 32 列），K 分块累加（仅 VLEN=128）
static void pacc_gemm_base_f32_tile64(size_t K, int64_t col,
                                      const float * a, float * c, const float * B) {
    const float * b = B + (size_t) (col >> 6) * 64 * K;
    const size_t k_step = pacc_gemm_base_kstep(K, PACC_GEMM_BASE_KTILES_F32);

    vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
    vfloat32m8_t acc1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);

    for (size_t k0 = 0; k0 < K; ) {
        const size_t k1 = MIN(K, k0 + k_step);
        vfloat32m8_t tmp0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        vfloat32m8_t tmp1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        for (size_t k = k0; k < k1; k++) {
            const float * bk = b + k * 64;
            tmp0 = __riscv_vfmacc_vf_f32m8(tmp0, a[k], __riscv_vle32_v_f32m8(bk, 32), 32);
            tmp1 = __riscv_vfmacc_vf_f32m8(tmp1, a[k], __riscv_vle32_v_f32m8(bk + 32, 32), 32);
        }
        acc0 = __riscv_vfadd_vv_f32m8(acc0, tmp0, 32);
        acc1 = __riscv_vfadd_vv_f32m8(acc1, tmp1, 32);
        k0 = k1;
    }

    __riscv_vse32_v_f32m8(c + col,      acc0, 32);
    __riscv_vse32_v_f32m8(c + col + 32, acc1, 32);
}

void pacc_gemm_base_f32_tile64_partial(size_t K, size_t kb0, size_t kb1,
                                       const float * a, float * c, const float * B) {
    const size_t k_step = pacc_gemm_base_kstep(K, PACC_GEMM_BASE_KTILES_F32);

    vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
    vfloat32m8_t acc1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);

    for (size_t k0 = kb0; k0 < kb1; ) {
        const size_t k1 = MIN(kb1, k0 + k_step);
        vfloat32m8_t tmp0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        vfloat32m8_t tmp1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        for (size_t k = k0; k < k1; k++) {
            const float * bk = B + k * 64;
            tmp0 = __riscv_vfmacc_vf_f32m8(tmp0, a[k], __riscv_vle32_v_f32m8(bk, 32), 32);
            tmp1 = __riscv_vfmacc_vf_f32m8(tmp1, a[k], __riscv_vle32_v_f32m8(bk + 32, 32), 32);
        }
        acc0 = __riscv_vfadd_vv_f32m8(acc0, tmp0, 32);
        acc1 = __riscv_vfadd_vv_f32m8(acc1, tmp1, 32);
        k0 = k1;
    }

    __riscv_vse32_v_f32m8(c,      acc0, 32);
    __riscv_vse32_v_f32m8(c + 32, acc1, 32);
}

static void pacc_gemm_base_row_f32(size_t K, int64_t j0, int64_t j1,
                                   const float * a, float * c, const float * B) {
    const int64_t kn = (int64_t) __riscv_vlenb();
    const size_t k_step = pacc_gemm_base_kstep(K, PACC_GEMM_BASE_KTILES_F32);

    for (int64_t j = j0; j < j1; ) {
        // 整 64 列 tile：K 只扫一趟
        if (kn == 16 && (j & 63) == 0 && j + 64 <= j1) {
            pacc_gemm_base_f32_tile64(K, j, a, c, B);
            j += 64;
            continue;
        }

        const int64_t vlen = pacc_gemm_base_step(j, j1, kn);
        const float * b = B + (size_t) (j >> 6) * 64 * K + (j & 63);

        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        for (size_t k0 = 0; k0 < K; ) {
            const size_t k1 = MIN(K, k0 + k_step);
            vfloat32m4_t tmp = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            for (size_t k = k0; k < k1; k++) {
                tmp = __riscv_vfmacc_vf_f32m4(tmp, a[k], __riscv_vle32_v_f32m4(b + k * 64, vlen), vlen);
            }
            acc = __riscv_vfadd_vv_f32m4(acc, tmp, vlen);
            k0 = k1;
        }
        __riscv_vse32_v_f32m4(c + j, acc, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// BF16：布局同 F32，宽乘累加到 f32
// ---------------------------------------------------------------------------
// 一个 64 列整 tile（2 组 x 32 列），K 分块累加（仅 VLEN=128）
static void pacc_gemm_base_bf16_tile64(size_t K, int64_t col,
                                       const __bf16 * a, float * c, const __bf16 * B) {
    const __bf16 * b = B + (size_t) (col >> 6) * 64 * K;
    const size_t k_step = pacc_gemm_base_kstep(K, PACC_GEMM_BASE_KTILES_BF16);

    vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
    vfloat32m8_t acc1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);

    for (size_t k0 = 0; k0 < K; ) {
        const size_t k1 = MIN(K, k0 + k_step);
        vfloat32m8_t tmp0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        vfloat32m8_t tmp1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        for (size_t k = k0; k < k1; k++) {
            const __bf16 * bk = b + k * 64;
            tmp0 = __riscv_vfwmaccbf16_vf_f32m8(tmp0, a[k], __riscv_vle16_v_bf16m4(bk, 32), 32);
            tmp1 = __riscv_vfwmaccbf16_vf_f32m8(tmp1, a[k], __riscv_vle16_v_bf16m4(bk + 32, 32), 32);
        }
        acc0 = __riscv_vfadd_vv_f32m8(acc0, tmp0, 32);
        acc1 = __riscv_vfadd_vv_f32m8(acc1, tmp1, 32);
        k0 = k1;
    }

    __riscv_vse32_v_f32m8(c + col,      acc0, 32);
    __riscv_vse32_v_f32m8(c + col + 32, acc1, 32);
}

static void pacc_gemm_base_row_bf16(size_t K, int64_t j0, int64_t j1,
                                    const __bf16 * a, float * c, const __bf16 * B) {
    const int64_t kn = (int64_t) __riscv_vlenb();
    const size_t k_step = pacc_gemm_base_kstep(K, PACC_GEMM_BASE_KTILES_BF16);

    for (int64_t j = j0; j < j1; ) {
        if (kn == 16 && (j & 63) == 0 && j + 64 <= j1) {
            pacc_gemm_base_bf16_tile64(K, j, a, c, B);
            j += 64;
            continue;
        }

        const int64_t vlen = pacc_gemm_base_step(j, j1, kn);
        const __bf16 * b = B + (size_t) (j >> 6) * 64 * K + (j & 63);

        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        for (size_t k0 = 0; k0 < K; ) {
            const size_t k1 = MIN(K, k0 + k_step);
            vfloat32m4_t tmp = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            for (size_t k = k0; k < k1; k++) {
                tmp = __riscv_vfwmaccbf16_vf_f32m4(tmp, a[k], __riscv_vle16_v_bf16m2(b + k * 64, vlen), vlen);
            }
            acc = __riscv_vfadd_vv_f32m4(acc, tmp, vlen);
            k0 = k1;
        }
        __riscv_vse32_v_f32m4(c + j, acc, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// F16：布局同 F32
// ---------------------------------------------------------------------------
// 一个 64 列整 tile（2 组 x 32 列），K 分块累加（仅 VLEN=128）
static void pacc_gemm_base_f16_tile64(size_t K, int64_t col,
                                      const _Float16 * a, float * c, const _Float16 * B) {
    const _Float16 * b = B + (size_t) (col >> 6) * 64 * K;
    const size_t k_step = pacc_gemm_base_kstep(K, PACC_GEMM_BASE_KTILES_F16);

    vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
    vfloat32m8_t acc1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);

    for (size_t k0 = 0; k0 < K; ) {
        const size_t k1 = MIN(K, k0 + k_step);
        vfloat32m8_t tmp0 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        vfloat32m8_t tmp1 = __riscv_vfmv_v_f_f32m8(0.0f, 32);
        for (size_t k = k0; k < k1; k++) {
            const _Float16 * bk = b + k * 64;
            tmp0 = __riscv_vfwmacc_vf_f32m8(tmp0, a[k], __riscv_vle16_v_f16m4(bk, 32), 32);
            tmp1 = __riscv_vfwmacc_vf_f32m8(tmp1, a[k], __riscv_vle16_v_f16m4(bk + 32, 32), 32);
        }
        acc0 = __riscv_vfadd_vv_f32m8(acc0, tmp0, 32);
        acc1 = __riscv_vfadd_vv_f32m8(acc1, tmp1, 32);
        k0 = k1;
    }

    __riscv_vse32_v_f32m8(c + col,      acc0, 32);
    __riscv_vse32_v_f32m8(c + col + 32, acc1, 32);
}

static void pacc_gemm_base_row_f16(size_t K, int64_t j0, int64_t j1,
                                   const _Float16 * a, float * c, const _Float16 * B) {
    const int64_t kn = (int64_t) __riscv_vlenb();
    const size_t k_step = pacc_gemm_base_kstep(K, PACC_GEMM_BASE_KTILES_F16);

    for (int64_t j = j0; j < j1; ) {
        if (kn == 16 && (j & 63) == 0 && j + 64 <= j1) {
            pacc_gemm_base_f16_tile64(K, j, a, c, B);
            j += 64;
            continue;
        }

        const int64_t vlen = pacc_gemm_base_step(j, j1, kn);
        const _Float16 * b = B + (size_t) (j >> 6) * 64 * K + (j & 63);

        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
        for (size_t k0 = 0; k0 < K; ) {
            const size_t k1 = MIN(K, k0 + k_step);
            vfloat32m4_t tmp = __riscv_vfmv_v_f_f32m4(0.0f, vlen);
            for (size_t k = k0; k < k1; k++) {
                tmp = __riscv_vfwmacc_vf_f32m4(tmp, a[k], __riscv_vle16_v_f16m2(b + k * 64, vlen), vlen);
            }
            acc = __riscv_vfadd_vv_f32m4(acc, tmp, vlen);
            k0 = k1;
        }
        __riscv_vse32_v_f32m4(c + j, acc, vlen);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// Q4_0：B = [ceil(N/64)][K/32]{ value[1024B] + scale[64 x fp16] }
//   value 地址 = ((k%32)/2)*64 + (n%64)，低 nibble 为 k 偶、高 nibble 为 k 奇
//   A 为 Q8_0 block 行（34B：d(fp16) + 32 x int8）
//
// 一个 64 列 tile 内的 [ncol, ncol+vlen) 列：
//   - 每个 k-pair 一次读 64 字节（整行），低/高 32 列分别累加到两个 i32 向量
//   - 32 项整数和在 i32 中精确；scale 64 个一起读入
// ---------------------------------------------------------------------------
static void pacc_gemm_base_q4_tile(size_t K, const int8_t * a,
                                   const uint8_t * tile, int64_t ncol, int64_t vlen,
                                   float * c) {
    // 64 列 tile 拆成两个 32 列半区，各用一个 f32 向量累加
    vfloat32m8_t acc_l = __riscv_vfmv_v_f_f32m8(0.0f, 32);
    vfloat32m8_t acc_h = __riscv_vfmv_v_f_f32m8(0.0f, 32);

    for (size_t cb = 0; cb < K / 32; cb++) {
        // A: Q8_0 block（d8 + 32 x int8）；B: 32-k block 的 value + 64 x scale
        const uint8_t *  vp = tile + cb * 1152 + ncol;
        const _Float16 * sp = (const _Float16 *) (tile + cb * 1152 + 1024) + ncol;
        const int8_t *   q  = a + cb * 34 + 2;
        const float      d8 = pacc_gemm_base_load_f16(a + cb * 34);

        // 每个半区一个 i32 累加器：32 项 q4*q8 的整数和精确，不会溢出
        vint32m8_t sum_l = __riscv_vmv_v_x_i32m8(0, 32);
        vint32m8_t sum_h = __riscv_vmv_v_x_i32m8(0, 32);

        for (size_t i = 0; i < 16; i++) {
            // 一次读 64B = 一个 k-pair 的整行：低 nibble 是 k 偶，高 nibble 是 k 奇
            const vuint8m4_t raw = __riscv_vle8_v_u8m4(vp + i * 64, vlen);
            // q4 值域 0..15，减 8 还原为 -8..7，避免每轮再做有符号扩展
            const vint8m4_t lo = __riscv_vreinterpret_v_u8m4_i8m4(
                __riscv_vsub_vx_u8m4(__riscv_vand_vx_u8m4(raw, 0x0F, vlen), 8, vlen));
            const vint8m4_t hi = __riscv_vreinterpret_v_u8m4_i8m4(
                __riscv_vsub_vx_u8m4(__riscv_vsrl_vx_u8m4(raw, 4, vlen), 8, vlen));

            // 拆成 lo/hi 两个 32 列半区，分别累加
            const vint16m8_t lo16 = __riscv_vsext_vf2_i16m8(lo, vlen);
            const vint16m8_t hi16 = __riscv_vsext_vf2_i16m8(hi, vlen);

            sum_l = __riscv_vwmacc_vx_i32m8(sum_l, q[2 * i],     __riscv_vget_v_i16m8_i16m4(lo16, 0), 32);
            sum_h = __riscv_vwmacc_vx_i32m8(sum_h, q[2 * i],     __riscv_vget_v_i16m8_i16m4(lo16, 1), 32);
            sum_l = __riscv_vwmacc_vx_i32m8(sum_l, q[2 * i + 1], __riscv_vget_v_i16m8_i16m4(hi16, 0), 32);
            sum_h = __riscv_vwmacc_vx_i32m8(sum_h, q[2 * i + 1], __riscv_vget_v_i16m8_i16m4(hi16, 1), 32);
        }

        // 64 个 B scale 一次读入并拆半；先乘 A 的 d8，再乘整数和
        const vfloat16m8_t sc = __riscv_vle16_v_f16m8(sp, vlen);
        vfloat32m8_t scale_l = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vget_v_f16m8_f16m4(sc, 0), 32);
        vfloat32m8_t scale_h = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vget_v_f16m8_f16m4(sc, 1), 32);
        scale_l = __riscv_vfmul_vf_f32m8(scale_l, d8, 32);
        scale_h = __riscv_vfmul_vf_f32m8(scale_h, d8, 32);

        // 累加 sum * (scale * d8)，与 ggml_vec_dot_q4_0_q8_0 的乘序一致
        acc_l = __riscv_vfmacc_vv_f32m8(acc_l, __riscv_vfcvt_f_x_v_f32m8(sum_l, 32), scale_l, 32);
        acc_h = __riscv_vfmacc_vv_f32m8(acc_h, __riscv_vfcvt_f_x_v_f32m8(sum_h, 32), scale_h, 32);
    }

    // 尾块列数可能小于 64：低半区有效列 = min(vlen, 32)，高半区 = vlen - 32
    const int64_t vl0 = MIN(vlen, 32);
    __riscv_vse32_v_f32m8(c, acc_l, (size_t) vl0);
    if (vlen > 32) {
        __riscv_vse32_v_f32m8(c + 32, acc_h, (size_t) (vlen - 32));
    }
}

static void pacc_gemm_base_row_q4(size_t K, int64_t j0, int64_t j1,
                                  const int8_t * a, float * c, const uint8_t * B) {
    const size_t tile_bytes = (K / 32) * 1152;

    for (int64_t j = j0; j < j1; ) {
        const int64_t ncol = j & 63;
        const int64_t vlen = MIN(64 - ncol, j1 - j);
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        pacc_gemm_base_q4_tile(K, a, tile, ncol, vlen, c + j);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// Q8_0：B = [ceil(N/64)][K/32]{ value[2048B] + scale[64 x fp16] }
//   value 地址 = (k%32)*64 + (n%64)；同样按整 64 列 tile、i32 累加
// ---------------------------------------------------------------------------
static void pacc_gemm_base_q8_tile(size_t K, const int8_t * a,
                                   const uint8_t * tile, int64_t ncol, int64_t vlen,
                                   float * c) {
    // 64 列 tile 拆成两个 32 列半区，各用一个 f32 向量累加
    vfloat32m8_t acc_l = __riscv_vfmv_v_f_f32m8(0.0f, 32);
    vfloat32m8_t acc_h = __riscv_vfmv_v_f_f32m8(0.0f, 32);

    for (size_t cb = 0; cb < K / 32; cb++) {
        // A: Q8_0 block（d8 + 32 x int8）；B: 32-k block 的 value + 64 x scale
        const int8_t *   vb = (const int8_t *) (tile + cb * 2176 + ncol);
        const _Float16 * sp = (const _Float16 *) (tile + cb * 2176 + 2048) + ncol;
        const int8_t *   q  = a + cb * 34 + 2;
        const float      d8 = pacc_gemm_base_load_f16(a + cb * 34);

        // 每个半区一个 i32 累加器：q8*q8 的 32 项整数和最大 32*127*127，必须用 i32
        vint32m8_t sum_l = __riscv_vmv_v_x_i32m8(0, 32);
        vint32m8_t sum_h = __riscv_vmv_v_x_i32m8(0, 32);

        for (size_t k = 0; k < 32; k++) {
            // 一次读一个 k 的 64 列权重（int8），再拆成两个 32 列半区
            const vint8m4_t x = __riscv_vle8_v_i8m4(vb + k * 64, vlen);
            const vint16m8_t x16 = __riscv_vsext_vf2_i16m8(x, vlen);

            sum_l = __riscv_vwmacc_vx_i32m8(sum_l, (int16_t) q[k], __riscv_vget_v_i16m8_i16m4(x16, 0), 32);
            sum_h = __riscv_vwmacc_vx_i32m8(sum_h, (int16_t) q[k], __riscv_vget_v_i16m8_i16m4(x16, 1), 32);
        }

        // 64 个 B scale 一次读入并拆半；先乘 A 的 d8，再乘整数和
        const vfloat16m8_t sc = __riscv_vle16_v_f16m8(sp, vlen);
        vfloat32m8_t scale_l = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vget_v_f16m8_f16m4(sc, 0), 32);
        vfloat32m8_t scale_h = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vget_v_f16m8_f16m4(sc, 1), 32);
        scale_l = __riscv_vfmul_vf_f32m8(scale_l, d8, 32);
        scale_h = __riscv_vfmul_vf_f32m8(scale_h, d8, 32);

        // 累加 sum * (scale * d8)，与 ggml_vec_dot_q8_0_q8_0 的乘序一致
        acc_l = __riscv_vfmacc_vv_f32m8(acc_l, __riscv_vfcvt_f_x_v_f32m8(sum_l, 32), scale_l, 32);
        acc_h = __riscv_vfmacc_vv_f32m8(acc_h, __riscv_vfcvt_f_x_v_f32m8(sum_h, 32), scale_h, 32);
    }

    // 尾块列数可能小于 64：低半区有效列 = min(vlen, 32)，高半区 = vlen - 32
    const int64_t vl0 = MIN(vlen, 32);
    __riscv_vse32_v_f32m8(c, acc_l, (size_t) vl0);
    if (vlen > 32) {
        __riscv_vse32_v_f32m8(c + 32, acc_h, (size_t) (vlen - 32));
    }
}

static void pacc_gemm_base_row_q8(size_t K, int64_t j0, int64_t j1,
                                  const int8_t * a, float * c, const uint8_t * B) {
    const size_t tile_bytes = (K / 32) * 2176;

    for (int64_t j = j0; j < j1; ) {
        const int64_t ncol = j & 63;
        const int64_t vlen = MIN(64 - ncol, j1 - j);
        const uint8_t * tile = B + (size_t) (j >> 6) * tile_bytes;

        pacc_gemm_base_q8_tile(K, a, tile, ncol, vlen, c + j);
        j += vlen;
    }
}

// ---------------------------------------------------------------------------
// 单行分发：按权重类型调用对应的逐行内核。
// ---------------------------------------------------------------------------
static void pacc_gemm_base_row(int wtype, size_t K, int64_t j0, int64_t j1,
                               const void * a, float * c, const void * B) {
    switch (wtype) {
        case GGML_TYPE_F32:
            pacc_gemm_base_row_f32(K, j0, j1, (const float *) a, c, (const float *) B);
            break;
        case GGML_TYPE_BF16:
            pacc_gemm_base_row_bf16(K, j0, j1, (const __bf16 *) a, c, (const __bf16 *) B);
            break;
        case GGML_TYPE_F16:
            pacc_gemm_base_row_f16(K, j0, j1, (const _Float16 *) a, c, (const _Float16 *) B);
            break;
        case GGML_TYPE_Q4_0:
            GGML_ASSERT(K % 32 == 0);
            pacc_gemm_base_row_q4(K, j0, j1, (const int8_t *) a, c, (const uint8_t *) B);
            break;
        case GGML_TYPE_Q8_0:
            GGML_ASSERT(K % 32 == 0);
            pacc_gemm_base_row_q8(K, j0, j1, (const int8_t *) a, c, (const uint8_t *) B);
            break;
        default:
            GGML_ABORT("%s: unsupported weight type %d", __func__, wtype);
    }
}

// ---------------------------------------------------------------------------
// 对外 base 入口：逐行调用。
// ---------------------------------------------------------------------------
void pacc_gemm_base_rows(int wtype, size_t N, size_t K,
                         int64_t j0, int64_t j1,
                         int64_t ir1_start, int64_t ir1_end,
                         const void *const * a_rows, void *const * c_rows,
                         const void * B) {
    if (j0 >= j1 || ir1_start >= ir1_end) {
        return;
    }
    GGML_ASSERT(j0 >= 0 && j1 <= (int64_t) N);

    for (int64_t r = ir1_start; r < ir1_end; r++) {
        pacc_gemm_base_row(wtype, K, j0, j1, a_rows[r], (float *) c_rows[r], B);
    }
}

void pacc_gemm_base_dense(int wtype, size_t N, size_t K,
                          int64_t ir0_start, int64_t ir0_end,
                          int64_t ir1_start, int64_t ir1_end,
                          const void * A, size_t rsa, const void * B,
                          float * C, size_t rsc) {
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }
    GGML_ASSERT(ir0_start >= 0 && ir0_end <= (int64_t) N);

    for (int64_t r = ir1_start; r < ir1_end; r++) {
        const void * a = (const char *) A + (size_t) r * rsa;
        float * c = C + (size_t) r * rsc;
        pacc_gemm_base_row(wtype, K, ir0_start, ir0_end, a, c, B);
    }
}
