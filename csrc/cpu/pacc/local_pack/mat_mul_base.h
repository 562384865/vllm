// SPDX-License-Identifier: Apache-2.0
// Ported from kimi-2.6-new ggml/src/ggml-cpu/pacc_v0.
// ============================================================================
// PACC 本地 pack GEMM：base 内核接口与布局约定。
//
// 文件职责：
//   mat_mul.h          对外接口
//   mat_mul.cpp        分发：优先优化内核，未命中回退 base
//   mat_mul_base.h     本文件：base 接口、B/A 布局约定
//   mat_mul_base.cpp   base 内核：逐行计算，五种类型各一个可读内核
//   mat_mul_opt.cpp    优化内核（RM 多行 / Q4 M=1），策略见 mat_mul_opt.h
//
// base 内核保持通用：无 RM 行块、无 shape 特化。浮点保留 K 分块，分块数按
// 原生 dot 的 lane 数取（f32/bf16: 32，f16: 8），用于对齐精度。
// 整 64 列 tile 处理：
//   - Q4/Q8：每个 k-pair 一次读 64B（正好一个 cacheline），i32 整数累加，
//     scale 64 个一起读入；按本板 VLEN=128（vlenb=16）实现。
//   - F32/BF16/F16：整 tile 分 4 组 x 16 列，K 只扫一趟（仅 VLEN=128 生效），
//     尾块/非对齐列区间仍走单组 16 列路径。
//
// 优化内核清单见 mat_mul_opt.h 开头说明。
//
// B 布局（repack 后的实际布局）：
//   F32/BF16/F16: B = [ceil(N/64)][K][64]，tile 步长固定 64*K。repack 的
//                 transpose pitch 固定为 64，尾 tile 也按 64 列 pitch 存放。
//   Q4_0        : B = [ceil(N/64)][K/32]{ value[1024B] + scale[64 x fp16] }
//   Q8_0        : B = [ceil(N/64)][K/32]{ value[2048B] + scale[64 x fp16] }
// A（vec_dot_type 行）：
//   F32/BF16/F16: 同类型元素行；Q4_0/Q8_0: Q8_0 block 行（34B/32 元素）
// C：float 行。
//
// 精度：
//   Q4/Q8 与 ggml_vec_dot_q4_0_q8_0 / q8_0_q8_0 位级同构；
//   浮点按原生 dot 的并行 lane 数做 K 分块（f32/bf16: 32 块，f16: 8 块），
//   每列累加链长与原生 dot 接近，误差量级一致；
// ============================================================================
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml_compat.h"

#ifdef __cplusplus
extern "C" {
#endif

// dense：A 为连续行（行字节数 rsa），C 为 float 行（行元素数 rsc）
//   计算 [ir0_start, ir0_end) 列、[ir1_start, ir1_end) 行
void pacc_gemm_base_dense(int wtype, size_t N, size_t K,
                          int64_t ir0_start, int64_t ir0_end,
                          int64_t ir1_start, int64_t ir1_end,
                          const void * A, size_t rsa, const void * B,
                          float * C, size_t rsc);

// rows：A/C 为逐行指针（MoE），a_rows[i]/c_rows[i] 从 0 开始对应第 i 行
void pacc_gemm_base_rows(int wtype, size_t N, size_t K,
                         int64_t ir0_start, int64_t ir0_end,
                         int64_t ir1_start, int64_t ir1_end,
                         const void *const * a_rows, void *const * c_rows,
                         const void * B);

// F32 M=1 partial over K elements [kb0, kb1) for one 64-column tile.
// B points at the packed tile; c receives 64 floats.
void pacc_gemm_base_f32_tile64_partial(size_t K, size_t kb0, size_t kb1,
                                       const float * a, float * c, const float * B);

#ifdef __cplusplus
}
#endif
