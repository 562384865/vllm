// SPDX-License-Identifier: Apache-2.0
// Ported from kimi-2.6-new ggml/src/ggml-cpu/pacc_v0.
// ============================================================================
// PACC 本地 pack GEMM 优化策略
//
// 目标：在 base（mat_mul_base.cpp）之上，只对实测能更快覆盖的 shape 加优化；
//       未命中/尾块/余数一律回退 base，base 始终参与计算。
//
// 分发：
//   mat_mul.cpp 先调 pacc_gemm_opt_*；返回 0（未命中/尾块/余数）则走 base。
//
// 优化项（按落地顺序）：
//   1. RM=2（pacc_opt_*_row2）
//      - 一次 B load 算 2 行；16 列步进；K 分块与 base 相同
//      - 覆盖 dense M=2/3、MoE 每专家 2-15 行；奇数行余数回 base
//      - 相对 base-only：pp512 +13% / pp1024 +8%（实测）
//   2. RM=3（pacc_opt_*_row3）
//      - 3 行共享 B load；先按 3 行分组，余 2 行走 RM2，余 1 行走 base
//      - 相对 base-only：pp512 +28.6% / pp1024 +16%
//   3. Q4 M=1 64 列 m8b（pacc_opt_q4_row1_m8b）
//      - 整 64 列 tile；i16 双链 + 块级标量修正（省掉每轮 vsub）
//      - 只在 j0/j1 都是 64 倍数时启用
//      - 按 base 的 sumi*(d4*d8) 顺序累加，逐位一致
//   4. Q4 M=1 32 列（pacc_opt_q4_row1_32）
//      - 非 64 对齐 chunk/尾块；32 列/步（u8m2），逐位一致
//      - tg 收益在噪声内（A/B: tg8 3.53->4.03 一次；无回退）
//
// 精度：
//   - B 布局与 base 完全一致（64 列 pitch）
//   - 浮点 K 分块数相同（f32/bf16 32 块、f16 8 块）
//   - Q4/Q8 每个 32-k block 整数和精确，scale 顺序与 base 相同
//
// ============================================================================
// PACC 本地 pack GEMM 优化版内部接口。
// 与 base 的关系见 mat_mul_base.h 开头：
//   优化版只处理它能更快覆盖的 shape；命中返回 1，否则返回 0 由 mat_mul.cpp 回退 base。
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml_compat.h"

#ifdef __cplusplus
extern "C" {
#endif

// 连续行入口；rsa 为行字节数。返回 1 表示已处理，0 表示未命中。
int pacc_gemm_opt_dense(int wtype, size_t N, size_t K,
                        int64_t j0, int64_t j1,
                        int64_t i0, int64_t i1,
                        const void * A, size_t rsa,
                        const void * B, float * C, size_t rsc);

// 行指针入口（MoE）。返回 1 表示已处理，0 表示未命中。
int pacc_gemm_opt_rows(int wtype, size_t N, size_t K,
                       int64_t j0, int64_t j1,
                       int64_t i0, int64_t i1,
                       const void *const * a_rows, void *const * c_rows,
                       const void * B);

#ifdef __cplusplus
}
#endif
