// SPDX-License-Identifier: Apache-2.0
// Ported from kimi-2.6-new ggml/src/ggml-cpu/pacc_v0.
// ============================================================================
// PACC 本地 pack GEMM 对外接口。
//
// 分层（详细说明见 mat_mul_base.h 开头）：
//   pacc_v0.cpp       调度：dense M<4 与 MoE rows<threshold 走本地 pack GEMM
//   mat_mul.cpp       分发：优先优化内核，未命中回退 base
//   mat_mul_base.cpp  base 内核：通用实现，所有类型都可用
//   mat_mul_opt.cpp   优化内核：RM 多行 / Q4 M=1，策略见 mat_mul_opt.h 开头
//
// 约定：
//   - rsa 在浮点入口为元素数，在 Q4/Q8 入口为行字节数（Q8_0 block 行）
//   - ir0 = 输出列区间，ir1 = 输出行区间
//   - B 为 repack 后布局；A 为 vec_dot_type 行；C 为 float 行
//
// 性能（4p-3 + 4p-4, 2P TP, Q4_K_XL, FILEMODE=1, r=3）：
//   base v1:            pp512 22.3 / pp1024 28.8 / tg8 3.67 / tg16 3.64 / tg32 3.67
//   + RM=2 (v2-k1):     pp512 +13% / pp1024 +8%
//   + RM=3 (v2-k2):     pp512 +14% / pp1024 +7%      (vs v2-k1)
//   + 64 列 chunk:      pp512 +40% / pp1024 +42%     (vs v2-k2)
//   + Q4/Q8 M=1:        tg8 +14% (3.53 -> 4.03, v1 平台 A/B)，pp 持平
//   + attn_output:      pp512 35.0 / pp1024 43.0
//   + pacc -O3:         tg8 5.50 -> 5.71 (+3.8%, 后续阶段 A/B)
//   + MoE 全局队列:     pp512 48.1 / pp1024 51.0
//   + 全线程本地:       pp512 48.6 / pp1024 52.4，tg +5~8%
//   + weight registry:  tg8 5.98 / tg16 5.95 / tg32 5.80 (+3~6%)
//   当前合并分支:        pp512 ~53.2 / pp1024 ~57.9 / tg8 ~5.98 / tg16 ~5.68 / tg32 ~5.71
//   ppl10 1.0905 (0 nan)；full 568 chunk 1.8428
//
//   base -> 当前: pp512 +139% / pp1024 +101% / tg8 +63% / tg16 +56% / tg32 +56%
//   注：3.53->4.03 与 5.50->5.71 的基线不同；4.03->5.50 由 attn_output、64 列
//       chunk、MoE 全局队列、全线程本地等步骤累计，不是单步优化。
//       各阶段来自对应提交的实测，运行时间与机器状态不同，百分比用于量级参考。
// ============================================================================
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml_compat.h"

#include "pacc_matmul.h"

// 实测单核吞吐与同步开销，刷新 calc_gemm_tile_block 使用的 GFLOPS/阈值。
// 在 backend 设置线程数时调用；可通过 PACC_GEMM_GFLOPS / PACC_GEMM_SINGLE_US 覆盖。
void pacc_gemm_calibrate(int n_threads);

void calc_gemm_tile_block(size_t M, size_t N, size_t K, size_t nth, enum ggml_type const wtype, int64_t* om, int64_t* on);


pacc_error_t gemm_rvv_opt_pack_dispatch(size_t N, size_t K,
                                        enum ggml_type const vec_dot_type,
                                        const int64_t ir0_start,
                                        const int64_t ir0_end,
                                        const int64_t ir1_start,
                                        const int64_t ir1_end,
                                        const void *mat_a, size_t rsa,
                                        const void *mat_b,
                                        float *mat_c, size_t rsc);

// Q4_0 pack GEMM（与 bf16/f16 并列）：
//   A = Q8_0 激活行（block_q8_0，34B/32 元素；rsa = 行字节数）
//   B = Q4_0 repack 布局 [N/64][K/32]{ value[1024B] + scale[128B] }（pacc_v0 repack_block_q4_0）
//   精度与 ggml_vec_dot_q4_0_q8_0 位级同构；仅当 src0->type == GGML_TYPE_Q4_0 时调用
pacc_error_t gemm_rvv_opt_q4_pack_dispatch(size_t N, size_t K,
                                           const int64_t ir0_start,
                                           const int64_t ir0_end,
                                           const int64_t ir1_start,
                                           const int64_t ir1_end,
                                           const void *mat_a, size_t rsa,
                                           const void *mat_b,
                                           float *mat_c, size_t rsc);

// Q8_0 pack GEMM（与 bf16/f16 并列）：
//   A = Q8_0 激活行（block_q8_0，34B/32 元素；rsa = 行字节数）
//   B = Q8_0 repack 布局 [N/64][K/32]{ value[2048B] + scale[128B] }（pacc_v0 repack_block_q8_0）
//   精度与 ggml_vec_dot_q8_0_q8_0 位级同构；仅当 src0->type == GGML_TYPE_Q8_0 时调用
pacc_error_t gemm_rvv_opt_q8_pack_dispatch(size_t N, size_t K,
                                           const int64_t ir0_start,
                                           const int64_t ir0_end,
                                           const int64_t ir1_start,
                                           const int64_t ir1_end,
                                           const void *mat_a, size_t rsa,
                                           const void *mat_b,
                                           float *mat_c, size_t rsc);

// Q8 M=1 full-row range: loops 64-column tiles inside one call (used by
// the k_b/v_b 3D batched decode path).
void pacc_opt_q8_row1_64(size_t K, int64_t j0, int64_t j1,
                         const void * a, float * c, const void * b);

// Q8 M=1 partial over K blocks [kb0, kb1) for one 64-column tile. b_tile points
// at the packed tile; c receives 64 floats.
void pacc_opt_q8_row1_64_partial(size_t K, size_t kb0, size_t kb1,
                                 const void * a, float * c, const void * b_tile);

// Q8 M=1 whole 64-column tile with two interleaved K-block chains.
void pacc_opt_q8_row1_64_ilp2(size_t K, int64_t j0, int64_t j1,
                              const void * a, float * c, const void * b);

// MoE mul_mat_id 专用：行指针数组版（避免 gather/scatter 拷贝），按 vec_dot_type 内部分发。
// a_rows[i] = 第 i 个输出行对应的激活行指针（vec_dot_type 元素，K 个连续）
// c_rows[i] = 第 i 个输出行对应的 dst 位置指针（float，N 个连续）
// B         = 该专家权重（pack tiles 布局：[tile][K][tw]）
// 行数 nr1 = ir1_end - ir1_start（a_rows/c_rows 从 0 对齐）
void gemm_rvv_opt_moe_pack_rows(size_t N, size_t K,
                                enum ggml_type const vec_dot_type,
                                int64_t ir0_start, int64_t ir0_end,
                                int64_t ir1_start, int64_t ir1_end,
                                const void *const *a_rows,
                                void *const *c_rows,
                                const void *B);

// Q4_0 MoE rows 版本（a_rows = Q8_0 激活行指针，B = 该专家 Q4 repack 权重）
void gemm_rvv_opt_q4_moe_pack_rows(size_t N, size_t K,
                                   int64_t ir0_start, int64_t ir0_end,
                                   int64_t ir1_start, int64_t ir1_end,
                                   const void *const *a_rows,
                                   void *const *c_rows,
                                   const void *B);

// Q8_0 MoE rows 版本（a_rows = Q8_0 激活行指针，B = 该专家 Q8_0 repack 权重）
void gemm_rvv_opt_q8_moe_pack_rows(size_t N, size_t K,
                                   int64_t ir0_start, int64_t ir0_end,
                                   int64_t ir1_start, int64_t ir1_end,
                                   const void *const *a_rows,
                                   void *const *c_rows,
                                   const void *B);

// ---- bf16/f16 dense pack 入口（实现在 mat_mul.cpp） ----
pacc_error_t gemm_rvv_opt_bf16_pack_entry(size_t N, size_t K,
                                          const int64_t ir0_start, const int64_t ir0_end,
                                          const int64_t ir1_start, const int64_t ir1_end,
                                          const uint16_t *A, size_t rsa,
                                          const uint16_t *B,
                                          float *C, size_t rsc);

pacc_error_t gemm_rvv_opt_f16_pack_entry(size_t N, size_t K,
                                         const int64_t ir0_start, const int64_t ir0_end,
                                         const int64_t ir1_start, const int64_t ir1_end,
                                         const uint16_t *A, size_t rsa,
                                         const uint16_t *B,
                                         float *C, size_t rsc);

// ---- bf16/f16 MoE rows 入口（实现在 mat_mul.cpp） ----
void gemm_rvv_opt_bf16_moe_pack_rows(size_t N, size_t K,
                                     int64_t ir0_start, int64_t ir0_end,
                                     int64_t ir1_start, int64_t ir1_end,
                                     const void *const *a_rows,
                                     void *const *c_rows,
                                     const void *B);

void gemm_rvv_opt_f16_moe_pack_rows(size_t N, size_t K,
                                    int64_t ir0_start, int64_t ir0_end,
                                    int64_t ir1_start, int64_t ir1_end,
                                    const void *const *a_rows,
                                    void *const *c_rows,
                                    const void *B);
