// SPDX-License-Identifier: Apache-2.0
// Ported from kimi-2.6-new ggml/src/ggml-cpu/pacc_v0.
// PACC 本地 pack GEMM 分发层。
// 布局与精度约定见 mat_mul_base.h 开头。
//
// dense/MoE 入口先尝试 mat_mul_opt.cpp 的优化内核，未命中时回退 base 内核。
#include "ggml_compat.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "mat_mul.h"
#include "mat_mul_base.h"
#include "mat_mul_opt.h"

// 兜底值：校准失败或尚未校准时使用；正常路径在加载期实测覆盖。
// 单任务阈值：预计单核耗时低于此值时不切列（1 活跃线程，零同步）。
#define PACC_GEMM_BASE_SINGLE_US 150.0
// 单核实测吞吐兜底值（GFLOP/s）。
#define PACC_GEMM_BASE_GFLOPS    3.0

struct PaccGemmCalib {
    double gflops[GGML_TYPE_COUNT] = {};
    double single_us = PACC_GEMM_BASE_SINGLE_US;
    int    single_nth = 0;
    bool   gflops_done = false;
};

static PaccGemmCalib g_calib;
static std::mutex   g_calib_mutex;
static std::atomic<int> g_calib_nth{-1};

// 用 base 内核实测单核吞吐：M=1, N=512, K=2048（约 1M MAC）。
static double pacc_gemm_calib_one(enum ggml_type wtype) {
    const size_t N = 512;
    const size_t K = 2048;
    const size_t nt = (N + 63) / 64;

    size_t rsa = 0;
    size_t b_bytes = 0;
    switch (wtype) {
        case GGML_TYPE_F32:
            rsa = K * sizeof(float);
            b_bytes = nt * 64 * K * sizeof(float);
            break;
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
            rsa = K * sizeof(uint16_t);
            b_bytes = nt * 64 * K * sizeof(uint16_t);
            break;
        case GGML_TYPE_Q4_0:
            rsa = (K / 32) * 34;
            b_bytes = nt * (K / 32) * 1152;
            break;
        case GGML_TYPE_Q8_0:
            rsa = (K / 32) * 34;
            b_bytes = nt * (K / 32) * 2176;
            break;
        default:
            return 0.0;
    }

    std::vector<uint8_t> A(rsa, 0);
    std::vector<uint8_t> B(b_bytes, 0);
    std::vector<float>   C(N, 0.0f);

    // 非零填充，避免全零数据被特殊处理；q4/q8 的 fp16 scale 置 1.0。
    memset(A.data(), 1, A.size());
    memset(B.data(), 1, B.size());
    if (wtype == GGML_TYPE_F32) {
        float * a = (float *) A.data();
        for (size_t i = 0; i < K; i++) a[i] = 1.0f;
        float * b = (float *) B.data();
        for (size_t i = 0; i < b_bytes / sizeof(float); i++) b[i] = 1.0f;
    } else if (wtype == GGML_TYPE_F16 || wtype == GGML_TYPE_BF16) {
        const uint16_t one = (wtype == GGML_TYPE_F16) ? 0x3C00 : 0x3F80;
        uint16_t * a = (uint16_t *) A.data();
        for (size_t i = 0; i < K; i++) a[i] = one;
        uint16_t * b = (uint16_t *) B.data();
        for (size_t i = 0; i < b_bytes / sizeof(uint16_t); i++) b[i] = one;
    } else {
        const size_t block_bytes = (wtype == GGML_TYPE_Q4_0) ? 1152 : 2176;
        const size_t scale_off   = (wtype == GGML_TYPE_Q4_0) ? 1024 : 2048;
        for (size_t cb = 0; cb < K / 32; cb++) {
            A[cb * 34 + 0] = 0x00;
            A[cb * 34 + 1] = 0x3C;
        }
        for (size_t t = 0; t < nt; t++) {
            uint8_t * tile = B.data() + t * (K / 32) * block_bytes;
            for (size_t cb = 0; cb < K / 32; cb++) {
                _Float16 * sc = (_Float16 *) (tile + cb * block_bytes + scale_off);
                for (size_t n = 0; n < 64; n++) sc[n] = (_Float16) 1.0f;
            }
        }
    }

    int64_t best = INT64_MAX;
    for (int i = 0; i < 5; i++) {
        const int64_t t0 = ggml_time_us();
        pacc_gemm_base_dense(wtype, N, K, 0, N, 0, 1,
                             A.data(), rsa, B.data(), C.data(), N);
        const int64_t dt = ggml_time_us() - t0;
        if (dt > 0 && dt < best) best = dt;
    }
    if (best == INT64_MAX) return 0.0;
    return 2.0 * N * K / (best * 1e3); // GFLOP/s
}

// 实测 nth 线程的纯 barrier 开销（sense-reversing atomic barrier）。
static double pacc_gemm_calib_barrier_us(int nth) {
    if (nth < 2) return 0.0;

    const int warmup = 8;
    const int iters  = 128;

    std::atomic<int> ready{0};
    std::atomic<int> count{0};
    std::atomic<int> sense{0};

    auto barrier = [&]() {
        const int s = sense.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            count.store(0, std::memory_order_relaxed);
            sense.store(s ^ 1, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) == s) { }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(nth - 1);
    for (int i = 0; i < nth - 1; i++) {
        threads.emplace_back([&]() {
            ready.fetch_add(1, std::memory_order_release);
            for (int i = 0; i < warmup + iters; i++) barrier();
        });
    }
    while (ready.load(std::memory_order_acquire) < nth - 1) { }

    for (int i = 0; i < warmup; i++) barrier();
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < iters; i++) barrier();
    const int64_t t1 = ggml_time_us();

    for (auto & th : threads) th.join();
    return t1 > t0 ? (double) (t1 - t0) / iters : 0.0;
}

void pacc_gemm_calibrate(int n_threads) {
    if (g_calib_nth.load(std::memory_order_acquire) == n_threads) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_calib_mutex);

    if (g_calib_nth.load(std::memory_order_relaxed) == n_threads) {
        return;
    }

    const bool was_done = g_calib.gflops_done;
    bool changed = !was_done;

    if (!g_calib.gflops_done) {
        const char * e = getenv("PACC_GEMM_GFLOPS");
        const double forced = e ? atof(e) : 0.0;
        if (forced > 0.0) {
            for (int t = 0; t < GGML_TYPE_COUNT; t++) g_calib.gflops[t] = forced;
        } else {
            const enum ggml_type types[] = {
                GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
            };
            for (enum ggml_type t : types) {
                g_calib.gflops[t] = pacc_gemm_calib_one(t);
            }
        }
        g_calib.gflops_done = true;
    }

    const char * es = getenv("PACC_GEMM_SINGLE_US");
    const double forced_s = es ? atof(es) : 0.0;
    if (forced_s > 0.0) {
        g_calib.single_us = forced_s;
    } else if (g_calib.single_nth != n_threads) {
        const double barrier_us = pacc_gemm_calib_barrier_us(n_threads);
        g_calib.single_us = barrier_us > 0.0 ? MAX(50.0, barrier_us * 15.0)
                                             : PACC_GEMM_BASE_SINGLE_US;
        g_calib.single_nth = n_threads;
        changed = true;
    }

    if (changed) {
        GGML_LOG_DEBUG("[PACC-GEMM] calib n=%d f32=%.1f bf16=%.1f f16=%.1f q4=%.1f q8=%.1f GFLOPS single_us=%.1f\n",
                n_threads,
                g_calib.gflops[GGML_TYPE_F32], g_calib.gflops[GGML_TYPE_BF16],
                g_calib.gflops[GGML_TYPE_F16], g_calib.gflops[GGML_TYPE_Q4_0],
                g_calib.gflops[GGML_TYPE_Q8_0], g_calib.single_us);
    }

    g_calib_nth.store(n_threads, std::memory_order_release);
}

static double pacc_gemm_gflops_for(enum ggml_type wtype) {
    if ((int) wtype >= 0 && (int) wtype < GGML_TYPE_COUNT && g_calib.gflops[wtype] > 0.0) {
        return g_calib.gflops[wtype];
    }
    return PACC_GEMM_BASE_GFLOPS;
}

void calc_gemm_tile_block(size_t M, size_t N, size_t K, size_t nth,
                          enum ggml_type const wtype, int64_t * om, int64_t * on) {
    if (M <= 0 || N <= 0 || K <= 0 || nth <= 0) {
        *om = *on = 0;
        return;
    }

    const double gflops = pacc_gemm_gflops_for(wtype);
    const double single_us = g_calib.single_us > 0.0 ? g_calib.single_us : PACC_GEMM_BASE_SINGLE_US;
    const double t_single_us = 2.0 * M * N * K / (gflops * 1e9) * 1e6;
    if (t_single_us <= single_us) {
        *om = (int64_t) M;
        *on = (int64_t) N;
        return;
    }

    // F32 无宽 load 特化，用 16 列粒度换并行度；其余按 64 列 tile
    const size_t gran = (wtype == GGML_TYPE_F32) ? 16 : 64;
    size_t nblk = (N + gran - 1) / gran;
    if (nblk > nth) {
        nblk = nth;
    }
    if (nblk < 1) {
        nblk = 1;
    }
    size_t nb = (N + nblk - 1) / nblk;
    if (nb > N) {
        nb = N;
    }

    *om = (int64_t) M;
    *on = (int64_t) nb;
}

// dense 入口：先尝试优化内核，未命中时按 vec_dot_type 走 base 内核。
pacc_error_t gemm_rvv_opt_pack_dispatch(size_t N, size_t K,
                                        enum ggml_type const vec_dot_type,
                                        const int64_t ir0_start,
                                        const int64_t ir0_end,
                                        const int64_t ir1_start,
                                        const int64_t ir1_end,
                                        const void * mat_a, size_t rsa,
                                        const void * mat_b,
                                        float * mat_c, size_t rsc) {
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return paccSuccess;
    }

    // 优化内核命中则直接返回，否则走下面的 base 路径
    if (pacc_gemm_opt_dense((int) vec_dot_type, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                            mat_a, rsa * ggml_type_size(vec_dot_type), mat_b, mat_c, rsc)) {
        return paccSuccess;
    }

    switch (vec_dot_type) {
        case GGML_TYPE_BF16:
            gemm_rvv_opt_bf16_pack_entry(N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                                         (const uint16_t *) mat_a, rsa,
                                         (const uint16_t *) mat_b, mat_c, rsc);
            break;
        case GGML_TYPE_F16:
            gemm_rvv_opt_f16_pack_entry(N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                                        (const uint16_t *) mat_a, rsa,
                                        (const uint16_t *) mat_b, mat_c, rsc);
            break;
        case GGML_TYPE_F32:
            pacc_gemm_base_dense(GGML_TYPE_F32, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                                 mat_a, rsa * sizeof(float), mat_b, mat_c, rsc);
            break;
        default:
            GGML_ABORT("%s: unsupported vec_dot_type %d", __func__, (int) vec_dot_type);
    }

    return paccSuccess;
}

// Q4_0 dense 入口：先尝试优化内核，未命中时走 base。
pacc_error_t gemm_rvv_opt_q4_pack_dispatch(size_t N, size_t K,
                                           const int64_t ir0_start,
                                           const int64_t ir0_end,
                                           const int64_t ir1_start,
                                           const int64_t ir1_end,
                                           const void * mat_a, size_t rsa,
                                           const void * mat_b,
                                           float * mat_c, size_t rsc) {
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return paccSuccess;
    }

    // Q4_0/Q8_0 的 A 为 Q8_0 block 行，rsa 已是行字节数
    if (pacc_gemm_opt_dense(GGML_TYPE_Q4_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                            mat_a, rsa, mat_b, mat_c, rsc)) {
        return paccSuccess;
    }
    pacc_gemm_base_dense(GGML_TYPE_Q4_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                         mat_a, rsa, mat_b, mat_c, rsc);
    return paccSuccess;
}

// Q8_0 dense 入口：先尝试优化内核，未命中时走 base。
pacc_error_t gemm_rvv_opt_q8_pack_dispatch(size_t N, size_t K,
                                           const int64_t ir0_start,
                                           const int64_t ir0_end,
                                           const int64_t ir1_start,
                                           const int64_t ir1_end,
                                           const void * mat_a, size_t rsa,
                                           const void * mat_b,
                                           float * mat_c, size_t rsc) {
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return paccSuccess;
    }

    if (pacc_gemm_opt_dense(GGML_TYPE_Q8_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                            mat_a, rsa, mat_b, mat_c, rsc)) {
        return paccSuccess;
    }
    pacc_gemm_base_dense(GGML_TYPE_Q8_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                         mat_a, rsa, mat_b, mat_c, rsc);
    return paccSuccess;
}

// MoE rows 入口：先尝试优化内核，未命中时走 base。
void gemm_rvv_opt_moe_pack_rows(size_t N, size_t K,
                                enum ggml_type const vec_dot_type,
                                int64_t ir0_start, int64_t ir0_end,
                                int64_t ir1_start, int64_t ir1_end,
                                const void *const * a_rows,
                                void *const * c_rows,
                                const void * B) {
    switch (vec_dot_type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
            if (pacc_gemm_opt_rows(vec_dot_type, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                                   a_rows, c_rows, B)) {
                break;
            }
            pacc_gemm_base_rows(vec_dot_type, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                                a_rows, c_rows, B);
            break;
        default:
            GGML_ABORT("%s: unsupported vec_dot_type %d", __func__, (int) vec_dot_type);
    }
}

void gemm_rvv_opt_q4_moe_pack_rows(size_t N, size_t K,
                                   int64_t ir0_start, int64_t ir0_end,
                                   int64_t ir1_start, int64_t ir1_end,
                                   const void *const * a_rows,
                                   void *const * c_rows,
                                   const void * B) {
    if (pacc_gemm_opt_rows(GGML_TYPE_Q4_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                           a_rows, c_rows, B)) {
        return;
    }
    pacc_gemm_base_rows(GGML_TYPE_Q4_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                        a_rows, c_rows, B);
}

void gemm_rvv_opt_q8_moe_pack_rows(size_t N, size_t K,
                                   int64_t ir0_start, int64_t ir0_end,
                                   int64_t ir1_start, int64_t ir1_end,
                                   const void *const * a_rows,
                                   void *const * c_rows,
                                   const void * B) {
    if (pacc_gemm_opt_rows(GGML_TYPE_Q8_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                           a_rows, c_rows, B)) {
        return;
    }
    pacc_gemm_base_rows(GGML_TYPE_Q8_0, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                        a_rows, c_rows, B);
}

// ---------------------------------------------------------------------------
// bf16/f16 入口（mat_mul.h 声明，实现在本文件）。
// 优化内核未命中时，由这些入口走 base 内核。
// ---------------------------------------------------------------------------
pacc_error_t gemm_rvv_opt_bf16_pack_entry(size_t N, size_t K,
                                          const int64_t ir0_start, const int64_t ir0_end,
                                          const int64_t ir1_start, const int64_t ir1_end,
                                          const uint16_t * A, size_t rsa,
                                          const uint16_t * B,
                                          float * C, size_t rsc) {
    pacc_gemm_base_dense(GGML_TYPE_BF16, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                         A, rsa * sizeof(uint16_t), B, C, rsc);
    return paccSuccess;
}

pacc_error_t gemm_rvv_opt_f16_pack_entry(size_t N, size_t K,
                                         const int64_t ir0_start, const int64_t ir0_end,
                                         const int64_t ir1_start, const int64_t ir1_end,
                                         const uint16_t * A, size_t rsa,
                                         const uint16_t * B,
                                         float * C, size_t rsc) {
    pacc_gemm_base_dense(GGML_TYPE_F16, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                         A, rsa * sizeof(uint16_t), B, C, rsc);
    return paccSuccess;
}

void gemm_rvv_opt_bf16_moe_pack_rows(size_t N, size_t K,
                                     int64_t ir0_start, int64_t ir0_end,
                                     int64_t ir1_start, int64_t ir1_end,
                                     const void *const * a_rows,
                                     void *const * c_rows,
                                     const void * B) {
    pacc_gemm_base_rows(GGML_TYPE_BF16, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                        a_rows, c_rows, B);
}

void gemm_rvv_opt_f16_moe_pack_rows(size_t N, size_t K,
                                    int64_t ir0_start, int64_t ir0_end,
                                    int64_t ir1_start, int64_t ir1_end,
                                    const void *const * a_rows,
                                    void *const * c_rows,
                                    const void * B) {
    pacc_gemm_base_rows(GGML_TYPE_F16, N, K, ir0_start, ir0_end, ir1_start, ir1_end,
                        a_rows, c_rows, B);
}
