// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>

#if defined(__riscv_zvfbfwma)
  #include <cstdlib>
  #include "cpu/pacc/local_pack/pacc_pack.h"
#endif

namespace vllm::riscv {

inline constexpr int64_t kPackTile = 64;
inline constexpr int64_t kGemmRows = 4;

struct Bias {
  const uint16_t* bf16 = nullptr;
  const float* fp32 = nullptr;

  Bias slice(int64_t column) const {
    return {bf16 ? bf16 + column : nullptr, fp32 ? fp32 + column : nullptr};
  }
};

// Packs up to 64 rows as [K, 64], zeroing the unused rows.
void pack_bf16_tile(const uint16_t* src, int64_t stride, int64_t rows,
                    int64_t k, uint16_t* dst);

void packed_bf16_gemm_tile(const uint16_t* a, int64_t lda, const uint16_t* b,
                           int64_t rows, int64_t cols, int64_t k, Bias bias,
                           uint16_t* out, int64_t ldout);

void packed_bf16_row1_partial(const uint16_t* a, const uint16_t* b,
                              int64_t cols, int64_t k, float* partial);

void reduce_bf16_partials(const float* partial, int64_t splits, int64_t cols,
                          Bias bias, uint16_t* out);

void row_major_bf16_gemm_tile(const uint16_t* a, int64_t lda, const uint16_t* b,
                              int64_t ldb, int64_t rows, int64_t cols,
                              int64_t k, Bias bias, uint16_t* out,
                              int64_t ldout);

void store_bf16_output(const float* src, int64_t cols, Bias bias,
                       uint16_t* out);

#if defined(__riscv_zvfbfwma)
inline bool outer_m1_enabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("VLLM_RVV_OUTER_M1");
    return value == nullptr || std::atoi(value) != 0;
  }();
  return enabled;
}

inline void packed_outer_columns(const uint16_t* input, const uint16_t* weight,
                                 int64_t k, int64_t col, int64_t cols, Bias bias,
                                 float* scratch, uint16_t* out) {
  const int64_t offset = col % kPackTile;
  pacc_bf16_outer_packed(k, input, weight + (col - offset) * k,
                         scratch, offset, cols, kPackTile);
  store_bf16_output(scratch + offset, cols, bias.slice(col), out + col);
}
#endif

}  // namespace vllm::riscv
