// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "cpu/riscv/gdn_decode.h"
#include "cpu/riscv/lossless_bf16_gemv.h"
#include "cpu/riscv/narrow_bf16.h"
#include "cpu/riscv/packed_bf16.h"

#if defined(__riscv_zvfbfwma)
namespace vllm::riscv::gdn {

inline constexpr int64_t kInputHidden = 2048;
inline constexpr int64_t kInputQkvz = 12288;
inline constexpr int64_t kInputWorkers = 32;

template <bool ByHead = false>
inline void project_input_worker(const uint16_t* input,
                                 const uint16_t* qkvz_weight,
                                 const uint16_t* ba_weight, int64_t worker,
                                 uint16_t* qkvz, uint16_t* ba,
                                 const LosslessBf16Gemv* lossless = nullptr,
                                 bool narrow_ba = false) {
  constexpr int64_t kTilesPerWorker = kInputQkvz / kPackTile / kInputWorkers;
  constexpr int64_t kBaColumns = 8;
  alignas(64) float scratch[kPackTile];
  const auto project_range = [&](int64_t first, int64_t count) {
    for (int64_t col = first; col < first + count; col += kPackTile) {
      if (lossless) {
        lossless->project_tile(input, col, qkvz);
      } else {
        packed_outer_columns(input, qkvz_weight, kInputHidden, col, kPackTile,
                             {}, scratch, qkvz);
      }
    }
  };
  if constexpr (ByHead) {
    constexpr int64_t kQHeads = 16;
    constexpr int64_t kQ = kQHeads * kHeadDim;
    if (worker < kQHeads) {
      project_range(worker * kHeadDim, kHeadDim);
      project_range(kQ + worker * kHeadDim, kHeadDim);
    } else {
      project_range(2 * kQ + (worker - kQHeads) * 2 * kHeadDim, 2 * kHeadDim);
    }
  } else {
    project_range(worker * kTilesPerWorker * kPackTile,
                  kTilesPerWorker * kPackTile);
  }
  const int64_t ba_col = worker * kBaColumns;
  if (ba_col < kPackTile) {
    if (narrow_ba) {
      packed_outer8_2048(input, ba_weight + ba_col * kInputHidden, ba + ba_col);
    } else {
      packed_outer_columns(input, ba_weight, kInputHidden, ba_col, kBaColumns,
                           {}, scratch, ba);
    }
  }
  if constexpr (ByHead) {
    constexpr int64_t kQkv = kInputQkvz - kInputWorkers * kHeadDim;
    project_range(kQkv + worker * kHeadDim, kHeadDim);
  }
}

}  // namespace vllm::riscv::gdn
#endif
