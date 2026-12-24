// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>

namespace vllm::riscv::qwen_decode_qkv {

inline constexpr int kThreads = 32;
inline constexpr int kQHeads = 16;
inline constexpr int kKVHeads = 2;
inline constexpr int kHeadSize = 256;
inline constexpr int kTile = 64;
inline constexpr int kQWidth = kQHeads * kHeadSize;
inline constexpr int kKVWidth = kKVHeads * kHeadSize;
inline constexpr int kTotalWidth = 2 * (kQWidth + kKVWidth);

// Q and K heads are complete on one worker. Gate and V tiles fill the
// remaining work, leaving each worker with four or five packed projections.
template <typename T, typename Project, typename NormalizeRotate>
inline void run_worker(int worker, Project project, NormalizeRotate normalize_rotate,
                       T* q, T* k, T* v, T* gate) {
  if (worker < kQHeads + kKVHeads) {
    const bool query = worker < kQHeads;
    const int head = query ? worker : worker - kQHeads;
    const int first = query ? 2 * head * kHeadSize : 2 * kQWidth + head * kHeadSize;
    alignas(64) T input[kHeadSize];
    for (int col = 0; col < kHeadSize; col += kTile) {
      project(first + col, input + col);
    }
    normalize_rotate(input, (query ? q : k) + head * kHeadSize, query);
    if (query) return;
  }
  const int worker_in_group = worker - kQHeads;
  const bool has_key = worker_in_group < kKVHeads;
  const int first_tile = has_key ? worker_in_group :
      kKVHeads + 5 * (worker_in_group - kKVHeads);
  const int tiles = has_key ? 1 : 5;
  for (int tile = first_tile; tile < first_tile + tiles; ++tile) {
    const int col = tile * kTile;
    if (col < kQWidth) {
      const int source = (2 * (col / kHeadSize) + 1) * kHeadSize + col % kHeadSize;
      project(source, gate + col);
    } else {
      const int value = col - kQWidth;
      project(2 * kQWidth + kKVWidth + value, v + value);
    }
  }
}

}  // namespace vllm::riscv::qwen_decode_qkv
