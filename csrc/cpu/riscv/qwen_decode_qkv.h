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

// Q and K heads stay on one worker for normalization. Gate/V tile work is
// rebalanced so every worker projects 4-5 tiles; Q workers take one gate tile.
template <typename T, typename Project, typename NormalizeRotate>
inline void run_worker(int worker, Project project, NormalizeRotate normalize_rotate,
                       T* q, T* k, T* v, T* gate) {
  constexpr int kTotalTiles = kTotalWidth / kTile;  // 144
  constexpr int kHeadTiles = kHeadSize / kTile;    // 4
  const auto project_gate_v = [&](int tile) {
    const int col = tile * kTile;
    if (col < kQWidth) {
      const int source = (2 * (col / kHeadSize) + 1) * kHeadSize + col % kHeadSize;
      project(source, gate + col);
    } else {
      const int value = col - kQWidth;
      project(2 * kQWidth + kKVWidth + value, v + value);
    }
  };
  if (worker < kQHeads + kKVHeads) {
    const bool query = worker < kQHeads;
    const int head = query ? worker : worker - kQHeads;
    const int first = query ? 2 * head * kHeadSize : 2 * kQWidth + head * kHeadSize;
    alignas(64) T input[kHeadSize];
    for (int col = 0; col < kHeadSize; col += kTile) {
      project(first + col, input + col);
    }
    normalize_rotate(input, (query ? q : k) + head * kHeadSize, query);
    if (query) {
      project_gate_v(worker);
    }
    return;
  }
  const int group = worker - (kQHeads + kKVHeads);  // 0..13
  const int first_tile = kQHeads + 4 * group;
  for (int tile = first_tile; tile < first_tile + 4; ++tile) {
    project_gate_v(tile);
  }
}

// Balanced lossless worker: 144 32-column halves across 32 workers.
// Q/K workers compute their complete head (8 halves + norm) plus 1 half;
// the other 14 workers each compute 9 halves of the gate/V pool.
template <typename T, typename Project, typename Project32,
          typename NormalizeRotate>
inline void run_worker_lossless(int worker, Project project, Project32 project32,
                                NormalizeRotate normalize_rotate,
                                T* q, T* k, T* v, T* gate) {
  constexpr int kHalfTile = kTile / 2;
  constexpr int kHalfWidth = kQWidth / kHalfTile;  // 128 gate halves
  const auto project_gate_v_half = [&](int half) {
    const int col = half * kHalfTile;
    if (half < kHalfWidth) {
      const int source =
          (2 * (col / kHeadSize) + 1) * kHeadSize + col % kHeadSize;
      project32(source, gate + col);
    } else {
      const int value = col - kQWidth;
      project32(2 * kQWidth + kKVWidth + value, v + value);
    }
  };
  if (worker < kQHeads + kKVHeads) {
    const bool query = worker < kQHeads;
    const int head = query ? worker : worker - kQHeads;
    const int first = query ? 2 * head * kHeadSize : 2 * kQWidth + head * kHeadSize;
    alignas(64) T input[kHeadSize];
    for (int col = 0; col < kHeadSize; col += kTile) {
      project(first + col, input + col);
    }
    normalize_rotate(input, (query ? q : k) + head * kHeadSize, query);
    project_gate_v_half(worker);
    return;
  }
  const int group = worker - (kQHeads + kKVHeads);
  const int first_half = kQHeads + kKVHeads + 9 * group;
  for (int i = 0; i < 9; ++i) project_gate_v_half(first_half + i);
}

}  // namespace vllm::riscv::qwen_decode_qkv
