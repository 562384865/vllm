// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <array>
#include <cmath>

namespace vllm::riscv::sigmoid_lut {

inline constexpr int kStepsPerUnit = 128;
inline constexpr int kMaxInput = 16;
inline constexpr int kRadius = kMaxInput * kStepsPerUnit;
inline constexpr unsigned kMidpointGuard = 512;

inline const auto& table() {
  static const auto values = [] {
    std::array<float, 2 * kRadius + 1> result;
    for (int j = -kRadius; j <= kRadius; ++j) {
      const float x = static_cast<float>(j) / kStepsPerUnit;
      result[j + kRadius] = 1.0f / (1.0f + std::exp(-x));
    }
    return result;
  }();
  return values;
}

}  // namespace vllm::riscv::sigmoid_lut
