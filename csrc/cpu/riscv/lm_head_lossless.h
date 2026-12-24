// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <memory>

namespace vllm::riscv {

struct Bias;

// Lossless row-major [rows, k] BF16 weight with paired O(1) decode matching
// dot_four_bf16's 16-lane FP32 accumulation.
class LosslessRowMajorHead {
 public:
  LosslessRowMajorHead(int64_t rows, int64_t k);
  ~LosslessRowMajorHead();
  LosslessRowMajorHead(const LosslessRowMajorHead&) = delete;
  LosslessRowMajorHead& operator=(const LosslessRowMajorHead&) = delete;

  // Returns logical read bytes used by decode (headers + compressed payload).
  int64_t pack(const uint16_t* weight);
  int64_t payload_bytes() const { return payload_bytes_; }
  int64_t storage_bytes() const { return storage_bytes_; }
  int64_t rows() const { return rows_; }
  int64_t k() const { return k_; }

  void dot_four(const uint16_t* common, int64_t row, int64_t k, Bias bias,
                uint16_t* out) const;

 private:
  struct Block;
  int64_t rows_ = 0;
  int64_t k_ = 0;
  int64_t payload_bytes_ = 0;
  int64_t storage_bytes_ = 0;
  std::unique_ptr<Block[]> blocks_;
};

bool lm_head_lossless_supported(int64_t rows, int64_t k);

}  // namespace vllm::riscv
