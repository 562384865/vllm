// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#if defined(__riscv_zvfbfwma)

#include <riscv_vector.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cpu/riscv/packed_bf16.h"

namespace vllm::riscv {

// Single row, 64-column source tiles, and a K dimension divisible by 256.
class LosslessBf16Gemv {
 public:
  LosslessBf16Gemv(int64_t k, int64_t n) : k_(k), halves_(n / kLanes) {}

  void pack_tile(const uint16_t* weight, int64_t col) {
    const uint16_t* tile = weight + col * k_;
    pack_half(tile, halves_[col / kLanes]);
    pack_half(tile + kLanes, halves_[col / kLanes + 1]);
  }

  void pack_moe_tile(const uint16_t* weight, int64_t col) {
    const uint16_t* tile = weight + col * k_;
    pack_half<16>(tile, halves_[col / kLanes]);
    pack_half<16>(tile + kLanes * k_, halves_[col / kLanes + 1]);
  }

  void pack_rowmajor_tile(const uint16_t* weight, int64_t col) {
    const auto s0 = [&](int64_t row, int64_t lane) {
      return weight + (col + lane) * k_ + row;
    };
    pack_half_source(s0, halves_[col / kLanes], 1);
    const auto s1 = [&](int64_t row, int64_t lane) {
      return weight + (col + kLanes + lane) * k_ + row;
    };
    pack_half_source(s1, halves_[col / kLanes + 1], 1);
  }

  void project_tile_to(const uint16_t* input, int64_t col, uint16_t* out) const {
    alignas(64) float scratch[kPackTile];
    const auto* x = reinterpret_cast<const __bf16*>(input);
    project_half(x, halves_[col / kLanes], scratch);
    project_half(x, halves_[col / kLanes + 1], scratch + kLanes);
    store_bf16_output(scratch, kPackTile, {}, out);
  }

  void project_tile(const uint16_t* input, int64_t col, uint16_t* out) const {
    project_tile_to(input, col, out + col);
  }

  void project_tile32_to(const uint16_t* input, int64_t col, uint16_t* out) const {
    alignas(64) float scratch[kLanes];
    const auto* x = reinterpret_cast<const __bf16*>(input);
    project_half(x, halves_[col / kLanes], scratch);
    store_bf16_output(scratch, kLanes, {}, out);
  }

  void project_tile_moe(const uint16_t* input, int64_t col, float* out) const {
    const auto* x = reinterpret_cast<const __bf16*>(input);
    project_half<true>(x, halves_[col / kLanes], out);
    project_half<true>(x, halves_[col / kLanes + 1], out + kLanes);
  }

  void project_tile32_moe(const uint16_t* input, int64_t col, float* out) const {
    const auto* x = reinterpret_cast<const __bf16*>(input);
    project_half<true>(x, halves_[col / kLanes], out);
  }

  int64_t payload_bytes() const {
    int64_t bytes = 0;
    for (const auto& half : halves_) bytes += half.headers.size() + half.payload.size();
    return bytes;
  }

  void finish_pack() {}

  // Reconstruct the original prepacked BF16 layout for a 64-output tile.
  void unpack_tile(uint16_t* dst, int64_t col) const {
    unpack_half(halves_[col / kLanes], dst + col * k_);
    unpack_half(halves_[col / kLanes + 1], dst + (col + kLanes) * k_);
  }

 private:
  static constexpr int kLanes = 32;
  static constexpr int kBlockRows = 16;
  static constexpr uint8_t kRaw = 255;
  static constexpr int kBaseCount = 121;
  static constexpr auto kHighBytes = [] {
    std::array<std::array<uint8_t, kLanes>, kBaseCount> result{};
    for (int base = 0; base < kBaseCount; ++base) {
      for (int code = 0; code < 16; ++code) {
        result[base][code] = (base + (code & 7)) | ((code & 8) << 4);
      }
    }
    return result;
  }();

  struct HalfTile {
    std::vector<uint8_t> headers;
    std::vector<uint8_t> payload;
  };

  template <int SourceTile = kPackTile>
  void pack_half(const uint16_t* input, HalfTile& half) const {
    const auto source = [&](int64_t row, int lane) {
      return input + (lane / SourceTile) * SourceTile * k_ +
             row * SourceTile + lane % SourceTile;
    };
    constexpr int width = SourceTile < kLanes ? SourceTile : kLanes;
    pack_half_source(source, half, width);
  }

  template <typename SourceFn>
  void pack_half_source(const SourceFn& source, HalfTile& half,
                        int contiguous_width) const {
    std::array<int, 128> histogram{};
    for (int64_t row = 0; row < k_; ++row) {
      for (int lane = 0; lane < kLanes; ++lane) {
        ++histogram[(*source(row, lane) >> 8) & 127];
      }
    }
    int base = 0;
    int count = 0;
    for (int hi = 0; hi < 8; ++hi) count += histogram[hi];
    int best = count;
    for (int i = 1; i < kBaseCount; ++i) {
      count += histogram[i + 7] - histogram[i - 1];
      if (count > best) {
        base = i;
        best = count;
      }
    }

    half.headers.resize(k_ / kBlockRows);
    size_t bytes = 0;
    for (int64_t row = 0; row < k_; row += kBlockRows) {
      bool fits = true;
      for (int r = 0; r < kBlockRows && fits; ++r) {
        for (int lane = 0; lane < kLanes; ++lane) {
          const auto exponent = (*source(row + r, lane) >> 8) & 127;
          fits &= static_cast<unsigned>(exponent - base) < 8;
        }
      }
      half.headers[row / kBlockRows] = fits ? base : kRaw;
      bytes += kBlockRows * kLanes * (fits ? 3 : 4) / 2;
    }
    half.payload.resize(bytes);
    auto* dst = half.payload.data();
    const auto code = [&](uint16_t bits) {
      return (((bits >> 8) & 127) - base) | ((bits >> 12) & 8);
    };
    for (int64_t row = 0; row < k_; row += kBlockRows) {
      if (half.headers[row / kBlockRows] == kRaw) {
        if (contiguous_width > 1) {
          for (int r = 0; r < kBlockRows; ++r) {
            for (int lane = 0; lane < kLanes; lane += contiguous_width) {
              std::memcpy(dst + lane * sizeof(uint16_t), source(row + r, lane),
                          contiguous_width * sizeof(uint16_t));
            }
            dst += kLanes * sizeof(uint16_t);
          }
        } else {
          auto* dst16 = reinterpret_cast<uint16_t*>(dst);
          for (int r = 0; r < kBlockRows; ++r) {
            for (int lane = 0; lane < kLanes; ++lane) {
              dst16[lane] = *source(row + r, lane);
            }
            dst16 += kLanes;
          }
          dst = reinterpret_cast<uint8_t*>(dst16);
        }
        continue;
      }
      // Two low-byte rows and one vector holding their paired high-byte codes.
      for (int r = 0; r < kBlockRows; r += 2) {
        for (int lane = 0; lane < kLanes; ++lane) {
          const uint16_t first = *source(row + r, lane);
          const uint16_t second = *source(row + r + 1, lane);
          dst[lane] = static_cast<uint8_t>(first);
          dst[kLanes + lane] = static_cast<uint8_t>(second);
          dst[2 * kLanes + lane] = code(first) | (code(second) << 4);
        }
        dst += 3 * kLanes;
      }
    }
  }

  static vuint16m4_t decode(vuint8m2_t low, vuint8m2_t codes, vuint8m2_t table) {
    const auto high = __riscv_vrgather_vv_u8m2(table, codes, kLanes);
#if defined(__riscv_zvbb)
    const auto top = __riscv_vwsll_vx_u16m4(high, 8, kLanes);
#else
    const auto top = __riscv_vsll_vx_u16m4(
        __riscv_vzext_vf2_u16m4(high, kLanes), 8, kLanes);
#endif
    return __riscv_vwaddu_wv_u16m4(top, low, kLanes);
  }

  void unpack_half(const HalfTile& half, uint16_t* group0) const {
    uint16_t* target0 = group0;
    uint16_t* target1 = group0 + 16 * k_;
    uint8_t table_base = kRaw;
    for (const uint8_t header : half.headers) {
      if (header != kRaw) {
        table_base = header;
        break;
      }
    }
    const auto table = __riscv_vle8_v_u8m2(
        kHighBytes[table_base == kRaw ? 0 : table_base].data(), kLanes);
    const uint8_t* payload = half.payload.data();
    for (int64_t row = 0; row < k_; row += kBlockRows) {
      const uint8_t base = half.headers[row / kBlockRows];
      if (base == kRaw) {
        for (int i = 0; i < kBlockRows; ++i) {
          const auto* src = reinterpret_cast<const uint16_t*>(payload);
          std::memcpy(target0 + (row + i) * 16, src, 16 * sizeof(uint16_t));
          std::memcpy(target1 + (row + i) * 16, src + 16,
                      16 * sizeof(uint16_t));
          payload += kLanes * sizeof(uint16_t);
        }
        continue;
      }
      for (int i = 0; i < kBlockRows; i += 2) {
        const auto bits =
            __riscv_vle8_v_u8m2(payload + 2 * kLanes, kLanes);
        const auto w0 = decode(
            __riscv_vle8_v_u8m2(payload, kLanes),
            __riscv_vand_vx_u8m2(bits, 15, kLanes), table);
        const auto w1 = decode(
            __riscv_vle8_v_u8m2(payload + kLanes, kLanes),
            __riscv_vsrl_vx_u8m2(bits, 4, kLanes), table);
        alignas(64) uint16_t tmp0[kLanes];
        alignas(64) uint16_t tmp1[kLanes];
        __riscv_vse16_v_u16m4(tmp0, w0, kLanes);
        __riscv_vse16_v_u16m4(tmp1, w1, kLanes);
        std::memcpy(target0 + (row + i) * 16, tmp0,
                    16 * sizeof(uint16_t));
        std::memcpy(target1 + (row + i) * 16, tmp0 + 16,
                    16 * sizeof(uint16_t));
        std::memcpy(target0 + (row + i + 1) * 16, tmp1,
                    16 * sizeof(uint16_t));
        std::memcpy(target1 + (row + i + 1) * 16, tmp1 + 16,
                    16 * sizeof(uint16_t));
        payload += 3 * kLanes;
      }
    }
  }

  template <bool FullK = false>
  void project_half(const __bf16* input, const HalfTile& packed, float* out) const {
    const auto* payload = packed.payload.data();
    uint8_t table_base = kRaw;
    for (const uint8_t header : packed.headers) {
      if (header != kRaw) {
        table_base = header;
        break;
      }
    }
    const auto table = __riscv_vle8_v_u8m2(
        kHighBytes[table_base == kRaw ? 0 : table_base].data(), kLanes);
    auto sum = __riscv_vfmv_v_f_f32m8(0.0f, kLanes);
    const int64_t segment = FullK ? k_ : k_ / 16;
    for (int64_t row = 0; row < k_; row += segment) {
      auto part = __riscv_vfmv_v_f_f32m8(0.0f, kLanes);
      for (int64_t k = row; k < row + segment; k += kBlockRows) {
        const auto base = packed.headers[k / kBlockRows];
        if (base == kRaw) {
          const auto* raw = reinterpret_cast<const __bf16*>(payload);
          for (int i = 0; i < kBlockRows; ++i) {
            const auto w = __riscv_vle16_v_bf16m4(raw + i * kLanes, kLanes);
            part = __riscv_vfwmaccbf16_vf_f32m8(part, input[k + i], w, kLanes);
          }
          payload += kBlockRows * kLanes * sizeof(uint16_t);
        } else {
          for (int i = 0; i < kBlockRows; i += 2) {
            const auto bits = __riscv_vle8_v_u8m2(payload + 2 * kLanes, kLanes);
            const auto w0 = decode(__riscv_vle8_v_u8m2(payload, kLanes),
                                   __riscv_vand_vx_u8m2(bits, 15, kLanes), table);
            const auto w1 = decode(__riscv_vle8_v_u8m2(payload + kLanes, kLanes),
                                   __riscv_vsrl_vx_u8m2(bits, 4, kLanes), table);
            part = __riscv_vfwmaccbf16_vf_f32m8(
                part, input[k + i], __riscv_vreinterpret_v_u16m4_bf16m4(w0), kLanes);
            part = __riscv_vfwmaccbf16_vf_f32m8(
                part, input[k + i + 1], __riscv_vreinterpret_v_u16m4_bf16m4(w1), kLanes);
            payload += 3 * kLanes;
          }
        }
      }
      if constexpr (FullK) {
        sum = part;
      } else {
        sum = __riscv_vfadd_vv_f32m8(sum, part, kLanes);
      }
    }
    __riscv_vse32_v_f32m8(out, sum, kLanes);
  }

  const int64_t k_;
  std::vector<HalfTile> halves_;
};

}  // namespace vllm::riscv
#endif
