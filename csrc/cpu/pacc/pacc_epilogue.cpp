// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "pacc_epilogue.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <c10/util/Half.h>

#if defined(__riscv_v)
#include <riscv_vector.h>
#include "cpu/cpu_types_riscv.hpp"
#endif
#if defined(__riscv_zvfbfmin)
#include "cpu/riscv/swiglu.h"
#endif

namespace vllm_pacc {
namespace {

#if defined(__riscv_v)
inline size_t vl_f32m8(size_t n) { return __riscv_vsetvl_e32m8(n); }

inline vfloat32m8_t load_f32m8(const float* p, size_t vl) {
  return __riscv_vle32_v_f32m8(p, vl);
}
#endif

}  // namespace

void epilogue_bf16(
    const float* c,
    const float* bias,
    uint16_t* out,
    int64_t m,
    int64_t n) {
  for (int64_t i = 0; i < m; ++i) {
    const float* src = c + i * n;
    uint16_t* dst = out + i * n;
    int64_t j = 0;
#if defined(__riscv_v)
    for (; j < n;) {
      const size_t vl = vl_f32m8(static_cast<size_t>(n - j));
      vfloat32m8_t value = load_f32m8(src + j, vl);
      if (bias != nullptr) {
        value = __riscv_vfadd_vv_f32m8(
            value, load_f32m8(bias + j, vl), vl);
      }
      const vbfloat16m4_t packed =
          __riscv_vfncvtbf16_f_f_w_bf16m4(value, vl);
      __riscv_vse16_v_bf16m4(
          reinterpret_cast<__bf16*>(dst + j), packed, vl);
      j += static_cast<int64_t>(vl);
    }
#else
    for (; j < n; ++j) {
      const float value = src[j] + (bias ? bias[j] : 0.0f);
      uint32_t raw;
      std::memcpy(&raw, &value, sizeof(raw));
      raw += 0x7fffu + ((raw >> 16) & 1u);
      dst[j] = static_cast<uint16_t>(raw >> 16);
    }
#endif
  }
}

void epilogue_f16(
    const float* c,
    const float* bias,
    uint16_t* out,
    int64_t m,
    int64_t n) {
  for (int64_t i = 0; i < m; ++i) {
    const float* src = c + i * n;
    uint16_t* dst = out + i * n;
    int64_t j = 0;
#if defined(__riscv_v)
    for (; j < n;) {
      const size_t vl = vl_f32m8(static_cast<size_t>(n - j));
      vfloat32m8_t value = load_f32m8(src + j, vl);
      if (bias != nullptr) {
        value = __riscv_vfadd_vv_f32m8(
            value, load_f32m8(bias + j, vl), vl);
      }
      const vfloat16m4_t packed = __riscv_vfncvt_f_f_w_f16m4(value, vl);
      __riscv_vse16_v_f16m4(
          reinterpret_cast<_Float16*>(dst + j), packed, vl);
      j += static_cast<int64_t>(vl);
    }
#else
    for (; j < n; ++j) {
      const at::Half half(src[j] + (bias ? bias[j] : 0.0f));
      std::memcpy(&dst[j], &half, sizeof(dst[j]));
    }
#endif
  }
}

void epilogue_f32(
    const float* c,
    const float* bias,
    float* out,
    int64_t m,
    int64_t n) {
  for (int64_t i = 0; i < m; ++i) {
    const float* src = c + i * n;
    float* dst = out + i * n;
    int64_t j = 0;
#if defined(__riscv_v)
    for (; j < n;) {
      const size_t vl = vl_f32m8(static_cast<size_t>(n - j));
      vfloat32m8_t value = load_f32m8(src + j, vl);
      if (bias != nullptr) {
        value = __riscv_vfadd_vv_f32m8(
            value, load_f32m8(bias + j, vl), vl);
      }
      __riscv_vse32_v_f32m8(dst + j, value, vl);
      j += static_cast<int64_t>(vl);
    }
#else
    for (; j < n; ++j) {
      dst[j] = src[j] + (bias ? bias[j] : 0.0f);
    }
#endif
  }
}

void swiglu_f32(
    int64_t n,
    const float* gate,
    const float* up,
    float* out) {
  for (int64_t i = 0; i < n; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
}

void swiglu_bf16(int64_t n, const float* gate, const float* up, uint16_t* out) {
  constexpr int64_t lanes = 16;
  int64_t i = 0;
#if defined(__riscv_zvfbfmin)
  i = vllm::riscv::swiglu_bf16_rvv(n, gate, up, out, [&](int64_t col) {
    float exact;
    swiglu_f32(1, gate + col, up + col, &exact);
    epilogue_bf16(&exact, nullptr, out + col, 1, 1);
  });
#endif
  for (; i < n; i += lanes) {
    const int64_t count = std::min(lanes, n - i);
    float scratch[lanes];
    swiglu_f32(count, gate + i, up + i, scratch);
    epilogue_bf16(scratch, nullptr, out + i, 1, count);
  }
}

void add_f32(
    int64_t n,
    float* dst,
    const float* a,
    const float* b) {
  int64_t i = 0;
#if defined(__riscv_v)
  for (; i < n;) {
    const size_t vl = vl_f32m8(static_cast<size_t>(n - i));
    __riscv_vse32_v_f32m8(
        dst + i,
        __riscv_vfadd_vv_f32m8(
            load_f32m8(a + i, vl), load_f32m8(b + i, vl), vl),
        vl);
    i += static_cast<int64_t>(vl);
  }
#else
  for (; i < n; ++i) {
    dst[i] = a[i] + b[i];
  }
#endif
}

}  // namespace vllm_pacc
