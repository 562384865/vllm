// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "pacc_fa.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#include <torch/all.h>

#include <riscv_vector.h>

#include "device_runtime.h"
#include "local_pack/pacc_pack.h"
#include "pacc_context.h"

namespace vllm_pacc {
namespace {

constexpr int64_t kHeadDim = 256;
constexpr int64_t kMaxQ = 1024;
constexpr int64_t kMaxKV = 1024;
constexpr int64_t kTile = 64;
constexpr int64_t kCacheLineF32 = 16;
constexpr int64_t kMaxSeq = 262144;
// Must match run_fa_gemm_v3's per-slot scratch stride calculation.
constexpr int64_t kWdataStrideFloats =
    kMaxQ * kHeadDim + 2 * kMaxQ * kMaxKV + kMaxQ * kHeadDim +
    kMaxKV * kHeadDim + kMaxKV * kHeadDim + 2 * kMaxQ +
    kMaxQ * kMaxKV + kCacheLineF32;
constexpr size_t kWdataStrideBytes =
    static_cast<size_t>(kWdataStrideFloats) * sizeof(float);
constexpr int kMaxSlots = 4;

struct FaWorkspace {
  void* slots[kMaxSlots] = {};
  size_t slot_count = 0;
  void* v_stage = nullptr;
  size_t v_stage_bytes = 0;
  void* k_stage = nullptr;
  size_t k_stage_bytes = 0;
  int64_t mask_t[kMaxSlots] = {-1, -1, -1, -1};
  std::mutex mutex;

  ~FaWorkspace() {
    for (int i = 0; i < slot_count; ++i) {
      std::free(slots[i]);
    }
    std::free(v_stage);
    std::free(k_stage);
  }

  bool init(size_t count) {
    if (slot_count >= count) return true;
    for (size_t i = slot_count; i < count; ++i) {
      if (posix_memalign(&slots[i], 64, kWdataStrideBytes) != 0 ||
          !slots[i]) {
        return false;
      }
      std::memset(slots[i], 0, kWdataStrideBytes);
    }
    slot_count = count;
    return true;
  }

  bool ensure_v_stage(size_t bytes) {
    if (bytes <= v_stage_bytes) return true;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes) != 0 || !ptr) return false;
    std::free(v_stage);
    v_stage = ptr;
    v_stage_bytes = bytes;
    return true;
  }

  bool ensure_k_stage(size_t bytes) {
    if (bytes <= k_stage_bytes) return true;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes) != 0 || !ptr) return false;
    std::free(k_stage);
    k_stage = ptr;
    k_stage_bytes = bytes;
    return true;
  }
};

FaWorkspace& fa_workspace() {
  static FaWorkspace workspace;
  return workspace;
}

inline void bf16_to_f16_row(const uint16_t* src, size_t n, uint16_t* dst) {
  size_t i = 0;
#if defined(__riscv_zvfbfmin)
  for (; i < n;) {
    const size_t vl = __riscv_vsetvl_e16m2(n - i);
    const auto bf = __riscv_vle16_v_bf16m2(
        reinterpret_cast<const __bf16*>(src + i), vl);
    const auto f = __riscv_vfwcvtbf16_f_f_v_f32m4(bf, vl);
    const auto h = __riscv_vfncvt_f_f_w_f16m2(f, vl);
    __riscv_vse16_v_f16m2(reinterpret_cast<_Float16*>(dst + i), h, vl);
    i += vl;
  }
#else
  for (; i < n; ++i) {
    const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    _Float16 h = static_cast<_Float16>(f);
    std::memcpy(dst + i, &h, sizeof(uint16_t));
  }
#endif
}

void pack_f16_blocks(const uint16_t* src, int64_t row_stride, int64_t rows,
                     int64_t cols, uint16_t* dst, int64_t padded_rows) {
  // dst follows the PACC packed A/B layout [ceil(rows/64)][cols][64].
  const int64_t blocks = (padded_rows + kTile - 1) / kTile;
  thread_local std::vector<uint16_t> tmp;
  tmp.resize(static_cast<size_t>(kTile * cols));
  for (int64_t b = 0; b < blocks; ++b) {
    const int64_t row0 = b * kTile;
    const int64_t valid = std::max<int64_t>(
        0, std::min<int64_t>(kTile, rows - row0));
    for (int64_t r = 0; r < valid; ++r) {
      bf16_to_f16_row(src + (row0 + r) * row_stride,
                      static_cast<size_t>(cols),
                      tmp.data() + r * cols);
    }
    if (valid < kTile) {
      std::memset(tmp.data() + valid * cols, 0,
                  static_cast<size_t>((kTile - valid) * cols) *
                      sizeof(uint16_t));
    }
    pacc_transpose_e16_zve32x(
        static_cast<size_t>(kTile), static_cast<size_t>(cols), tmp.data(),
        static_cast<size_t>(cols), dst + b * cols * kTile,
        static_cast<size_t>(kTile));
  }
}

void f32_row_to_bf16(const float* src, float scale, size_t n, uint16_t* dst) {
  size_t i = 0;
  for (; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m8(n - i);
    auto v = __riscv_vle32_v_f32m8(src + i, vl);
    v = __riscv_vfmul_vf_f32m8(v, scale, vl);
    const auto packed = __riscv_vfncvtbf16_f_f_w_bf16m4(v, vl);
    __riscv_vse16_v_bf16m4(reinterpret_cast<__bf16*>(dst + i), packed, vl);
    i += vl;
  }
}

inline int64_t round_up_tile(int64_t n) {
  return (n + kTile - 1) / kTile * kTile;
}

}  // namespace

bool fa_is_available() { return ensure_context() && context().fd_count > 0; }

bool fa_forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                const std::optional<at::Tensor>& mask,
                const std::optional<at::Tensor>& sinks, double scale,
                bool causal, at::Tensor& out) {
  if (!ensure_context() || context().fd_count <= 0 ||
      context().quarantined.load()) {
    return false;
  }
  Context& ctx = context();
  if (q.dim() != 3 || k.dim() != 3 || v.dim() != 3 ||
      q.scalar_type() != at::kBFloat16 ||
      k.scalar_type() != at::kBFloat16 ||
      v.scalar_type() != at::kBFloat16 ||
      out.scalar_type() != at::kBFloat16) {
    return false;
  }
  if (mask.has_value() || sinks.has_value() || !causal) return false;
  if (!q.is_cpu() || !k.is_cpu() || !v.is_cpu() || !out.is_cpu()) return false;

  const int64_t T = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t Hkv = k.size(1);
  if (T <= 0 || T > kMaxSeq || Hq <= 0 || Hkv <= 0 || Hq % Hkv != 0 ||
      q.size(2) != kHeadDim || k.size(2) != kHeadDim ||
      v.size(2) != kHeadDim || k.size(0) != T || v.size(0) != T ||
      v.size(1) != Hkv || out.size(0) != T || out.size(1) != Hq ||
      out.size(2) != kHeadDim || q.stride(2) != 1 || k.stride(2) != 1 ||
      v.stride(2) != 1 || out.stride(2) != 1 || out.stride(1) != kHeadDim ||
      out.stride(0) != Hq * kHeadDim) {
    return false;
  }
  const int64_t q_stride_t = q.stride(0);
  const int64_t q_stride_h = q.stride(1);
  const int64_t k_stride_t = k.stride(0);
  const int64_t k_stride_h = k.stride(1);
  const int64_t v_stride_t = v.stride(0);
  const int64_t v_stride_h = v.stride(1);

  const int64_t lanes = std::min<int64_t>({ctx.fd_count, kMaxSlots, Hq});
  std::lock_guard<std::mutex> workspace_lock(fa_workspace().mutex);
  if (!fa_workspace().init(static_cast<size_t>(lanes))) {
    return false;
  }
  const size_t v_elems = static_cast<size_t>(Hkv * T * kHeadDim);
  if (!fa_workspace().ensure_v_stage(v_elems * sizeof(uint16_t))) {
    return false;
  }
  auto* runtime = device_runtime();
  if (!runtime) return false;
  std::unique_lock<std::mutex> call_lock(runtime->call_mutex);

  auto* v_stage = static_cast<uint16_t*>(fa_workspace().v_stage);
  const auto* v_data = reinterpret_cast<const uint16_t*>(v.const_data_ptr());
  for (int64_t kvh = 0; kvh < Hkv; ++kvh) {
    for (int64_t t = 0; t < T; ++t) {
      bf16_to_f16_row(
          v_data + t * v_stride_t + kvh * v_stride_h,
          static_cast<size_t>(kHeadDim),
          v_stage + (static_cast<size_t>(kvh) * T + t) * kHeadDim);
    }
  }

  std::atomic<bool> failed{false};
  const auto* q_data = reinterpret_cast<const uint16_t*>(q.const_data_ptr());
  const auto* k_data = reinterpret_cast<const uint16_t*>(k.const_data_ptr());
  auto* out_data = reinterpret_cast<uint16_t*>(out.mutable_data_ptr());
  const bool single_tile = T <= kMaxQ;
  const int64_t k_blocks_full = (T + kTile - 1) / kTile;
  uint16_t* k_stage = nullptr;
  if (!single_tile) {
    const size_t k_cache_bytes =
        static_cast<size_t>(Hkv * k_blocks_full * kHeadDim * kTile) *
        sizeof(uint16_t);
    if (!fa_workspace().ensure_k_stage(k_cache_bytes)) return false;
    k_stage = static_cast<uint16_t*>(fa_workspace().k_stage);
    for (int64_t kvh = 0; kvh < Hkv; ++kvh) {
      pack_f16_blocks(
          k_data + kvh * k_stride_h, k_stride_t, T, kHeadDim,
          k_stage + static_cast<size_t>(kvh * k_blocks_full * kHeadDim * kTile),
          k_blocks_full * kTile);
    }
  }
  if (!single_tile) {
    for (int i = 0; i < kMaxSlots; ++i) {
      fa_workspace().mask_t[i] = -1;
    }
  }
  const int64_t heads_per_lane = (Hq + lanes - 1) / lanes;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  auto job = [&](int lane) -> bool {
    if (lane >= lanes) return true;
    const int fd = ctx.fds[lane];
    auto* slot = static_cast<uint8_t*>(fa_workspace().slots[lane]);
    auto* q_pack = reinterpret_cast<uint16_t*>(slot);
    const size_t qk_offset =
        static_cast<size_t>(kMaxQ * kHeadDim) * sizeof(float);
    const size_t mask_offset =
        qk_offset + static_cast<size_t>(kMaxQ * kMaxKV) * sizeof(float);
    const size_t vkq_offset =
        mask_offset + static_cast<size_t>(kMaxQ * kMaxKV) * sizeof(float);
    const size_t v32_offset =
        vkq_offset + static_cast<size_t>(kMaxQ * kHeadDim) * sizeof(float);
    auto* mask_ptr = reinterpret_cast<float*>(slot + mask_offset);
    auto* vkq_ptr = reinterpret_cast<float*>(slot + vkq_offset);
    auto* k_pack = reinterpret_cast<uint16_t*>(
        slot + v32_offset +
        static_cast<size_t>(kMaxKV * kHeadDim) * sizeof(float));
    const size_t m_offset =
        v32_offset +
        static_cast<size_t>(kMaxKV * kHeadDim + kMaxKV * kHeadDim) *
            sizeof(float);
    auto* m_ptr = reinterpret_cast<float*>(slot + m_offset);
    auto* s_ptr = m_ptr + kMaxQ;

    const int64_t h_begin = lane * heads_per_lane;
    const int64_t h_end = std::min<int64_t>(Hq, h_begin + heads_per_lane);
    thread_local std::vector<uint16_t> qtmp;
    int64_t packed_kvh = -1;
    for (int64_t h = h_begin; h < h_end && !failed.load(); ++h) {
      const int64_t kvh = h * Hkv / Hq;
      for (int64_t q0 = 0; q0 < T && !failed.load(); q0 += kMaxQ) {
        const int64_t q_rows = std::min<int64_t>(kMaxQ, T - q0);
        const int64_t q_blocks = (q_rows + kTile - 1) / kTile;
        qtmp.resize(static_cast<size_t>(kTile * kHeadDim));
        for (int64_t b = 0; b < q_blocks; ++b) {
          const int64_t row0 = b * kTile;
          const int64_t valid = std::min<int64_t>(kTile, q_rows - row0);
          for (int64_t r = 0; r < valid; ++r) {
            bf16_to_f16_row(
                q_data + (q0 + row0 + r) * q_stride_t + h * q_stride_h,
                static_cast<size_t>(kHeadDim),
                qtmp.data() + r * kHeadDim);
          }
          if (valid < kTile) {
            std::memset(qtmp.data() + valid * kHeadDim, 0,
                        static_cast<size_t>((kTile - valid) * kHeadDim) *
                            sizeof(uint16_t));
          }
          pacc_transpose_e16_zve32x(
              static_cast<size_t>(kTile), static_cast<size_t>(kHeadDim),
              qtmp.data(), static_cast<size_t>(kHeadDim),
              q_pack + b * kHeadDim * kTile,
              static_cast<size_t>(kTile));
        }
        for (int64_t t = 0; t < q_rows; ++t) {
          m_ptr[t] = neg_inf;
          s_ptr[t] = 0.0f;
        }
        std::memset(vkq_ptr, 0,
                    static_cast<size_t>(q_rows * kHeadDim) * sizeof(float));

        const int64_t kv_end = q0 + q_rows;
        for (int64_t k0 = 0; k0 < kv_end && !failed.load(); k0 += kMaxKV) {
          const int64_t kv_len = std::min<int64_t>(kMaxKV, T - k0);
          const int64_t kv_pad = round_up_tile(kv_len);
          const bool need_mask =
              kv_pad != kv_len || (k0 + kv_len - 1 > q0);
          if (single_tile) {
            if (packed_kvh != kvh) {
              pack_f16_blocks(
                  k_data + kvh * k_stride_h, k_stride_t, T, kHeadDim,
                  k_pack, kv_pad);
              packed_kvh = kvh;
            }
          } else {
            const uint16_t* src_k =
                k_stage + static_cast<size_t>(
                              kvh * k_blocks_full * kHeadDim * kTile) +
                static_cast<size_t>((k0 / kTile) * kHeadDim * kTile);
            std::memcpy(k_pack, src_k,
                        static_cast<size_t>((kv_pad / kTile) * kHeadDim *
                                            kTile) *
                            sizeof(uint16_t));
          }
          if (need_mask) {
            const bool reuse_mask =
                single_tile && fa_workspace().mask_t[lane] == T;
            if (!reuse_mask) {
              std::fill(mask_ptr, mask_ptr + q_rows * kv_pad, neg_inf);
              for (int64_t t = 0; t < q_rows; ++t) {
                const int64_t qg = q0 + t;
                const int64_t last =
                    std::min<int64_t>(kv_len - 1, qg - k0);
                if (last >= 0) {
                  std::fill(mask_ptr + t * kv_pad,
                            mask_ptr + t * kv_pad + last + 1, 0.0f);
                }
              }
              if (single_tile) {
                fa_workspace().mask_t[lane] = T;
              }
            }
          }
          pacc_arg_fa_t arg{};
          arg.gemm.scale = static_cast<float>(scale);
          arg.gemm.tile_q_size = static_cast<int32_t>(q_rows);
          arg.gemm.tile_kv_size = static_cast<int32_t>(kv_pad);
          arg.gemm.tile_kv_tile = static_cast<int32_t>(kv_len);
          arg.gemm.tile_qtile = static_cast<int32_t>(q_rows);
          arg.gemm.tile_cross = need_mask ? 1 : 0;
          arg.gemm.tile_index = 0;
          arg.gemm.qtile_offset = 0;
          arg.gemm.nbv1 =
              static_cast<int64_t>(kHeadDim * sizeof(uint16_t));
          arg.gemm.iv2 = 0;
          arg.gemm.nbv2 = 0;
          arg.gemm.iv3 = 0;
          arg.gemm.nbv3 = 0;
          arg.gemm.dk = static_cast<int32_t>(kHeadDim);
          arg.gemm.dv = static_cast<int32_t>(kHeadDim);
          arg.gemm.cache_line_size_f32 = static_cast<int32_t>(kCacheLineF32);
          arg.gemm.max_q_tile_sz = static_cast<int32_t>(kMaxQ);
          arg.gemm.max_kv_tile_sz = static_cast<int32_t>(kMaxKV);
          arg.gemm.tile_ir = 0;
          arg.gemm.ir = 0;
          arg.gemm.ic = static_cast<int32_t>(k0);
          arg.wdata = slot;
          arg.wsize = kWdataStrideBytes;
          arg.vdata =
              v_stage + static_cast<size_t>(kvh) * T * kHeadDim;
          arg.vsize =
              static_cast<uint64_t>(T * kHeadDim * sizeof(uint16_t));
          arg.ith = 0;
          arg.pacc_fd = fd;
          if (do_pacc_fa_gemm_s1(&arg) != paccSuccess) {
            failed.store(true);
            break;
          }
        }
        if (failed.load()) break;
        for (int64_t t = 0; t < q_rows; ++t) {
          const float sum = s_ptr[t];
          const float inv =
              (sum > 0.0f && std::isfinite(sum)) ? 1.0f / sum : 0.0f;
          f32_row_to_bf16(
              vkq_ptr + t * kHeadDim, inv, static_cast<size_t>(kHeadDim),
              out_data + (q0 + t) * out.stride(0) + h * out.stride(1));
        }
      }
    }
    return true;
  };

  if (!runtime->run(job)) return false;
  return !failed.load();
}

}  // namespace vllm_pacc
