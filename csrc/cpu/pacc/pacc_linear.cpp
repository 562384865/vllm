// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "pacc_context.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#include <ATen/Parallel.h>

#include "cpu/riscv/packed_bf16.h"
#include "local_pack/mat_mul.h"
#include "local_pack/pacc_pack.h"
#include "pacc_epilogue.h"
#include "device_runtime.h"
#include "device_stats.h"

namespace vllm_pacc {
namespace {

ggml_type ggml_type_for(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBFloat16:
      return GGML_TYPE_BF16;
    case at::kHalf:
      return GGML_TYPE_F16;
    case at::kFloat:
      return GGML_TYPE_F32;
    default:
      TORCH_CHECK(false, "Unsupported PACC dtype");
  }
}

int local_threshold() {
  static const int threshold = []() {
    const char* value = std::getenv("VLLM_PACC_M_THRESHOLD");
    return value ? std::atoi(value) : 128;
  }();
  return threshold;
}

void pack_activation(const at::Tensor& x, int64_t m, int64_t k, size_t itemsize,
                     void* dst) {
  const int64_t tiles = (m + 63) / 64;
  const size_t bytes = static_cast<size_t>(tiles) * k * 64 * itemsize;
  std::memset(dst, 0, bytes);
  if (itemsize == 2) {
    const auto* src = reinterpret_cast<const uint16_t*>(x.data_ptr());
    auto* out = reinterpret_cast<uint16_t*>(dst);
#pragma omp parallel for
    for (int64_t tile = 0; tile < tiles; ++tile) {
      const int64_t rows = m - tile * 64 < 64 ? m - tile * 64 : 64;
      pacc_transpose_e16_zve32x(
          static_cast<size_t>(rows), static_cast<size_t>(k),
          src + tile * 64 * k, static_cast<size_t>(k), out + tile * k * 64, 64);
    }
  } else {
    const auto* src = reinterpret_cast<const uint32_t*>(x.data_ptr());
    auto* out = reinterpret_cast<uint32_t*>(dst);
#pragma omp parallel for
    for (int64_t tile = 0; tile < tiles; ++tile) {
      const int64_t rows = m - tile * 64 < 64 ? m - tile * 64 : 64;
      pacc_transpose_e32_zve32x(
          static_cast<size_t>(rows), static_cast<size_t>(k),
          src + tile * 64 * k, static_cast<size_t>(k), out + tile * k * 64, 64);
    }
  }
}

float load_bias(const void* ptr, int64_t index, at::ScalarType dtype) {
  switch (dtype) {
    case at::kFloat:
      return static_cast<const float*>(ptr)[index];
    case at::kBFloat16:
      return static_cast<float>(static_cast<const at::BFloat16*>(ptr)[index]);
    case at::kHalf:
      return static_cast<float>(static_cast<const at::Half*>(ptr)[index]);
    default:
      return 0.0f;
  }
}

void run_local_pack(const at::Tensor& x, const Layer& layer, int64_t m,
                    const float* bias, at::Tensor& out) {
  static std::once_flag calibrate_once;
  std::call_once(calibrate_once, []() {
    pacc_gemm_calibrate(std::max(1, omp_get_max_threads()));
  });

  const int64_t n = layer.n;
  const int64_t k = layer.k;
  const ggml_type wtype = ggml_type_for(layer.dtype);
  const int64_t gran = wtype == GGML_TYPE_F32 ? 16 : 64;
  const int64_t threads = std::max(1, omp_get_max_threads());

  int64_t om = 0;
  int64_t on = 0;
  calc_gemm_tile_block(static_cast<size_t>(m), static_cast<size_t>(n),
                       static_cast<size_t>(k), static_cast<size_t>(threads),
                       wtype, &om, &on);
  if (on <= 0) {
    on = n;
  }
  on = ((on + gran - 1) / gran) * gran;

  at::Tensor c = at::empty({m, n}, x.options().dtype(at::kFloat));
  float* c_ptr = c.data_ptr<float>();
  const void* a_ptr = x.data_ptr();
  const void* b_ptr = layer.weight;

#pragma omp parallel for
  for (int64_t n0 = 0; n0 < n; n0 += on) {
    const int64_t n1 = std::min(n, n0 + on);
    gemm_rvv_opt_pack_dispatch(
        static_cast<size_t>(n), static_cast<size_t>(k), wtype, n0, n1, 0, m,
        a_ptr, static_cast<size_t>(k), b_ptr, c_ptr, static_cast<size_t>(n));
  }

  at::Tensor outc = out.contiguous();
  if (layer.dtype == at::kBFloat16) {
    epilogue_bf16(c_ptr, bias,
                  reinterpret_cast<uint16_t*>(outc.data_ptr<at::BFloat16>()), m,
                  n);
  } else if (layer.dtype == at::kHalf) {
    epilogue_f16(c_ptr, bias,
                 reinterpret_cast<uint16_t*>(outc.data_ptr<at::Half>()), m, n);
  } else {
    epilogue_f32(c_ptr, bias, outc.data_ptr<float>(), m, n);
  }
  if (outc.data_ptr() != out.data_ptr()) {
    out.copy_(outc);
  }
}

struct DeviceShard {
  int64_t m_start = 0;
  int64_t m_len = 0;
  int64_t n_start = 0;
  int64_t n_len = 0;
};

int64_t div_up(int64_t a, int64_t b) { return (a + b - 1) / b; }

std::array<DeviceShard, 4> choose_device_shards(int64_t m, int64_t n,
                                                int count) {
  constexpr int64_t tile = 64;
  std::array<DeviceShard, 4> shards{};
  const int64_t m_blocks = div_up(m, tile);
  const int64_t n_blocks = div_up(n, tile);
  if (m_blocks < 8 || count != 4) {
    const int64_t n_ave = std::max<int64_t>(div_up(n_blocks, count), 4);
    for (int w = 0; w < count; ++w) {
      const int64_t n_start = w * n_ave * tile;
      shards[w].m_start = 0;
      shards[w].m_len = m;
      shards[w].n_start = std::min(n, n_start);
      shards[w].n_len = std::min(n - shards[w].n_start, n_ave * tile);
    }
  } else if (m_blocks >= n_blocks * 4 && n_blocks < 8) {
    const int64_t m_ave = div_up(m_blocks, count);
    for (int w = 0; w < count; ++w) {
      const int64_t m_start = w * m_ave * tile;
      shards[w].m_start = std::min(m, m_start);
      shards[w].m_len = std::min(m - shards[w].m_start, m_ave * tile);
      shards[w].n_start = 0;
      shards[w].n_len = n;
    }
  } else {
    const int64_t m_ave = div_up(m_blocks, 2);
    const int64_t n_ave = div_up(n_blocks, 2);
    for (int w = 0; w < count; ++w) {
      const int64_t m_start = (1 - (w % 2)) * m_ave * tile;
      const int64_t n_start = (w / 2) * n_ave * tile;
      shards[w].m_start = std::min(m, m_start);
      shards[w].m_len = std::min(m - shards[w].m_start, m_ave * tile);
      shards[w].n_start = std::min(n, n_start);
      shards[w].n_len = std::min(n - shards[w].n_start, n_ave * tile);
    }
  }
  return shards;
}

bool try_device(const at::Tensor& x, const Layer& layer, int64_t m,
                vllm::riscv::Bias bias, at::Tensor& out) {
  if (layer.dtype == at::kHalf) {
    return false;
  }
  auto* runtime = device_runtime();
  if (!runtime) return false;
  Context& ctx = context();
  const int64_t n = layer.n;
  const int64_t k = layer.k;
  if (n <= 0 || !out.is_contiguous()) {
    return false;
  }
  const int64_t n_pad = (n + 63) / 64 * 64;
  if (n_pad > INT_MAX || k > INT_MAX || m > INT_MAX) {
    return false;
  }

  const int count = std::max(1, std::min(ctx.fd_count, 4));
  const auto shards = choose_device_shards(m, n_pad, count);
  std::array<size_t, 4> c_offsets{};
  size_t c_elems = 0;
  for (int w = 0; w < count; ++w) {
    const auto& s = shards[w];
    // v4.2.6 calculates BO sizes in int arithmetic.
    if (s.m_len * k > INT_MAX / layer.itemsize ||
        s.n_len * k > INT_MAX / layer.itemsize ||
        s.m_len * s.n_len > INT_MAX / sizeof(float)) {
      return false;
    }
    c_offsets[w] = c_elems;
    const size_t elems = s.m_len * s.n_len;
    c_elems += (elems + 15) / 16 * 16;
  }
  if (!c_elems) {
    return false;
  }

  const int64_t a_tiles = (m + 63) / 64;
  const size_t a_bytes = static_cast<size_t>(a_tiles) * k * 64 * layer.itemsize;
  std::lock_guard call_lock(runtime->call_mutex);
  auto [a_ptr, c_ptr] =
      runtime->reserve_dense(a_bytes, c_elems * sizeof(float));
  if (!c_ptr) return false;

  const int cpu_threads = std::max(1, at::get_num_threads() - count);
  if (layer.dtype == at::kBFloat16) {
    constexpr int64_t chunk = 256;
    const int64_t k_blocks = div_up(k, chunk);
    const int64_t jobs = a_tiles * k_blocks;
    const auto* src = reinterpret_cast<const uint16_t*>(x.const_data_ptr());
    auto* a = static_cast<uint16_t*>(a_ptr);
#pragma omp parallel for num_threads(cpu_threads) if (jobs > 1)
    for (int64_t j = 0; j < jobs; ++j) {
      const int64_t row = j / k_blocks * 64;
      const int64_t col = j % k_blocks * chunk;
      vllm::riscv::pack_bf16_tile(
          src + row * k + col, k, std::min<int64_t>(64, m - row),
          std::min(chunk, k - col), a + (row * k + col * 64));
    }
  } else {
    pack_activation(x, m, k, layer.itemsize, a_ptr);
  }

  auto worker = [&, a_ptr, c_ptr](int w) {
    const DeviceShard& s = shards[w];
    if (s.m_len <= 0 || s.n_len <= 0) return true;
    const int fd = ctx.fds[w];
    const void* a_sub =
        static_cast<const char*>(a_ptr) +
        static_cast<size_t>(s.m_start / 64) * k * 64 * layer.itemsize;
    const void* b_sub =
        static_cast<const char*>(layer.weight) +
        static_cast<size_t>(s.n_start / 64) * k * 64 * layer.itemsize;
    float* c_sub = c_ptr + c_offsets[w];
    const int lda = static_cast<int>(s.m_len);
    const int ldb = static_cast<int>(s.n_len);
    const int ldc = static_cast<int>(k);
    pacc_error_t err;
    if (layer.dtype == at::kBFloat16) {
      err = pacc_mul_mat_bf16(
          static_cast<int>(s.m_len), static_cast<int>(s.n_len),
          static_cast<int>(k), reinterpret_cast<const uint16_t*>(a_sub), lda,
          reinterpret_cast<const uint16_t*>(b_sub), ldb, c_sub, ldc, fd,
          nullptr, nullptr, nullptr, 0, ctx.msg_ptrs[w],
          ctx.msg_ptrs[w] ? &ctx.msg_bos[w] : nullptr);
    } else {
      err = pacc_mul_mat_fp32(
          static_cast<int>(s.m_len), static_cast<int>(s.n_len),
          static_cast<int>(k), reinterpret_cast<const uint32_t*>(a_sub), lda,
          reinterpret_cast<const uint32_t*>(b_sub), ldb, c_sub, ldc, fd,
          nullptr, nullptr, nullptr, 0, ctx.msg_ptrs[w],
          ctx.msg_ptrs[w] ? &ctx.msg_bos[w] : nullptr);
    }
    return err == paccSuccess;
  };

  if (!runtime->run(worker)) return false;

  void* dst = out.mutable_data_ptr();
  const int64_t jobs = m * count;
#pragma omp parallel for num_threads(cpu_threads) if (jobs > 1)
  for (int64_t job = 0; job < jobs; ++job) {
    const int w = job / m;
    const int64_t row = job % m;
    const auto& s = shards[w];
    const int64_t cols = std::min(s.n_len, n - s.n_start);
    if (row >= s.m_len || cols <= 0) {
      continue;
    }
    const float* c_row = c_ptr + c_offsets[w] + row * s.n_len;
    const int64_t off = (s.m_start + row) * n + s.n_start;
    if (layer.dtype == at::kBFloat16) {
      vllm::riscv::store_bf16_output(c_row, cols, bias.slice(s.n_start),
                                     static_cast<uint16_t*>(dst) + off);
    } else {
      epilogue_f32(c_row, bias.slice(s.n_start).fp32,
                   static_cast<float*>(dst) + off, 1, cols);
    }
  }
  return true;
}

}  // namespace

bool try_packed_bf16(const at::Tensor& x, const at::Tensor& weight, int64_t n,
                     const std::optional<at::Tensor>& bias, at::Tensor& out) {
  record(Stat::dense_calls);
  if (x.size(0) < local_threshold()) {
    record(Stat::dense_below_threshold);
    return false;
  }
  if (x.size(1) % 64 != 0 || !x.is_contiguous()) {
    record(Stat::dense_ineligible);
    return false;
  }
  Layer layer;
  layer.weight = weight.data_ptr();
  layer.n = n;
  layer.k = x.size(1);
  layer.itemsize = sizeof(uint16_t);
  vllm::riscv::Bias b;
  if (bias && bias->defined()) {
    if (bias->scalar_type() == at::kBFloat16) {
      b.bf16 = reinterpret_cast<const uint16_t*>(bias->const_data_ptr());
    } else {
      b.fp32 = bias->const_data_ptr<float>();
    }
  }
  const bool completed = try_device(x, layer, x.size(0), b, out);
  if (completed) record(Stat::dense_completed);
  return completed;
}

void run_linear(const at::Tensor& x, int64_t handle,
                const std::optional<at::Tensor>& bias, at::Tensor& out) {
  std::shared_lock weight_lease(context().weight_mutex);
  const std::optional<Layer> layer_opt = get_layer(handle);
  TORCH_CHECK(layer_opt.has_value(), "Invalid PACC layer handle");
  const Layer& layer = *layer_opt;

  const int64_t k = layer.k;
  const int64_t n = layer.n;
  TORCH_CHECK(x.scalar_type() == layer.dtype, "PACC activation dtype mismatch");
  const at::Tensor xc = x.contiguous();
  const int64_t m = xc.numel() / k;
  TORCH_CHECK(m > 0, "PACC input must contain at least one row");
  TORCH_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX,
              "PACC dimensions exceed the library's int range");

  std::vector<float> bias_f32;
  if (bias.has_value() && bias->defined()) {
    const at::Tensor b = bias->contiguous();
    TORCH_CHECK(b.numel() == n, "PACC bias size mismatch");
    bias_f32.resize(n);
    const void* b_ptr = b.data_ptr();
    for (int64_t j = 0; j < n; ++j) {
      bias_f32[j] = load_bias(b_ptr, j, b.scalar_type());
    }
  }
  const float* bias_ptr = bias_f32.empty() ? nullptr : bias_f32.data();

  if (m >= local_threshold() &&
      try_device(xc, layer, m, {nullptr, bias_ptr}, out)) {
    return;
  }
  run_local_pack(xc, layer, m, bias_ptr, out);
}

}  // namespace vllm_pacc
