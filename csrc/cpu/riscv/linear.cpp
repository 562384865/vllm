// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <tuple>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#ifdef VLLM_PACC
  #include "cpu/pacc/pacc_context.h"
#endif
#include "cpu/riscv/gdn_input_projection.h"
#include "cpu/riscv/moe_router.h"
#include "cpu/riscv/packed_bf16.h"
#if defined(__riscv_zvfbfwma)
#include "cpu/riscv/lossless_bf16_gemv.h"
#endif

namespace vllm::riscv {
namespace {

int64_t ceil_div(int64_t n, int64_t d) { return n / d + (n % d != 0); }

const uint16_t* bf16_data(const at::Tensor& tensor) {
  return reinterpret_cast<const uint16_t*>(
      tensor.const_data_ptr<at::BFloat16>());
}

std::tuple<at::Tensor, bool> pack_linear_weight(const at::Tensor& weight,
                                                bool request_cma) {
  TORCH_CHECK(weight.dim() == 2 && weight.scalar_type() == at::kBFloat16 &&
                  weight.size(0) > 0 && weight.size(1) > 0,
              "Expected a non-empty BF16 linear weight [N, K]");
  const int64_t n = weight.size(0);
  const int64_t k = weight.size(1);
  const int64_t tiles = ceil_div(n, kPackTile);
  at::Tensor packed;
#ifdef VLLM_PACC
  if (request_cma) {
    packed = vllm_pacc::allocate_packed_bf16(tiles, k);
  }
#endif
  const bool in_cma = packed.defined();
  if (!in_cma) {
    packed = at::empty({tiles, k, kPackTile}, weight.options());
  }
  const at::Tensor src = weight.contiguous();
  const auto* w = bf16_data(src);
  auto* dst = reinterpret_cast<uint16_t*>(packed.mutable_data_ptr());
  at::parallel_for(0, tiles, 1, [&](int64_t begin, int64_t end) {
    for (int64_t tile = begin; tile < end; ++tile) {
      const int64_t row = tile * kPackTile;
      pack_bf16_tile(w + row * k, k, std::min(kPackTile, n - row), k,
                     dst + row * k);
    }
  });
  return {packed, in_cma};
}

#if defined(__riscv_zvfbfwma)
inline bool is_packed_bf16_matrix(const at::Tensor& weight, int64_t tiles,
                                  int64_t k) {
  return weight.is_cpu() && weight.scalar_type() == at::kBFloat16 &&
         weight.is_contiguous() &&
         weight.sizes() == at::IntArrayRef({tiles, k, kPackTile});
}

#endif

#if defined(__riscv_zvfbfwma)
inline bool lm_head_lossless_enabled() {
  const char* value = std::getenv("VLLM_EXPERIMENT_RVV_LM_HEAD_LOSSLESS");
  return value != nullptr && std::atoi(value) != 0;
}

struct LmHeadLosslessState {
  std::mutex mutex;
  std::unique_ptr<LosslessBf16Gemv> packed;
  const uint16_t* source = nullptr;
  int64_t n = 0;
  int64_t k = 0;
};
#endif

void local_linear(const at::Tensor& x, const at::Tensor& weight, int64_t n,
                  Bias bias, at::Tensor& out) {
  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  const int64_t tiles = ceil_div(n, kPackTile);
  const auto* a = bf16_data(x);
  auto* dst = reinterpret_cast<uint16_t*>(out.mutable_data_ptr());

#if defined(__riscv_zvfbfwma)
  if (outer_m1_enabled() && m == 1 && weight.dim() == 2 &&
      weight.is_cpu() && weight.is_contiguous() &&
      weight.scalar_type() == at::kBFloat16 && lm_head_lossless_enabled() &&
      n == 248320 && k == 2048 && !bias.bf16 && !bias.fp32) {
    static LmHeadLosslessState state;
    const auto* source = bf16_data(weight);
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.packed || state.source != source || state.n != n || state.k != k) {
      auto packed = std::make_unique<LosslessBf16Gemv>(k, n);
      const int64_t blocks = n / kPackTile;
      at::parallel_for(0, blocks, 1, [&](int64_t begin, int64_t end) {
        for (int64_t t = begin; t < end; ++t) {
          packed->pack_rowmajor_tile(source, t * kPackTile);
        }
      });
      state.packed = std::move(packed);
      state.source = source;
      state.n = n;
      state.k = k;
    }
    const auto& gemv = *state.packed;
    at::parallel_for(0, tiles, 1, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        const int64_t col = t * kPackTile;
        gemv.project_tile_to(a, col, dst + col);
      }
    });
    return;
  }
  if (outer_m1_enabled() && weight.dim() == 3 && m == 1 &&
      weight.scalar_type() == at::kBFloat16) {
    const auto* b = reinterpret_cast<const uint16_t*>(weight.const_data_ptr());
    // Split the Qwen router across the available cores without changing the
    // K accumulation order or the packed weight layout.
    const int64_t block = n == 256 && k == 2048 && at::get_num_threads() >= 32
                              ? 8
                              : kPackTile;
    at::parallel_for(0, ceil_div(n, block), 1, [&](int64_t begin, int64_t end) {
      alignas(64) float c[kPackTile];
      for (int64_t t = begin; t < end; ++t) {
        const int64_t col = t * block;
        const int64_t cols = std::min(block, n - col);
        packed_outer_columns(a, b, k, col, cols, bias, c, dst);
      }
    });
    return;
  }
#endif

  if (weight.dim() == 2) {
    const at::Tensor w = weight.contiguous();
    const auto* b = bf16_data(w);
    const int64_t row_tiles = ceil_div(m, kGemmRows);
    const int64_t tasks = tiles * row_tiles;
#pragma omp parallel for schedule(static) if (tasks > 1)
    for (int64_t j = 0; j < tasks; ++j) {
      const int64_t row = j % row_tiles * kGemmRows;
      const int64_t col = j / row_tiles * kPackTile;
      row_major_bf16_gemm_tile(a + row * k, k, b + col * k, k,
                               std::min(kGemmRows, m - row),
                               std::min(kPackTile, n - col), k,
                               bias.slice(col), dst + row * n + col, n);
    }
    return;
  }

  const auto* b = bf16_data(weight);
  const int64_t threads = at::get_num_threads();
  const int64_t splits = (m == 1 && k >= 256 && tiles * 2 <= threads)
                             ? std::min<int64_t>(4, threads / tiles)
                             : 1;
  if (splits > 1) {
    // Per caller thread: concurrent forwards cannot overwrite partials.
    thread_local std::vector<float> workspace;
    workspace.resize(tiles * splits * kPackTile);
    float* buffer = workspace.data();
    at::parallel_for(0, tiles * splits, 1, [&](int64_t begin, int64_t end) {
      for (int64_t j = begin; j < end; ++j) {
        const int64_t col = j / splits * kPackTile;
        const int64_t split = j % splits;
        const int64_t k0 = split * k / splits;
        const int64_t ks = (split + 1) * k / splits - k0;
        packed_bf16_row1_partial(a + k0, b + col * k + k0 * kPackTile,
                                 std::min(kPackTile, n - col), ks,
                                 buffer + j * kPackTile);
      }
    });
    at::parallel_for(0, tiles, 1, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        const int64_t col = t * kPackTile;
        reduce_bf16_partials(buffer + t * splits * kPackTile, splits,
                             std::min(kPackTile, n - col), bias.slice(col),
                             dst + col);
      }
    });
    return;
  }

  const int64_t row_tiles = ceil_div(m, kGemmRows);
  at::parallel_for(0, tiles * row_tiles, 1, [&](int64_t begin, int64_t end) {
    for (int64_t j = begin; j < end; ++j) {
      const int64_t row = j % row_tiles * kGemmRows;
      const int64_t col = j / row_tiles * kPackTile;
      packed_bf16_gemm_tile(a + row * k, k, b + col * k,
                            std::min(kGemmRows, m - row),
                            std::min(kPackTile, n - col), k, bias.slice(col),
                            dst + row * n + col, n);
    }
  });
}

bool linear(const at::Tensor& x, const at::Tensor& weight, int64_t n,
            const std::optional<at::Tensor>& bias, bool allow_device,
            at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && n > 0 && x.size(1) > 0 &&
                  x.scalar_type() == at::kBFloat16 &&
                  weight.scalar_type() == at::kBFloat16,
              "RVV linear expects BF16 input and weights");
  TORCH_CHECK((weight.dim() == 3 && weight.is_contiguous() &&
               weight.size(0) == ceil_div(n, kPackTile) &&
               weight.size(1) == x.size(1) && weight.size(2) == kPackTile) ||
                  (weight.dim() == 2 && weight.size(0) == n &&
                   weight.size(1) == x.size(1)),
              "Invalid RVV linear weight layout");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == x.size(0) && out.size(1) == n &&
                  out.scalar_type() == at::kBFloat16 && out.is_contiguous(),
              "Expected contiguous BF16 linear output [M, N]");
  if (!x.size(0)) {
    return false;
  }
  Bias b;
  std::optional<at::Tensor> bc;
  if (bias && bias->defined()) {
    TORCH_CHECK(bias->dim() == 1 && bias->numel() == n &&
                    (bias->scalar_type() == at::kFloat ||
                     bias->scalar_type() == at::kBFloat16),
                "Invalid RVV linear bias");
    bc = bias->contiguous();
    if (bc->scalar_type() == at::kBFloat16) {
      b.bf16 = bf16_data(*bc);
    } else {
      b.fp32 = bc->const_data_ptr<float>();
    }
  }
  const at::Tensor xc = x.contiguous();
#ifdef VLLM_PACC
  if (allow_device && weight.dim() == 3 &&
      vllm_pacc::try_packed_bf16(xc, weight, n, bc, out)) {
    return true;
  }
#endif
  local_linear(xc, weight, n, b, out);
  return false;
}

#if defined(__riscv_zvfbfwma)
std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>>
qwen_gdn_decode_projections(const at::Tensor& x, const at::Tensor& qkvz_weight,
                            const at::Tensor& ba_weight) {
  using namespace gdn;
  if (!outer_m1_enabled() || at::get_num_threads() != kInputWorkers ||
      at::in_parallel_region() || !x.is_cpu() ||
      x.scalar_type() != at::kBFloat16 || !x.is_contiguous() ||
      x.sizes() != at::IntArrayRef({1, kInputHidden}) ||
      !is_packed_bf16_matrix(qkvz_weight, kInputQkvz / kPackTile, kInputHidden) ||
      !is_packed_bf16_matrix(ba_weight, 1, kInputHidden)) {
    return {std::nullopt, std::nullopt};
  }

  auto qkvz = at::empty({1, kInputQkvz}, x.options());
  auto ba = at::empty({1, kPackTile}, x.options());
  const auto* input = bf16_data(x);
  const auto* qkvz_data = bf16_data(qkvz_weight);
  const auto* ba_data = bf16_data(ba_weight);
  auto* qkvz_out = reinterpret_cast<uint16_t*>(qkvz.mutable_data_ptr());
  auto* ba_out = reinterpret_cast<uint16_t*>(ba.mutable_data_ptr());
  at::parallel_for(0, kInputWorkers, 1, [&](int64_t begin, int64_t end) {
    for (int64_t worker = begin; worker < end; ++worker) {
      project_input_worker(input, qkvz_data, ba_data, worker, qkvz_out, ba_out);
    }
  });
  return {std::move(qkvz), std::move(ba)};
}
#endif

}  // namespace

bool riscv_linear(const at::Tensor& x, const at::Tensor& weight, int64_t n,
                  const std::optional<at::Tensor>& bias, bool allow_device,
                  at::Tensor& out) {
  return linear(x, weight, n, bias, allow_device, out);
}

#if defined(__riscv_zvfbfwma)
bool try_qwen_router_and_shared_gate(const at::Tensor& x,
                                    const at::Tensor& router_weight,
                                    const at::Tensor& shared_weight,
                                    at::Tensor& logits, float& shared_gate) {
  constexpr int64_t kHidden = QwenRouterGate::kHidden;
  constexpr int64_t kExperts = QwenRouterGate::kExperts;
  if (!outer_m1_enabled() || at::get_num_threads() < QwenRouterGate::kTasks ||
      !x.is_cpu() || x.scalar_type() != at::kBFloat16 || !x.is_contiguous() ||
      x.sizes() != at::IntArrayRef({1, kHidden}) ||
      !is_packed_bf16_matrix(router_weight, kExperts / kPackTile, kHidden) ||
      !is_packed_bf16_matrix(shared_weight, 1, kHidden) ||
      !logits.is_cpu() || logits.scalar_type() != at::kBFloat16 ||
      !logits.is_contiguous() || logits.sizes() != at::IntArrayRef({1, kExperts})) {
    return false;
  }

  auto* output = reinterpret_cast<uint16_t*>(logits.mutable_data_ptr());
  QwenRouterGate projection{bf16_data(x), bf16_data(router_weight),
                            bf16_data(shared_weight), output, {}};
  at::parallel_for(0, QwenRouterGate::kTasks, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      projection.project(task);
    }
  });
  shared_gate = projection.finish_gate();
  return true;
}
#endif

}  // namespace vllm::riscv

TORCH_LIBRARY_FRAGMENT(_C, rvv_linear_ops) {
  rvv_linear_ops.def(
      "riscv_pack_bf16_weight(Tensor weight, bool request_cma) "
      "-> (Tensor, bool)");
  rvv_linear_ops.impl("riscv_pack_bf16_weight", c10::DispatchKey::CPU,
                      &vllm::riscv::pack_linear_weight);
  rvv_linear_ops.def(
      "riscv_linear_bf16(Tensor x, Tensor weight, int n, Tensor? bias, "
      "bool allow_device, Tensor(a!) out) -> bool");
  rvv_linear_ops.impl("riscv_linear_bf16", c10::DispatchKey::CPU,
                      &vllm::riscv::linear);
#if defined(__riscv_zvfbfwma)
  rvv_linear_ops.def(
      "riscv_qwen_gdn_decode_projections(Tensor x, Tensor qkvz_weight, "
      "Tensor ba_weight) -> (Tensor?, Tensor?)");
  rvv_linear_ops.impl("riscv_qwen_gdn_decode_projections", c10::DispatchKey::CPU,
                      &vllm::riscv::qwen_gdn_decode_projections);
#endif
}
