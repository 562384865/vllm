#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <ATen/Parallel.h>
#include <ATen/ops/softmax.h>
#include <ATen/ops/topk.h>
#include <torch/library.h>

#include "cpu/cpu_types.hpp"
#include "cpu/utils.hpp"
#include "cpu/cpu_fused_moe_activations.hpp"
#include "cpu/micro_gemm/cpu_micro_gemm_vec.hpp"
#include "cpu/cpu_arch_macros.h"
#include "cpu/riscv/linear.h"
#include "cpu/riscv/packed_bf16.h"
#include "cpu/pacc/local_pack/pacc_pack.h"

#if defined(__riscv_zvfbfwma)
#include "cpu/riscv/moe_reduce.h"
#include "cpu/riscv/moe_router.h"
#include "cpu/riscv/narrow_bf16.h"
#include "cpu/riscv/qwen_lossless_ffn.h"
#include "cpu/riscv/moe_softmax.h"
#include "cpu/riscv/swiglu.h"
#endif

#ifdef CPU_CAPABILITY_AMXBF16
  #include "cpu/micro_gemm/cpu_micro_gemm_amx.hpp"
  #define AMX_DISPATCH(...)                                                    \
    case cpu_utils::ISA::AMX: {                                                \
      using gemm_t = cpu_micro_gemm::MicroGemm<cpu_utils::ISA::AMX, scalar_t>; \
      return __VA_ARGS__();                                                    \
    }
#else
  #define AMX_DISPATCH(...) case cpu_utils::ISA::AMX:
#endif

#if defined(ARM_BF16_SUPPORT)
  #include "cpu/micro_gemm/cpu_micro_gemm_neon.hpp"
  #define NEON_DISPATCH(...)                                         \
    case cpu_utils::ISA::NEON: {                                     \
      using gemm_t =                                                 \
          cpu_micro_gemm::MicroGemm<cpu_utils::ISA::NEON, scalar_t>; \
      return __VA_ARGS__();                                          \
    }
#else
  #define NEON_DISPATCH(...) case cpu_utils::ISA::NEON:
#endif

#ifdef __powerpc64__
  #include "cpu/micro_gemm/cpu_micro_gemm_vsx.hpp"
  #define VSX_DISPATCH(...)                                                    \
    case cpu_utils::ISA::VSX: {                                                \
      using gemm_t = cpu_micro_gemm::MicroGemm<cpu_utils::ISA::VSX, scalar_t>; \
      return __VA_ARGS__();                                                    \
    }
#else
  #define VSX_DISPATCH(...) case cpu_utils::ISA::VSX:
#endif

#define CPU_ISA_DISPATCH_IMPL(ISA_TYPE, ...)                          \
  [&] {                                                               \
    switch (ISA_TYPE) {                                               \
      AMX_DISPATCH(__VA_ARGS__)                                       \
      VSX_DISPATCH(__VA_ARGS__)                                       \
      case cpu_utils::ISA::VEC: {                                     \
        using gemm_t =                                                \
            cpu_micro_gemm::MicroGemm<cpu_utils::ISA::VEC, scalar_t>; \
        return __VA_ARGS__();                                         \
      }                                                               \
        NEON_DISPATCH(__VA_ARGS__)                                    \
      default: {                                                      \
        TORCH_CHECK(false, "Invalid CPU ISA type.");                  \
      }                                                               \
    }                                                                 \
  }()

namespace {

using cpu_fused_moe_utils::apply_gated_act;
using cpu_fused_moe_utils::FusedMOEAct;

template <typename scalar_t, typename gemm_t>
void prepack_moe_weight_impl(scalar_t* __restrict__ weight_ptr,
                             scalar_t* __restrict__ packed_weight_ptr,
                             const int32_t expert_num,
                             const int32_t output_size,
                             const int32_t input_size,
                             const int64_t expert_stride) {
#pragma omp parallel for
  for (int32_t e_idx = 0; e_idx < expert_num; ++e_idx) {
    gemm_t::pack_weight(weight_ptr + expert_stride * e_idx,
                        packed_weight_ptr + expert_stride * e_idx, output_size,
                        input_size);
  }
}

#if defined(__riscv_zvfbfwma)
inline bool single_token_moe_enabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("VLLM_CPU_MOE_SINGLE_TOKEN");
    return value == nullptr || std::atoi(value) != 0;
  }();
  return enabled;
}

inline float silu_scalar(float x) { return x / (1.0f + std::exp(-x)); }

inline void routed_swiglu(const float* gate, const float* up,
                          c10::BFloat16* out, int64_t cols) {
  auto store_exact = [&](int64_t col) {
    out[col] = static_cast<c10::BFloat16>(silu_scalar(gate[col]) * up[col]);
  };
  const int64_t processed = vllm::riscv::swiglu_bf16_rvv(
      cols, gate, up, reinterpret_cast<uint16_t*>(out), store_exact);
  for (int64_t col = processed; col < cols; ++col) {
    store_exact(col);
  }
}

inline void shared_swiglu(const c10::BFloat16* gate, const c10::BFloat16* up,
                          c10::BFloat16* out, int64_t columns) {
  using Vec = vec_op::vec_t<c10::BFloat16>;
  constexpr int64_t lanes = Vec::get_elem_num();
  int64_t i = 0;
  for (; i + lanes <= columns; i += lanes) {
    const vec_op::FP32Vec8 g{Vec(gate + i)};
    const vec_op::FP32Vec8 u{Vec(up + i)};
    Vec(u * cpu_fused_moe_utils::silu_vec8(g)).save(out + i);
  }
  for (; i < columns; ++i) {
    out[i] = static_cast<c10::BFloat16>(silu_scalar(gate[i]) * float(up[i]));
  }
}

struct SharedExpert {
  const uint16_t* gate_up;
  const uint16_t* down;
  float sigmoid;
  const vllm::riscv::LosslessBf16Gemv* lossless_gate_up = nullptr;
  const vllm::riscv::LosslessBf16Gemv* lossless_down = nullptr;
};

inline float qwen_shared_sigmoid(float gate) {
  return static_cast<float>(static_cast<c10::BFloat16>(
      1.0f / (1.0f + std::exp(-gate))));
}

struct QwenFfnRouting {
  static constexpr int kTopK = 8;
  uint16_t logits[vllm::riscv::QwenRouterGate::kExperts];
  uint16_t selected[kTopK];
  int32_t ids[kTopK];
  float weights[kTopK];
  vllm::riscv::QwenRouterGate projection;
  float gate = 0;
  bool ready = false;
  bool narrow;

  QwenFfnRouting(const uint16_t* input, const uint16_t* router,
                 const uint16_t* shared_gate, bool narrow)
      : projection{input, router, shared_gate, logits, {}}, narrow(narrow) {}

  void project(int64_t task) {
    if (!narrow) {
      projection.project(task);
      return;
    }
    constexpr int64_t cols = vllm::riscv::kNarrowBf16Tile;
    constexpr int64_t hidden = vllm::riscv::QwenRouterGate::kHidden;
    constexpr int64_t parts = vllm::riscv::QwenRouterGate::kSharedParts;
    constexpr int64_t chunk = hidden / parts;
    vllm::riscv::packed_outer8_2048(projection.input,
                                   projection.router + task * cols * hidden,
                                   logits + task * cols);
    if (task < parts) {
      const int64_t start = task * chunk;
      vllm::riscv::packed_bf16_row1_partial(
          projection.input + start,
          projection.shared_gate + start * vllm::riscv::kPackTile,
          1, chunk, &projection.partials[task].value);
    }
  }

  void select() {
    gate = projection.finish_gate();
    vllm::riscv::select_moe_top8_bf16(logits, selected, ids);
    ready = vllm::riscv::softmax_moe_top8_bf16(selected, weights);
  }
};

inline bool qwen_shared_team_enabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("VLLM_RVV_FFN_SHARED_TEAM");
    return value && std::atoi(value) != 0 && vllm::riscv::outer_m1_enabled();
  }();
  return enabled;
}

inline bool qwen_packed_matrix(const at::Tensor& w, int64_t n, int64_t k) {
  constexpr int64_t tile = vllm::riscv::kPackTile;
  return w.is_cpu() && w.scalar_type() == at::kBFloat16 &&
         w.is_contiguous() && w.sizes() == at::IntArrayRef({n / tile, k, tile});
}

// A shared W13 tile covers twice as many columns as a routed tile.
constexpr int32_t kSharedW13TaskCost = 2;

inline int32_t qwen_shared_task_index(int32_t ordinal, int32_t routed,
                                      int32_t shared, int32_t workers) {
  const int32_t extra = kSharedW13TaskCost * shared;
  const int32_t chunk = (routed + extra + workers - 1) / workers;
  if (ordinal >= shared * chunk) {
    return ordinal - extra;
  }
  const int32_t worker = ordinal / chunk;
  const int32_t local = ordinal % chunk;
  const int32_t routed_per_worker = chunk - kSharedW13TaskCost;
  if (local < routed_per_worker) {
    return worker * routed_per_worker + local;
  }
  return local == routed_per_worker ? routed + worker : -1;
}

inline void shared_outer_tile(const uint16_t* x, const uint16_t* weights,
                              int64_t column, int64_t k,
                              c10::BFloat16* out) {
  constexpr int64_t tile = vllm::riscv::kPackTile;
  alignas(64) float acc[tile];
  pacc_bf16_outer_packed(k, x, weights + column * k, acc, 0, tile, tile);
  vllm::riscv::store_bf16_output(acc, tile, {},
                                 reinterpret_cast<uint16_t*>(out));
}

inline void shared_outer_tile_lossless(
    const uint16_t* x, const vllm::riscv::LosslessBf16Gemv& weights,
    int64_t column, c10::BFloat16* out) {
  weights.project_tile_to(x, column, reinterpret_cast<uint16_t*>(out));
}

// Single-token MoE: one parallel region for W13+SwiGLU, W2 and the weighted
// reduction, scheduling only the active top-k experts.
template <typename scalar_t, typename gemm_t>
bool fused_moe_single_token(
    scalar_t* __restrict__ output, const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ w13, const scalar_t* __restrict__ w2,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ topk_id,
    const int32_t expert_num, const int32_t topk_num, const int32_t hidden,
    const int32_t inter, const bool skip_weighted,
    const scalar_t* __restrict__ extra = nullptr,
    SharedExpert* shared = nullptr, QwenFfnRouting* routing = nullptr,
    const vllm::riscv::LosslessExpertDown* packed_down = nullptr,
    const vllm::riscv::LosslessExpertGateUp* packed_gate_up = nullptr) {
  constexpr int32_t kTile = gemm_t::NSize;  // 32 columns per gemm call
  constexpr int32_t kTaskCols = 32;         // columns per scheduled task
  constexpr int32_t kGroup = gemm_t::WeightOCGroupSize;
  static_assert(kTile == 32 && kGroup == 16);
  static_assert(std::is_same_v<scalar_t, c10::BFloat16>);
  const int32_t tiles13 = inter / kTaskCols;
  const int32_t tiles2 = hidden / kTaskCols;

  const int32_t thread_num = cpu_utils::get_max_threads();
  const bool distribute_shared = shared && thread_num == 32 && topk_num == 8 &&
                                 hidden == 2048 && inter == 512;

  // The calling thread owns scratch used by the OpenMP team.
  static thread_local std::vector<scalar_t> act;
  static thread_local std::vector<float> down;
  static thread_local std::vector<const float*> routed_rows;
  static thread_local std::vector<c10::BFloat16> shared_act;
  static thread_local std::vector<c10::BFloat16> shared_out;
  static thread_local std::vector<float> w13_gate_buf;
  static thread_local std::vector<float> w13_up_buf;
  static thread_local std::vector<c10::BFloat16> shared_gate_buf;
  static thread_local std::vector<c10::BFloat16> shared_up_buf;
  const bool split_w13 = distribute_shared && packed_gate_up &&
                         shared->lossless_gate_up != nullptr;
  if (split_w13) {
    const size_t w13_need = static_cast<size_t>(topk_num) * inter;
    if (w13_gate_buf.size() < w13_need) {
      w13_gate_buf.resize(w13_need);
      w13_up_buf.resize(w13_need);
    }
    if (shared_gate_buf.size() < static_cast<size_t>(inter)) {
      shared_gate_buf.resize(inter);
      shared_up_buf.resize(inter);
    }
  }
  auto* w13_gate_ptr = w13_gate_buf.data();
  auto* w13_up_ptr = w13_up_buf.data();
  auto* shared_gate_ptr = shared_gate_buf.data();
  auto* shared_up_ptr = shared_up_buf.data();
  const size_t act_need = static_cast<size_t>(topk_num) * inter;
  const size_t down_need = static_cast<size_t>(topk_num) * hidden;
  if (act.size() < act_need) act.resize(act_need);
  if (!distribute_shared && down.size() < down_need) down.resize(down_need);

  auto* act_ptr = act.data();
  auto* down_ptr = down.data();
  if (!distribute_shared) {
    routed_rows.resize(topk_num);
    for (int32_t slot = 0; slot < topk_num; ++slot) {
      const bool valid = routing || (topk_id[slot] >= 0 && topk_id[slot] < expert_num);
      routed_rows[slot] =
          valid ? down_ptr + static_cast<int64_t>(slot) * hidden : nullptr;
    }
  }
  const auto* rows = routed_rows.data();
  if (shared) {
    shared_act.resize(inter);
    if (!distribute_shared) shared_out.resize(hidden);
  }
  auto* shared_act_ptr = shared_act.data();
  auto* shared_out_ptr = shared_out.data();
  const auto* add = reinterpret_cast<const uint16_t*>(shared ? shared_out_ptr : extra);
  const auto* weights = skip_weighted ? nullptr : topk_weights;
  constexpr int32_t kSharedTile = vllm::riscv::kPackTile;
  static_assert(kSharedTile == kSharedW13TaskCost * kTaskCols);
  const int32_t shared_up_tasks = shared ? inter / kSharedTile : 0;
  const int32_t shared_down_tasks = shared ? hidden / kSharedTile : 0;
  const int32_t routed_up_tasks = topk_num * tiles13;
  const int32_t up_work = routed_up_tasks +
      (distribute_shared ? kSharedW13TaskCost : 1) * shared_up_tasks;

  const auto routed_down = [&](int32_t slot, int32_t col, int32_t width, float* dst) {
    const int32_t expert = topk_id[slot];
    if (expert < 0 || expert >= expert_num) return false;
    auto* activation = act_ptr + static_cast<int64_t>(slot) * inter;
    if (packed_down && width == kSharedTile) {
      (*packed_down)[expert].project_tile_moe(
          reinterpret_cast<const uint16_t*>(activation), col, dst);
      return true;
    }
    const auto* base = w2 + static_cast<int64_t>(expert) * hidden * inter;
    gemm_t gemm;
    for (int32_t c = 0; c < width; c += kTile) {
      gemm.gemm(
          activation,
          const_cast<scalar_t*>(base + static_cast<int64_t>(col + c) * inter),
          dst + c, 1, inter, inter, kGroup * inter, kTile, false);
    }
    return true;
  };
  const auto shared_down = [&](int64_t col, c10::BFloat16* dst) {
    if (shared->lossless_down) {
      shared_outer_tile_lossless(
          reinterpret_cast<const uint16_t*>(shared_act_ptr),
          *shared->lossless_down, col, dst);
    } else {
      shared_outer_tile(reinterpret_cast<const uint16_t*>(shared_act_ptr),
                        shared->down, col, inter, dst);
    }
    vllm::riscv::scale_moe_bf16(reinterpret_cast<uint16_t*>(dst),
                               kSharedTile, shared->sigmoid);
  };

  const auto run_experts = [&] {
    alignas(64) float gbuf[kTile];
    alignas(64) float ubuf[kTile];

    if (split_w13) {
      const int32_t routed_w13_tasks = topk_num * tiles13 * 2;
      const int32_t shared_w13_tasks = tiles13 * 2;
      const int32_t total_w13_tasks = routed_w13_tasks + shared_w13_tasks;
      const auto* x_bits = reinterpret_cast<const uint16_t*>(input);
      #pragma omp for schedule(static)
      for (int32_t task = 0; task < total_w13_tasks; ++task) {
        if (task < routed_w13_tasks) {
          const int32_t p = task / (2 * tiles13);
          const int32_t local = task % (2 * tiles13);
          const bool is_up = (local & 1) != 0;
          const int32_t j = (local >> 1) * kTile;
          const int32_t e = topk_id[p];
          if (e < 0 || e >= expert_num) continue;
          const int32_t col = is_up ? inter + j : j;
          float* dst = (is_up ? w13_up_ptr : w13_gate_ptr) +
                       static_cast<int64_t>(p) * inter + j;
          (*packed_gate_up)[e].project_tile32_moe(x_bits, col, dst);
        } else {
          const int32_t local = task - routed_w13_tasks;
          const bool is_up = (local & 1) != 0;
          const int32_t j = (local >> 1) * kTile;
          const int32_t col = is_up ? inter + j : j;
          uint16_t* dst = reinterpret_cast<uint16_t*>(
              (is_up ? shared_up_ptr : shared_gate_ptr) + j);
          shared->lossless_gate_up->project_tile32_to(x_bits, col, dst);
        }
      }
      const int32_t routed_swiglu_tasks = topk_num * tiles13;
      const int32_t total_swiglu_tasks = routed_swiglu_tasks + shared_up_tasks;
      #pragma omp for schedule(static)
      for (int32_t task = 0; task < total_swiglu_tasks; ++task) {
        if (task < routed_swiglu_tasks) {
          const int32_t p = task / tiles13;
          const int32_t j = (task % tiles13) * kTile;
          const int32_t e = topk_id[p];
          if (e < 0 || e >= expert_num) continue;
          routed_swiglu(
              w13_gate_ptr + static_cast<int64_t>(p) * inter + j,
              w13_up_ptr + static_cast<int64_t>(p) * inter + j,
              act_ptr + static_cast<int64_t>(p) * inter + j, kTile);
        } else {
          const int64_t col = (task - routed_swiglu_tasks) * kSharedTile;
          shared_swiglu(shared_gate_ptr + col, shared_up_ptr + col,
                        shared_act_ptr + col, kSharedTile);
        }
      }
    } else {
    #pragma omp for schedule(static)
    for (int32_t ordinal = 0; ordinal < up_work; ++ordinal) {
      const int32_t task = distribute_shared
          ? qwen_shared_task_index(ordinal, routed_up_tasks, shared_up_tasks,
                                   thread_num)
          : ordinal;
      // The second unit reserves time for the shared tile assigned above.
      if (task < 0) continue;
      if (task >= routed_up_tasks) {
        const int64_t col = (task - routed_up_tasks) * kSharedTile;
        const auto* x_bits = reinterpret_cast<const uint16_t*>(input);
        alignas(64) c10::BFloat16 gate[kSharedTile], up[kSharedTile];
        if (shared->lossless_gate_up) {
          shared_outer_tile_lossless(x_bits, *shared->lossless_gate_up, col, gate);
          shared_outer_tile_lossless(x_bits, *shared->lossless_gate_up,
                                     inter + col, up);
        } else {
          shared_outer_tile(x_bits, shared->gate_up, col, hidden, gate);
          shared_outer_tile(x_bits, shared->gate_up, inter + col, hidden, up);
        }
        shared_swiglu(gate, up, shared_act_ptr + col, kSharedTile);
        continue;
      }
      const int32_t p = task / tiles13;
      const int32_t j = (task % tiles13) * kTile;
      const int32_t e = topk_id[p];
      if (e < 0 || e >= expert_num) continue;
      if (packed_gate_up) {
        const auto* x_bits = reinterpret_cast<const uint16_t*>(input);
        (*packed_gate_up)[e].project_tile32_moe(x_bits, j, gbuf);
        (*packed_gate_up)[e].project_tile32_moe(x_bits, inter + j, ubuf);
        scalar_t* arow = act_ptr + static_cast<int64_t>(p) * inter + j;
        routed_swiglu(gbuf, ubuf, arow, kTile);
        continue;
      }
      const scalar_t* base =
          w13 + static_cast<int64_t>(e) * (2 * inter) * hidden;
      gemm_t gemm;
      for (int32_t c = 0; c < kTaskCols; c += kTile) {
        gemm.gemm(
            const_cast<scalar_t*>(input),
            const_cast<scalar_t*>(base + static_cast<int64_t>(j + c) * hidden),
            gbuf, 1, hidden, hidden, kGroup * hidden, kTile, false);
        gemm.gemm(const_cast<scalar_t*>(input),
                  const_cast<scalar_t*>(
                      base + static_cast<int64_t>(inter + j + c) * hidden),
                  ubuf, 1, hidden, hidden, kGroup * hidden, kTile, false);
        scalar_t* arow = act_ptr + static_cast<int64_t>(p) * inter + j + c;
        routed_swiglu(gbuf, ubuf, arow, kTile);
      }
    }
    }

    if (distribute_shared) {
      constexpr int32_t kTopK = QwenFfnRouting::kTopK;
      auto* out_bits = reinterpret_cast<uint16_t*>(output);
      // Each work item finishes its own W2 columns and the ordered reduction.
      #pragma omp for schedule(static) nowait
      for (int32_t task = 0; task < shared_down_tasks; ++task) {
        const int32_t col = task * kSharedTile;
        alignas(64) float partial[kTopK][kSharedTile];
        const float* local_rows[kTopK];
        for (int32_t slot = 0; slot < kTopK; ++slot) {
          local_rows[slot] = routed_down(slot, col, kSharedTile, partial[slot])
              ? partial[slot] : nullptr;
        }
        alignas(64) c10::BFloat16 shared_tile[kSharedTile];
        shared_down(col, shared_tile);
        vllm::riscv::reduce_moe_add_bf16(
            local_rows, weights, kTopK, 0, kSharedTile,
            reinterpret_cast<const uint16_t*>(shared_tile), out_bits + col);
      }
      return;
    }

    #pragma omp for schedule(static)
    for (int32_t task = 0; task < topk_num * tiles2 + shared_down_tasks;
         ++task) {
      if (task >= topk_num * tiles2) {
        const int64_t col = (task - topk_num * tiles2) * kSharedTile;
        shared_down(col, shared_out_ptr + col);
        continue;
      }
      const int32_t p = task / tiles2;
      const int32_t j = (task % tiles2) * kTile;
      routed_down(p, j, kTaskCols, down_ptr + static_cast<int64_t>(p) * hidden + j);
    }

    #pragma omp for schedule(static)
    for (int32_t task = 0; task < tiles2; ++task) {
      const int32_t j = task * kTaskCols;
      vllm::riscv::reduce_moe_add_bf16(
          rows, weights, topk_num, j, j + kTaskCols, add,
          reinterpret_cast<uint16_t*>(output));
    }
  };
  #pragma omp parallel num_threads(thread_num)
  {
    if (routing) {
      #pragma omp for schedule(static)
      for (int64_t task = 0; task < vllm::riscv::QwenRouterGate::kTasks; ++task) {
        routing->project(task);
      }
      #pragma omp master
      {
        routing->select();
        shared->sigmoid = qwen_shared_sigmoid(routing->gate);
      }
      #pragma omp barrier
    }
    if (!routing || routing->ready) {
      run_experts();
    }
  }
  return !routing || routing->ready;
}
#endif  // __riscv_zvfbfwma

template <typename scalar_t, typename w_t, typename gemm_t>
void fused_moe_impl(scalar_t* __restrict__ output, scalar_t* __restrict__ input,
                    w_t* __restrict__ w13, w_t* __restrict__ w2,
                    w_t* __restrict__ w13_bias, w_t* __restrict__ w2_bias,
                    float* __restrict__ topk_weights,
                    int32_t* __restrict__ topk_id, FusedMOEAct act_type,
                    const int32_t token_num, const int32_t expert_num,
                    const int32_t topk_num, const int32_t input_size_13,
                    const int32_t output_size_13, const int32_t input_size_2,
                    const int32_t output_size_2, const bool skip_weighted) {
  using scalar_vec_t = typename cpu_utils::VecTypeTrait<scalar_t>::vec_t;
  constexpr int32_t gemm_n_tile_size = gemm_t::NSize;
  constexpr int32_t gemm_m_tile_size = gemm_t::MaxMSize;
  constexpr int32_t min_w13_n_tile_size = 2 * gemm_n_tile_size;
  constexpr bool pack_a = gemm_t::PackA;
  static_assert(gemm_n_tile_size % 16 == 0);

  TORCH_CHECK_EQ(output_size_13 % min_w13_n_tile_size, 0);
  TORCH_CHECK_EQ(output_size_2 % gemm_n_tile_size, 0);
  TORCH_CHECK_EQ(output_size_13 / 2, input_size_2);

  const int32_t thread_num = cpu_utils::get_max_threads();

#if defined(__riscv_zvfbfwma)
  if constexpr (std::is_same_v<scalar_t, c10::BFloat16> &&
                std::is_same_v<w_t, c10::BFloat16>) {
    if (token_num == 1 && single_token_moe_enabled() &&
        act_type == FusedMOEAct::SiluAndMul && w13_bias == nullptr &&
        w2_bias == nullptr && input_size_13 % 64 == 0 &&
        input_size_2 % 128 == 0 && output_size_13 % 128 == 0 &&
        output_size_2 % 128 == 0 && output_size_13 == 2 * input_size_2) {
      fused_moe_single_token<scalar_t, gemm_t>(
          output, input, w13, w2, topk_weights, topk_id, expert_num, topk_num,
          input_size_13, input_size_2, skip_weighted);
      return;
    }
  }
#endif

  const int32_t w13_input_buffer_size = cpu_utils::round_up<64>(
      gemm_m_tile_size * input_size_13 * sizeof(scalar_t));

  const int32_t w13_n_tile_size = [&]() {
    const int64_t cache_size = cpu_utils::get_available_l2_size();
    // input buffer + output buffer + weight
    const int32_t n_size_cache_limit =
        (cache_size - w13_input_buffer_size) /
        (gemm_m_tile_size * sizeof(float) + input_size_13 * sizeof(scalar_t));
    const int32_t n_size_thread_limit =
        output_size_13 / std::max(1, thread_num / topk_num);
    const int32_t n_size = cpu_utils::round_down<min_w13_n_tile_size>(
        std::min(n_size_cache_limit, n_size_thread_limit));
    return std::max(n_size, min_w13_n_tile_size);
  }();

  const int32_t w2_input_tile_size = cpu_utils::round_up<64>(
      gemm_m_tile_size * input_size_2 * sizeof(scalar_t));
  // use w2 input buffer only when we need to pack input
  const int32_t w2_input_buffer_size =
      pack_a ? cpu_utils::round_up<64>(gemm_m_tile_size * input_size_2 *
                                       sizeof(scalar_t))
             : 0;

  const int32_t w2_n_tile_size = [&]() {
    const int64_t cache_size = cpu_utils::get_available_l2_size();
    // input tile + optional packed input + weight
    const int32_t n_size_cache_limit =
        (cache_size - (pack_a ? w2_input_buffer_size : w2_input_tile_size)) /
        (input_size_2 * sizeof(scalar_t));
    const int32_t n_size_thread_limit =
        output_size_2 / std::max(1, thread_num / topk_num);
    const int32_t n_size = cpu_utils::round_down<gemm_n_tile_size>(
        std::min(n_size_cache_limit, n_size_thread_limit));
    return std::max(n_size, gemm_n_tile_size);
  }();

  // allocate buffers
  // Sizes/offsets below are byte counts across the whole (token_num *
  // topk_num) batch, which for large hidden sizes and batch sizes can
  // exceed INT32_MAX. Use int64_t throughout to avoid silently wrapping
  // into a negative size that gets sign-extended into a huge value when
  // passed to ScratchPadManager::realloc(size_t).
  int64_t common_buffer_offset = 0;
  int64_t w13_thread_buffer_offset = 0;
  int64_t ws_thread_buffer_offset = 0;

  // common buffers
  const int64_t token_num_per_group_buffer_size =
      cpu_utils::round_up<64>(expert_num * sizeof(int32_t));
  const int64_t token_num_per_group_buffer_offset = common_buffer_offset;
  common_buffer_offset += token_num_per_group_buffer_size;

  const int64_t cu_token_num_per_group_buffer_size =
      cpu_utils::round_up<64>((expert_num + 1) * sizeof(int32_t));
  const int64_t cu_token_num_per_group_buffer_offset = common_buffer_offset;
  common_buffer_offset += cu_token_num_per_group_buffer_size;

  const int64_t expand_token_id_buffer_size = cpu_utils::round_up<64>(
      static_cast<int64_t>(token_num) * topk_num * sizeof(int32_t));
  const int64_t expand_token_id_buffer_offset = common_buffer_offset;
  common_buffer_offset += expand_token_id_buffer_size;

  const int64_t expand_token_id_index_buffer_size = cpu_utils::round_up<64>(
      static_cast<int64_t>(token_num) * topk_num * sizeof(int32_t));
  const int64_t expand_token_id_index_buffer_offset = common_buffer_offset;
  common_buffer_offset += expand_token_id_index_buffer_size;

  const int64_t w13_gemm_output_buffer_size =
      cpu_utils::round_up<64>(static_cast<int64_t>(token_num) * topk_num *
                              (output_size_13 / 2) * sizeof(scalar_t));
  const int64_t w13_gemm_output_buffer_offset = common_buffer_offset;
  common_buffer_offset += w13_gemm_output_buffer_size;

  const int64_t w2_gemm_output_buffer_size =
      cpu_utils::round_up<64>(static_cast<int64_t>(token_num) * topk_num *
                              output_size_2 * sizeof(float));
  const int64_t w2_gemm_output_buffer_offset = common_buffer_offset;
  common_buffer_offset += w2_gemm_output_buffer_size;

  // w13 GEMM thread buffers
  const int64_t w13_input_buffer_offset = w13_thread_buffer_offset;
  w13_thread_buffer_offset += w13_input_buffer_size;

  const int64_t w13_output_buffer_size = cpu_utils::round_up<64>(
      gemm_m_tile_size * w13_n_tile_size * sizeof(float));
  const int64_t w13_output_buffer_offset = w13_thread_buffer_offset;
  w13_thread_buffer_offset += w13_output_buffer_size;

  const int64_t w2_input_buffer_offset = w13_thread_buffer_offset;
  w13_thread_buffer_offset += w2_input_buffer_size;

  // Weighted sum thread buffer
  const int64_t ws_output_buffer_size =
      cpu_utils::round_up<64>(output_size_2 * sizeof(float));
  const int64_t ws_output_buffer_offset = ws_thread_buffer_offset;
  ws_thread_buffer_offset += ws_output_buffer_size;

  const int64_t buffer_size =
      common_buffer_offset +
      std::max(w13_thread_buffer_offset, ws_thread_buffer_offset) * thread_num;
  cpu_utils::ScratchPadManager::get_scratchpad_manager()->realloc(buffer_size);
  uint8_t* common_buffer_start =
      cpu_utils::ScratchPadManager::get_scratchpad_manager()
          ->get_data<uint8_t>();
  uint8_t* thread_buffer_start = common_buffer_start + common_buffer_offset;

  int32_t* __restrict__ token_num_per_group_buffer = reinterpret_cast<int32_t*>(
      common_buffer_start + token_num_per_group_buffer_offset);
  int32_t* __restrict__ cu_token_num_per_group_buffer =
      reinterpret_cast<int32_t*>(common_buffer_start +
                                 cu_token_num_per_group_buffer_offset);
  int32_t* __restrict__ expand_token_id_buffer = reinterpret_cast<int32_t*>(
      common_buffer_start + expand_token_id_buffer_offset);
  int32_t* __restrict__ expand_token_id_index_buffer =
      reinterpret_cast<int32_t*>(common_buffer_start +
                                 expand_token_id_index_buffer_offset);

  // prepare token-expert mappings
  {
    std::memset(token_num_per_group_buffer, 0, expert_num * sizeof(int32_t));
    for (int32_t i = 0; i < token_num * topk_num; ++i) {
      int32_t curr_expert_id = topk_id[i];
      ++token_num_per_group_buffer[curr_expert_id];
    }

    int32_t token_num_sum = 0;
    cu_token_num_per_group_buffer[0] = 0;
    int32_t* token_index_buffer = cu_token_num_per_group_buffer + 1;
    for (int32_t i = 0; i < expert_num; ++i) {
      token_index_buffer[i] = token_num_sum;
      token_num_sum += token_num_per_group_buffer[i];
    }

    for (int32_t i = 0; i < token_num; ++i) {
      int32_t* curr_topk_id = topk_id + i * topk_num;
      int32_t* curr_index_buffer = expand_token_id_index_buffer + i * topk_num;
      for (int32_t j = 0; j < topk_num; ++j) {
        int32_t curr_expert_id = curr_topk_id[j];
        int32_t curr_index = token_index_buffer[curr_expert_id];
        ++token_index_buffer[curr_expert_id];
        expand_token_id_buffer[curr_index] = i;
        curr_index_buffer[j] = curr_index;
      }
    }
  }

  // w13 GEMM + act
  {
    alignas(64) cpu_utils::Counter counter;
    cpu_utils::Counter* counter_ptr = &counter;

#pragma omp parallel for schedule(static, 1)
    for (int32_t thread_id = 0; thread_id < thread_num; ++thread_id) {
      const int32_t task_num_per_expert =
          (output_size_13 + w13_n_tile_size - 1) / w13_n_tile_size;
      const int32_t task_num = task_num_per_expert * expert_num;

      uint8_t* __restrict__ thread_buffer =
          thread_buffer_start + thread_id * w13_thread_buffer_offset;
      scalar_t* __restrict__ w13_input_buffer =
          reinterpret_cast<scalar_t*>(thread_buffer + w13_input_buffer_offset);
      float* __restrict__ w13_output_buffer =
          reinterpret_cast<float*>(thread_buffer + w13_output_buffer_offset);
      scalar_t* __restrict__ w13_gemm_output_buffer =
          reinterpret_cast<scalar_t*>(common_buffer_start +
                                      w13_gemm_output_buffer_offset);

      gemm_t gemm;

      const int32_t input_size_13_bytes = input_size_13 * sizeof(scalar_t);
      const int32_t w13_n_group_stride =
          gemm_t::WeightOCGroupSize * input_size_13;
      const int32_t w13_n_tile_stride = gemm_n_tile_size * input_size_13;

      for (;;) {
        int32_t task_id = counter_ptr->acquire_counter();
        if (task_id >= task_num) {
          break;
        }

        const int32_t curr_expert_id = task_id / task_num_per_expert;
        const int32_t curr_output_group_id = task_id % task_num_per_expert;
        const int32_t curr_token_num =
            token_num_per_group_buffer[curr_expert_id];
        if (curr_token_num == 0) {
          continue;
        }

        const int32_t actual_n_tile_size =
            std::min(w13_n_tile_size,
                     output_size_13 - curr_output_group_id * w13_n_tile_size);
        const int32_t* __restrict__ curr_expand_token_id_buffer =
            expand_token_id_buffer +
            cu_token_num_per_group_buffer[curr_expert_id];
        scalar_t* __restrict__ curr_w13_gemm_output_buffer =
            w13_gemm_output_buffer +
            cu_token_num_per_group_buffer[curr_expert_id] *
                (output_size_13 / 2) +
            curr_output_group_id * w13_n_tile_size / 2;

        w_t* __restrict__ w13_weight_ptr_0 = nullptr;
        w_t* __restrict__ w13_weight_ptr_1 = nullptr;
        w_t* __restrict__ w13_bias_ptr_0 = nullptr;
        w_t* __restrict__ w13_bias_ptr_1 = nullptr;
        if (act_type == FusedMOEAct::SwigluOAIAndMul) {
          // For SwigluOAIAndMul, up and down weights are interleaved
          w13_weight_ptr_0 =
              w13 + curr_expert_id * input_size_13 * output_size_13 +
              curr_output_group_id * w13_n_tile_size * input_size_13;
          w13_weight_ptr_1 =
              w13_weight_ptr_0 + actual_n_tile_size / 2 * input_size_13;
          if (w13_bias != nullptr) {
            w13_bias_ptr_0 = w13_bias + curr_expert_id * output_size_13 +
                             curr_output_group_id * w13_n_tile_size;
            w13_bias_ptr_1 = w13_bias_ptr_0 + actual_n_tile_size / 2;
          }
        } else {
          w13_weight_ptr_0 =
              w13 + curr_expert_id * input_size_13 * output_size_13 +
              curr_output_group_id * (w13_n_tile_size / 2) * input_size_13;
          w13_weight_ptr_1 =
              w13_weight_ptr_0 + output_size_13 / 2 * input_size_13;
          if (w13_bias != nullptr) {
            w13_bias_ptr_0 = w13_bias + curr_expert_id * output_size_13 +
                             curr_output_group_id * (w13_n_tile_size / 2);
            w13_bias_ptr_1 = w13_bias_ptr_0 + output_size_13 / 2;
          }
        }

        scalar_t* __restrict__ curr_w13_input_buffer = w13_input_buffer;
        for (int32_t token_idx = 0; token_idx < curr_token_num;
             token_idx += gemm_m_tile_size) {
          const int32_t actual_token_num =
              std::min(gemm_m_tile_size, curr_token_num - token_idx);

          scalar_t* __restrict__ curr_w13_gemm_input_buffer = nullptr;
          if constexpr (pack_a) {
            // copy and pack inputs
            curr_w13_gemm_input_buffer = w13_input_buffer;
            const scalar_t* w13_input_rows[gemm_m_tile_size];
            for (int32_t i = 0; i < actual_token_num; ++i) {
              w13_input_rows[i] =
                  input + curr_expand_token_id_buffer[i] * input_size_13;
            }
            gemm_t::pack_input_from_rows(w13_input_rows,
                                         curr_w13_gemm_input_buffer,
                                         actual_token_num, input_size_13);
            curr_expand_token_id_buffer += actual_token_num;
          } else {
            // copy inputs
            curr_w13_gemm_input_buffer = curr_w13_input_buffer;
            scalar_t* __restrict__ curr_w13_input_buffer_iter =
                curr_w13_input_buffer;
            for (int32_t i = 0; i < actual_token_num; ++i) {
              const int32_t curr_token_id = curr_expand_token_id_buffer[i];
              int8_t* __restrict__ curr_input_iter = reinterpret_cast<int8_t*>(
                  input + curr_token_id * input_size_13);
              int8_t* __restrict__ curr_output_iter =
                  reinterpret_cast<int8_t*>(curr_w13_input_buffer_iter);
              int32_t j = 0;
              for (; j < input_size_13_bytes - 64; j += 64) {
                vec_op::INT8Vec64 vec(curr_input_iter);
                vec.save(curr_output_iter);
                curr_input_iter += 64;
                curr_output_iter += 64;
              }
              vec_op::INT8Vec64 vec(curr_input_iter);
              vec.save(curr_output_iter, input_size_13_bytes - j);

              // update
              curr_w13_input_buffer_iter += input_size_13;
            }
            // update
            curr_expand_token_id_buffer += actual_token_num;
          }

          // gemm + act
          {
            scalar_t* __restrict__ w13_weight_ptr_0_iter = w13_weight_ptr_0;
            scalar_t* __restrict__ w13_weight_ptr_1_iter = w13_weight_ptr_1;
            scalar_t* __restrict__ w13_bias_ptr_0_iter = w13_bias_ptr_0;
            scalar_t* __restrict__ w13_bias_ptr_1_iter = w13_bias_ptr_1;
            float* __restrict__ w13_output_buffer_0_iter = w13_output_buffer;
            float* __restrict__ w13_output_buffer_1_iter =
                w13_output_buffer + actual_n_tile_size / 2;
            for (int32_t i = 0; i < actual_n_tile_size;
                 i += min_w13_n_tile_size) {
              gemm.gemm(curr_w13_gemm_input_buffer, w13_weight_ptr_0_iter,
                        w13_output_buffer_0_iter, actual_token_num,
                        input_size_13, input_size_13, w13_n_group_stride,
                        actual_n_tile_size, false);

              if (w13_bias != nullptr) {
                cpu_micro_gemm::add_bias_epilogue<gemm_n_tile_size>(
                    w13_output_buffer_0_iter, w13_output_buffer_0_iter,
                    w13_bias_ptr_0_iter, actual_token_num, actual_n_tile_size,
                    actual_n_tile_size);
                w13_bias_ptr_0_iter += gemm_n_tile_size;
              }

              gemm.gemm(curr_w13_gemm_input_buffer, w13_weight_ptr_1_iter,
                        w13_output_buffer_1_iter, actual_token_num,
                        input_size_13, input_size_13, w13_n_group_stride,
                        actual_n_tile_size, false);

              if (w13_bias != nullptr) {
                cpu_micro_gemm::add_bias_epilogue<gemm_n_tile_size>(
                    w13_output_buffer_1_iter, w13_output_buffer_1_iter,
                    w13_bias_ptr_1_iter, actual_token_num, actual_n_tile_size,
                    actual_n_tile_size);
                w13_bias_ptr_1_iter += gemm_n_tile_size;
              }

              // update
              w13_weight_ptr_0_iter += w13_n_tile_stride;
              w13_weight_ptr_1_iter += w13_n_tile_stride;
              w13_output_buffer_0_iter += gemm_n_tile_size;
              w13_output_buffer_1_iter += gemm_n_tile_size;
            }

            apply_gated_act(act_type, w13_output_buffer,
                            curr_w13_gemm_output_buffer, actual_token_num,
                            actual_n_tile_size, actual_n_tile_size,
                            output_size_13 / 2);

            // update
            curr_w13_gemm_output_buffer +=
                gemm_m_tile_size * (output_size_13 / 2);
          }
        }
      }
    }
  }

  // w2 GEMM
  {
    alignas(64) cpu_utils::Counter counter;
    cpu_utils::Counter* counter_ptr = &counter;

#pragma omp parallel for schedule(static, 1)
    for (int32_t thread_id = 0; thread_id < thread_num; ++thread_id) {
      const int32_t task_num_per_expert =
          (output_size_2 + w2_n_tile_size - 1) / w2_n_tile_size;
      const int32_t task_num = task_num_per_expert * expert_num;
      scalar_t* __restrict__ w13_gemm_output_buffer =
          reinterpret_cast<scalar_t*>(common_buffer_start +
                                      w13_gemm_output_buffer_offset);
      float* __restrict__ w2_gemm_output_buffer = reinterpret_cast<float*>(
          common_buffer_start + w2_gemm_output_buffer_offset);

      gemm_t gemm;

      const int32_t w2_n_tile_stride = gemm_n_tile_size * input_size_2;
      const int32_t w2_n_group_stride =
          gemm_t::WeightOCGroupSize * input_size_2;

      for (;;) {
        int32_t task_id = counter_ptr->acquire_counter();
        if (task_id >= task_num) {
          break;
        }

        const int32_t curr_expert_id = task_id / task_num_per_expert;
        const int32_t curr_output_group_id = task_id % task_num_per_expert;
        const int32_t curr_token_num =
            token_num_per_group_buffer[curr_expert_id];
        if (curr_token_num == 0) {
          continue;
        }

        const int32_t actual_n_tile_size =
            std::min(w2_n_tile_size,
                     output_size_2 - curr_output_group_id * w2_n_tile_size);
        scalar_t* __restrict__ curr_w13_gemm_output_buffer =
            w13_gemm_output_buffer +
            cu_token_num_per_group_buffer[curr_expert_id] * input_size_2;
        float* __restrict__ curr_w2_gemm_output_buffer =
            w2_gemm_output_buffer +
            cu_token_num_per_group_buffer[curr_expert_id] * output_size_2 +
            curr_output_group_id * w2_n_tile_size;
        scalar_t* __restrict__ w2_weight_ptr =
            w2 + curr_expert_id * output_size_2 * input_size_2 +
            curr_output_group_id * w2_n_tile_size * input_size_2;
        scalar_t* __restrict__ w2_bias_ptr = nullptr;
        if (w2_bias != nullptr) {
          w2_bias_ptr = w2_bias + curr_expert_id * output_size_2 +
                        curr_output_group_id * w2_n_tile_size;
        }

        for (int32_t token_idx = 0; token_idx < curr_token_num;
             token_idx += gemm_m_tile_size) {
          const int32_t actual_token_num =
              std::min(gemm_m_tile_size, curr_token_num - token_idx);
          scalar_t* __restrict__ curr_w2_gemm_input_buffer =
              curr_w13_gemm_output_buffer;
          if constexpr (pack_a) {
            uint8_t* __restrict__ thread_buffer =
                thread_buffer_start + thread_id * w13_thread_buffer_offset;
            scalar_t* __restrict__ w2_input_buffer =
                reinterpret_cast<scalar_t*>(thread_buffer +
                                            w2_input_buffer_offset);
            curr_w2_gemm_input_buffer = w2_input_buffer;
            const scalar_t* w2_input_rows[gemm_m_tile_size];
            for (int32_t i = 0; i < actual_token_num; ++i) {
              w2_input_rows[i] = curr_w13_gemm_output_buffer + i * input_size_2;
            }
            gemm_t::pack_input_from_rows(w2_input_rows,
                                         curr_w2_gemm_input_buffer,
                                         actual_token_num, input_size_2);
          }

          scalar_t* __restrict__ w2_weight_ptr_iter = w2_weight_ptr;
          scalar_t* __restrict__ w2_bias_ptr_iter = w2_bias_ptr;
          float* __restrict__ curr_w2_gemm_output_buffer_iter =
              curr_w2_gemm_output_buffer;
          for (int32_t i = 0; i < actual_n_tile_size; i += gemm_n_tile_size) {
            gemm.gemm(curr_w2_gemm_input_buffer, w2_weight_ptr_iter,
                      curr_w2_gemm_output_buffer_iter, actual_token_num,
                      input_size_2, input_size_2, w2_n_group_stride,
                      output_size_2, false);

            if (w2_bias != nullptr) {
              cpu_micro_gemm::add_bias_epilogue<gemm_n_tile_size>(
                  curr_w2_gemm_output_buffer_iter,
                  curr_w2_gemm_output_buffer_iter, w2_bias_ptr_iter,
                  actual_token_num, output_size_2, output_size_2);
              w2_bias_ptr_iter += gemm_n_tile_size;
            }

            w2_weight_ptr_iter += w2_n_tile_stride;
            curr_w2_gemm_output_buffer_iter += gemm_n_tile_size;
          }

          // update
          curr_w13_gemm_output_buffer += gemm_m_tile_size * input_size_2;
          curr_w2_gemm_output_buffer += gemm_m_tile_size * output_size_2;
        }
      }
    }
  }

  // weighted sum
  {
    alignas(64) cpu_utils::Counter counter;
    cpu_utils::Counter* counter_ptr = &counter;

#pragma omp parallel for schedule(static, 1)
    for (int32_t thread_id = 0; thread_id < thread_num; ++thread_id) {
      const int32_t task_num = token_num;
      uint8_t* __restrict__ thread_buffer =
          thread_buffer_start + thread_id * ws_thread_buffer_offset;
      float* __restrict__ ws_output_buffer =
          reinterpret_cast<float*>(thread_buffer + ws_output_buffer_offset);
      float* __restrict__ w2_gemm_output_buffer = reinterpret_cast<float*>(
          common_buffer_start + w2_gemm_output_buffer_offset);

      for (;;) {
        int32_t task_id = counter_ptr->acquire_counter();
        if (task_id >= task_num) {
          break;
        }

        int32_t token_id = task_id;
        int32_t* __restrict__ curr_expand_token_id_index_buffer =
            expand_token_id_index_buffer + token_id * topk_num;
        float* __restrict__ curr_weight = topk_weights + token_id * topk_num;
        scalar_t* __restrict__ curr_output_buffer =
            output + token_id * output_size_2;

        if (skip_weighted) {
          // Only for topk_num == 1
          *curr_weight = 1.0f;
        }

        if (topk_num > 1) {
          {
            int32_t w2_output_idx = curr_expand_token_id_index_buffer[0];
            float* __restrict__ w2_output_iter =
                w2_gemm_output_buffer + w2_output_idx * output_size_2;
            float* __restrict__ ws_output_buffer_iter = ws_output_buffer;
            vec_op::FP32Vec16 weight_vec(curr_weight[0]);
            for (int32_t i = 0; i < output_size_2; i += 16) {
              vec_op::FP32Vec16 vec(w2_output_iter);
              vec = vec * weight_vec;
              vec.save(ws_output_buffer_iter);

              // update
              w2_output_iter += 16;
              ws_output_buffer_iter += 16;
            }
          }

          {
            for (int32_t idx = 1; idx < topk_num - 1; ++idx) {
              int32_t w2_output_idx = curr_expand_token_id_index_buffer[idx];
              float* __restrict__ w2_output_iter =
                  w2_gemm_output_buffer + w2_output_idx * output_size_2;
              float* __restrict__ ws_output_buffer_iter = ws_output_buffer;
              vec_op::FP32Vec16 weight_vec(curr_weight[idx]);
              for (int32_t i = 0; i < output_size_2; i += 16) {
                vec_op::FP32Vec16 vec(w2_output_iter);
                vec_op::FP32Vec16 sum(ws_output_buffer_iter);
                sum = sum + vec * weight_vec;
                sum.save(ws_output_buffer_iter);

                // update
                w2_output_iter += 16;
                ws_output_buffer_iter += 16;
              }
            }
          }

          {
            int32_t idx = topk_num - 1;
            int32_t w2_output_idx = curr_expand_token_id_index_buffer[idx];
            float* __restrict__ w2_output_iter =
                w2_gemm_output_buffer + w2_output_idx * output_size_2;
            float* __restrict__ ws_output_buffer_iter = ws_output_buffer;
            scalar_t* __restrict__ curr_output_buffer_iter = curr_output_buffer;
            vec_op::FP32Vec16 weight_vec(curr_weight[idx]);
            for (int32_t i = 0; i < output_size_2; i += 16) {
              vec_op::FP32Vec16 vec(w2_output_iter);
              vec_op::FP32Vec16 sum(ws_output_buffer_iter);
              sum = sum + vec * weight_vec;
              scalar_vec_t out_vec(sum);
              out_vec.save(curr_output_buffer_iter);

              // update
              w2_output_iter += 16;
              ws_output_buffer_iter += 16;
              curr_output_buffer_iter += 16;
            }
          }
        } else {
          int32_t w2_output_idx = curr_expand_token_id_index_buffer[0];
          float* __restrict__ w2_output_iter =
              w2_gemm_output_buffer + w2_output_idx * output_size_2;
          scalar_t* __restrict__ curr_output_buffer_iter = curr_output_buffer;
          vec_op::FP32Vec16 weight_vec(curr_weight[0]);
          for (int32_t i = 0; i < output_size_2; i += 16) {
            vec_op::FP32Vec16 vec(w2_output_iter);
            vec = vec * weight_vec;
            scalar_vec_t out_vec(vec);
            out_vec.save(curr_output_buffer_iter);

            // update
            w2_output_iter += 16;
            curr_output_buffer_iter += 16;
          }
        }
      }
    }
  }
}

}  // namespace

void prepack_moe_weight(
    const torch::Tensor& weight,  // [expert_num, output_size, input_size]
    torch::Tensor& packed_weight, const std::string& isa) {
  TORCH_CHECK(weight.is_contiguous());
  const int32_t expert_num = weight.size(0);
  const int32_t output_size = weight.size(1);
  const int32_t input_size = weight.size(2);
  TORCH_CHECK_EQ(output_size % 32, 0);
  const int64_t expert_stride = weight.stride(0);
  cpu_utils::ISA isa_type = cpu_utils::get_isa(isa);

  VLLM_DISPATCH_FLOATING_TYPES(
      weight.scalar_type(), "prepack_moe_weight", [&]() {
        CPU_ISA_DISPATCH_IMPL(isa_type, [&]() {
          scalar_t* weight_ptr = weight.data_ptr<scalar_t>();
          scalar_t* packed_weight_ptr = packed_weight.data_ptr<scalar_t>();
          prepack_moe_weight_impl<scalar_t, gemm_t>(
              weight_ptr, packed_weight_ptr, expert_num, output_size,
              input_size, expert_stride);
        });
      });
}

void cpu_fused_moe(
    torch::Tensor& output,       // [token_num, output_size_2]
    const torch::Tensor& input,  // [token_num, input_size_13]
    const torch::Tensor&
        w13,  // [expert_num, output_size_13, input_size_13], packed
    const torch::Tensor&
        w2,  // [expert_num, output_size_2, input_size_2], packed
    const std::optional<torch::Tensor>&
        w13_bias,  // [expert_num, output_size_13]
    const std::optional<torch::Tensor>& w2_bias,  // [expert_num, output_size_2]
    const torch::Tensor& topk_weights,            // [token_num, k], float32
    const torch::Tensor& topk_id,                 // [token_num, k], int32
    const bool skip_weighted, const std::string& act, const std::string& isa) {
  const int32_t token_num = input.size(0);
  const int32_t input_size_13 = input.size(1);
  const int64_t input_stride = input.stride(0);
  TORCH_CHECK_EQ(input_stride, input_size_13);
  const int32_t expert_num = w13.size(0);
  const int32_t output_size_13 = w13.size(1);
  const int32_t input_size_2 = w2.size(2);
  const int32_t output_size_2 = w2.size(1);
  const int32_t topk_num = topk_id.size(1);
  const FusedMOEAct act_type = cpu_fused_moe_utils::get_act_type(act);
  cpu_utils::ISA isa_type = cpu_utils::get_isa(isa);
  TORCH_CHECK(!skip_weighted || topk_num == 1,
              "skip_weighted is only supported for topk=1 on CPU");

  VLLM_DISPATCH_FLOATING_TYPES(w13.scalar_type(), "cpu_fused_moe", [&]() {
    CPU_ISA_DISPATCH_IMPL(isa_type, [&]() {
      fused_moe_impl<scalar_t, scalar_t, gemm_t>(
          output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
          w13.data_ptr<scalar_t>(), w2.data_ptr<scalar_t>(),
          w13_bias.has_value() ? w13_bias->data_ptr<scalar_t>() : nullptr,
          w2_bias.has_value() ? w2_bias->data_ptr<scalar_t>() : nullptr,
          topk_weights.data_ptr<float>(), topk_id.data_ptr<int32_t>(), act_type,
          token_num, expert_num, topk_num, input_size_13, output_size_13,
          input_size_2, output_size_2, skip_weighted);
    });
  });
}

#if defined(__riscv_zvfbfwma)
at::Tensor qwen_shared_forward(const at::Tensor& xc,
                               const at::Tensor& shared_gu_w,
                               const at::Tensor& shared_down_w,
                               float shared_gate_value, int64_t hidden,
                               int64_t inter) {
  static thread_local at::Tensor gate_up_cache;
  static thread_local at::Tensor act_cache;
  static thread_local at::Tensor shared_cache;
  if (!gate_up_cache.defined() || gate_up_cache.size(1) != 2 * inter) {
    gate_up_cache = at::empty({1, 2 * inter}, xc.options());
  }
  if (!act_cache.defined() || act_cache.size(1) != inter) {
    act_cache = at::empty({1, inter}, xc.options());
  }
  if (!shared_cache.defined() || shared_cache.size(1) != hidden) {
    shared_cache = at::empty({1, hidden}, xc.options());
  }
  at::Tensor& gate_up = gate_up_cache;
  vllm::riscv::riscv_linear(xc, shared_gu_w, 2 * inter, std::nullopt, false,
                            gate_up);
  at::Tensor& act = act_cache;
  const at::BFloat16* gu = gate_up.data_ptr<at::BFloat16>();
  shared_swiglu(gu, gu + inter, act.data_ptr<at::BFloat16>(), inter);
  at::Tensor& shared = shared_cache;
  vllm::riscv::riscv_linear(act, shared_down_w, hidden, std::nullopt, false,
                            shared);
  const float sig = static_cast<float>(
      static_cast<at::BFloat16>(1.0f / (1.0f + std::exp(-shared_gate_value))));
  at::BFloat16* shared_ptr = shared.data_ptr<at::BFloat16>();
  for (int64_t i = 0; i < hidden; ++i) {
    shared_ptr[i] =
        static_cast<at::BFloat16>(static_cast<float>(shared_ptr[i]) * sig);
  }
  return shared;
}

void qwen_ffn_single_token(const at::Tensor& x, const at::Tensor& gate_w,
                           const at::Tensor& shared_gu_w,
                           const at::Tensor& shared_down_w,
                           const std::optional<at::Tensor>& shared_gate_w,
                           const at::Tensor& w13, const at::Tensor& w2,
                           int64_t topk, bool renormalize, at::Tensor& out) {
  TORCH_CHECK(
      x.dim() == 2 && x.size(0) == 1 && x.scalar_type() == at::kBFloat16,
      "qwen_ffn_single_token expects BF16 [1, H] input");
  TORCH_CHECK(w13.dim() == 3 && w2.dim() == 3 &&
                  w13.scalar_type() == at::kBFloat16 &&
                  w2.scalar_type() == at::kBFloat16,
              "qwen_ffn_single_token expects 3D BF16 expert weights");
  const int64_t hidden = x.size(1);
  const int64_t experts = w13.size(0);
  const int64_t inter = w2.size(2);
  TORCH_CHECK(w13.size(1) == 2 * inter && w2.size(1) == hidden,
              "qwen_ffn_single_token expert shape mismatch");
  TORCH_CHECK(topk > 0 && topk <= experts, "invalid top-k");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == 1 && out.size(1) == hidden &&
                  out.scalar_type() == at::kBFloat16,
              "qwen_ffn_single_token output shape mismatch");

  const at::Tensor xc = x.contiguous();
  const at::Tensor w13c = w13.contiguous();
  const at::Tensor w2c = w2.contiguous();

  const bool combined_gate = !shared_gate_w.has_value();
  int64_t gate_n = experts;
  if (combined_gate) {
    gate_n =
        gate_w.dim() == 3 ? gate_w.size(0) * gate_w.size(2) : gate_w.size(0);
    TORCH_CHECK(gate_n > experts,
                "combined gate weight must include the shared gate");
  }
  at::Tensor logits = at::empty({1, gate_n}, xc.options());
  vllm::riscv::riscv_linear(xc, gate_w, gate_n, std::nullopt, false, logits);
  const at::BFloat16* logit_ptr = logits.data_ptr<at::BFloat16>();

  std::vector<int32_t> ids(static_cast<size_t>(topk));
  std::vector<float> vals(static_cast<size_t>(topk));
  for (int64_t t = 0; t < topk; ++t) {
    int32_t best = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int64_t e = 0; e < experts; ++e) {
      bool used = false;
      for (int64_t u = 0; u < t; ++u) {
        if (ids[u] == e) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const float v = static_cast<float>(logit_ptr[e]);
      if (v > best_val) {
        best_val = v;
        best = static_cast<int32_t>(e);
      }
    }
    ids[t] = best;
    vals[t] = best_val;
  }

  if (renormalize) {
    float max_val = vals[0];
    for (int64_t t = 1; t < topk; ++t) max_val = std::max(max_val, vals[t]);
    float sum = 0.0f;
    for (int64_t t = 0; t < topk; ++t) {
      vals[t] = std::exp(vals[t] - max_val);
      sum += vals[t];
    }
    for (int64_t t = 0; t < topk; ++t) vals[t] /= sum;
  } else {
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int64_t e = 0; e < experts; ++e) {
      max_logit = std::max(max_logit, static_cast<float>(logit_ptr[e]));
    }
    float logz = 0.0f;
    for (int64_t e = 0; e < experts; ++e) {
      logz += std::exp(static_cast<float>(logit_ptr[e]) - max_logit);
    }
    logz = max_logit + std::log(logz);
    for (int64_t t = 0; t < topk; ++t) vals[t] = std::exp(vals[t] - logz);
  }

  float shared_gate_value;
  if (combined_gate) {
    shared_gate_value = static_cast<float>(logit_ptr[experts]);
  } else {
    static thread_local at::Tensor shared_gate_cache;
    if (!shared_gate_cache.defined()) {
      shared_gate_cache = at::empty({1, 1}, xc.options());
    }
    vllm::riscv::riscv_linear(xc, *shared_gate_w, 1, std::nullopt, false,
                              shared_gate_cache);
    at::Tensor& shared_gate = shared_gate_cache;
    shared_gate_value =
        static_cast<float>(shared_gate.data_ptr<at::BFloat16>()[0]);
  }
  at::Tensor shared = qwen_shared_forward(xc, shared_gu_w, shared_down_w,
                                          shared_gate_value, hidden, inter);
  const at::BFloat16* shared_ptr = shared.data_ptr<at::BFloat16>();

  using gemm_t = cpu_micro_gemm::MicroGemm<cpu_utils::ISA::VEC, c10::BFloat16>;
  fused_moe_single_token<c10::BFloat16, gemm_t>(
      out.data_ptr<c10::BFloat16>(), xc.data_ptr<c10::BFloat16>(),
      w13c.data_ptr<c10::BFloat16>(), w2c.data_ptr<c10::BFloat16>(),
      vals.data(), ids.data(), static_cast<int32_t>(experts),
      static_cast<int32_t>(topk), static_cast<int32_t>(hidden),
      static_cast<int32_t>(inter), false, shared_ptr);
}

static void qwen_shared_routed_single_token_impl(
    const at::Tensor& x, const at::Tensor& shared_gu_w,
    const at::Tensor& shared_down_w, const at::Tensor& shared_gate_w,
    const at::Tensor& w13, const at::Tensor& w2, const at::Tensor& topk_weights,
    const at::Tensor& topk_ids, std::optional<float> precomputed_gate,
    at::Tensor& out, const vllm::riscv::LosslessExpertDown* packed_down = nullptr,
    const vllm::riscv::LosslessExpertGateUp* packed_gate_up = nullptr) {
  TORCH_CHECK(
      x.dim() == 2 && x.size(0) == 1 && x.scalar_type() == at::kBFloat16,
      "qwen_shared_routed_single_token expects BF16 [1, H] input");
  TORCH_CHECK(w13.dim() == 3 && w2.dim() == 3 &&
                  w13.scalar_type() == at::kBFloat16 &&
                  w2.scalar_type() == at::kBFloat16,
              "qwen_shared_routed_single_token expects 3D BF16 weights");
  const int64_t hidden = x.size(1);
  const int64_t experts = w13.size(0);
  const int64_t inter = w2.size(2);
  TORCH_CHECK(w13.size(1) == 2 * inter && w2.size(1) == hidden,
              "qwen_shared_routed_single_token expert shape mismatch");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat &&
                  topk_ids.scalar_type() == at::kInt &&
                  topk_weights.numel() == topk_ids.numel() &&
                  topk_weights.numel() > 0,
              "invalid top-k tensors");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == 1 && out.size(1) == hidden &&
                  out.scalar_type() == at::kBFloat16,
              "qwen_shared_routed_single_token output shape mismatch");

  const at::Tensor xc = x.contiguous();
  const at::Tensor w13c =
      packed_gate_up ? at::Tensor() : w13.contiguous();
  const at::Tensor w2c = packed_down ? at::Tensor() : w2.contiguous();
  const at::Tensor tw = topk_weights.contiguous();
  const at::Tensor ti = topk_ids.contiguous();

  float gate_value;
  if (precomputed_gate) {
    gate_value = *precomputed_gate;
  } else {
    static thread_local at::Tensor gate_cache = at::empty({1, 1}, xc.options());
    vllm::riscv::riscv_linear(xc, shared_gate_w, 1, std::nullopt, false, gate_cache);
    gate_value = static_cast<float>(gate_cache.const_data_ptr<at::BFloat16>()[0]);
  }
  constexpr int64_t tile = vllm::riscv::kPackTile;
  const bool joint = qwen_shared_team_enabled() &&
                     hidden % tile == 0 && inter % tile == 0 &&
                     qwen_packed_matrix(shared_gu_w, 2 * inter, hidden) &&
                     qwen_packed_matrix(shared_down_w, hidden, inter);
  at::Tensor shared;
  SharedExpert weights{};
  if (joint) {
    weights = {
        reinterpret_cast<const uint16_t*>(shared_gu_w.const_data_ptr()),
        reinterpret_cast<const uint16_t*>(shared_down_w.const_data_ptr()),
        qwen_shared_sigmoid(gate_value)};
  } else {
    shared = qwen_shared_forward(xc, shared_gu_w, shared_down_w, gate_value,
                                 hidden, inter);
  }

  using gemm_t = cpu_micro_gemm::MicroGemm<cpu_utils::ISA::VEC, c10::BFloat16>;
  fused_moe_single_token<c10::BFloat16, gemm_t>(
      out.data_ptr<c10::BFloat16>(), xc.data_ptr<c10::BFloat16>(),
      packed_gate_up ? nullptr : w13c.data_ptr<c10::BFloat16>(),
      packed_down ? nullptr : w2c.data_ptr<c10::BFloat16>(),
      tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
      static_cast<int32_t>(experts), static_cast<int32_t>(topk_weights.numel()),
      static_cast<int32_t>(hidden), static_cast<int32_t>(inter), false,
      joint ? nullptr : shared.data_ptr<at::BFloat16>(),
      joint ? &weights : nullptr, nullptr, packed_down, packed_gate_up);
}

void qwen_shared_routed_single_token(
    const at::Tensor& x, const at::Tensor& shared_gu_w,
    const at::Tensor& shared_down_w, const at::Tensor& shared_gate_w,
    const at::Tensor& w13, const at::Tensor& w2, const at::Tensor& topk_weights,
    const at::Tensor& topk_ids, at::Tensor& out) {
  qwen_shared_routed_single_token_impl(x, shared_gu_w, shared_down_w,
      shared_gate_w, w13, w2, topk_weights, topk_ids, std::nullopt, out);
}

namespace {

bool qwen_rvv_top8_enabled() {
  static const bool enabled = []() {
    const char* flag = std::getenv("VLLM_RVV_FFN_TOP8");
    return flag && std::atoi(flag) != 0;
  }();
  return enabled;
}

bool qwen_rvv_softmax_enabled() {
  static const bool enabled = []() {
    const char* flag = std::getenv("VLLM_RVV_FFN_SOFTMAX");
    return flag && std::atoi(flag) != 0;
  }();
  return enabled;
}

bool qwen_dense_bf16(const at::Tensor& tensor, at::IntArrayRef shape) {
  return tensor.is_cpu() && tensor.scalar_type() == at::kBFloat16 &&
         tensor.is_contiguous() && tensor.sizes() == shape;
}

bool can_fuse_qwen_top8(const at::Tensor& x, const at::Tensor& gate_w,
                       const at::Tensor& shared_gu_w,
                       const at::Tensor& shared_down_w,
                       const at::Tensor& shared_gate_w, const at::Tensor& w13,
                       const at::Tensor& w2, bool packed_both = false) {
  constexpr int64_t kExperts = vllm::riscv::QwenRouterGate::kExperts;
  constexpr int64_t kHidden = vllm::riscv::QwenRouterGate::kHidden;
  constexpr int64_t kTile = vllm::riscv::kPackTile;
  constexpr int64_t kThreads = vllm::riscv::QwenRouterGate::kTasks;
  if (!qwen_rvv_top8_enabled() || !qwen_rvv_softmax_enabled() ||
      !qwen_shared_team_enabled() || at::get_num_threads() != kThreads ||
      cpu_utils::get_max_threads() != kThreads || at::in_parallel_region() ||
      !qwen_dense_bf16(x, {1, kHidden}) || w2.dim() != 3) {
    return false;
  }
  const int64_t inter = w2.size(2);
  if (!(inter > 0 && inter % kTile == 0)) {
    return false;
  }
  if (!packed_both &&
      (!qwen_dense_bf16(w13, {kExperts, 2 * inter, kHidden}) ||
       !qwen_dense_bf16(w2, {kExperts, kHidden, inter}))) {
    return false;
  }
  const bool router_ok =
      qwen_packed_matrix(gate_w, kExperts, kHidden) ||
      qwen_dense_bf16(gate_w, {kThreads, kHidden,
                               vllm::riscv::kNarrowBf16Tile});
  return router_ok &&
         qwen_packed_matrix(shared_gate_w, kTile, kHidden) &&
         qwen_packed_matrix(shared_gu_w, 2 * inter, kHidden) &&
         qwen_packed_matrix(shared_down_w, kHidden, inter);
}

void run_fused_qwen_top8(const at::Tensor& x, const at::Tensor& gate_w,
                        const at::Tensor& shared_gu_w,
                        const at::Tensor& shared_down_w,
                        const at::Tensor& shared_gate_w, const at::Tensor& w13,
                        const at::Tensor& w2, at::Tensor& out,
                        const vllm::riscv::LosslessExpertDown* packed_down = nullptr,
                        const vllm::riscv::LosslessExpertGateUp* packed_gate_up = nullptr,
                        const vllm::riscv::LosslessBf16Gemv* shared_gate_up = nullptr,
                        const vllm::riscv::LosslessBf16Gemv* shared_down = nullptr) {
  constexpr int64_t kExperts = vllm::riscv::QwenRouterGate::kExperts;
  constexpr int64_t kHidden = vllm::riscv::QwenRouterGate::kHidden;
  constexpr int64_t kTopK = QwenFfnRouting::kTopK;
  const int64_t inter = w2.size(2);
  const auto bits = [](const at::Tensor& tensor) {
    return reinterpret_cast<const uint16_t*>(tensor.const_data_ptr());
  };
  const bool narrow = gate_w.dim() == 3 && gate_w.size(2) ==
      vllm::riscv::kNarrowBf16Tile;
  QwenFfnRouting routing(bits(x), bits(gate_w), bits(shared_gate_w), narrow);
  SharedExpert shared{bits(shared_gu_w), bits(shared_down_w), 0.0f,
                      shared_gate_up, shared_down};
  using bf16 = c10::BFloat16;
  using gemm_t = cpu_micro_gemm::MicroGemm<cpu_utils::ISA::VEC, bf16>;
  const bf16* w13_ptr =
      packed_gate_up ? nullptr : w13.const_data_ptr<bf16>();
  const bf16* w2_ptr = packed_down ? nullptr : w2.const_data_ptr<bf16>();
  if (fused_moe_single_token<bf16, gemm_t>(
          out.data_ptr<bf16>(), x.const_data_ptr<bf16>(),
          w13_ptr, w2_ptr,
          routing.weights, routing.ids, kExperts, kTopK, kHidden, inter,
          false, nullptr, &shared, &routing, packed_down, packed_gate_up)) {
    return;
  }
  // The RVV softmax guard requested the original BF16 ATen result.
  auto selected = at::from_blob(routing.selected, {1, kTopK}, x.options());
  auto ids = at::from_blob(routing.ids, {1, kTopK}, x.options().dtype(at::kInt));
  auto weights = at::softmax(selected, -1).to(at::kFloat);
  qwen_shared_routed_single_token_impl(x, shared_gu_w, shared_down_w,
      shared_gate_w, w13, w2, weights, ids, routing.gate, out,
      packed_down, packed_gate_up);
}

std::optional<at::Tensor> try_qwen_shared_routed_top8_single_token(
    const at::Tensor& x, const at::Tensor& gate_w, const at::Tensor& shared_gu_w,
    const at::Tensor& shared_down_w, const at::Tensor& shared_gate_w,
    const at::Tensor& w13, const at::Tensor& w2) {
  if (!can_fuse_qwen_top8(x, gate_w, shared_gu_w, shared_down_w, shared_gate_w,
                         w13, w2)) {
    return std::nullopt;
  }
  static thread_local at::Tensor out_cache;
  if (!out_cache.defined() || out_cache.scalar_type() != x.scalar_type() ||
      out_cache.sizes() != x.sizes() || out_cache.device() != x.device()) {
    out_cache = at::empty_like(x);
  }
  auto& out = out_cache;
  run_fused_qwen_top8(x, gate_w, shared_gu_w, shared_down_w, shared_gate_w,
                     w13, w2, out);
  return out;
}

}  // namespace

std::optional<at::Tensor> vllm::riscv::try_qwen_top8_lossless_weights(
    const at::Tensor& x, const at::Tensor& gate_w, const at::Tensor& shared_gu_w,
    const at::Tensor& shared_down_w, const at::Tensor& shared_gate_w,
    const at::Tensor& w13, const at::Tensor& w2,
    const LosslessExpertGateUp* gate_up, const LosslessExpertDown* down,
    const LosslessBf16Gemv* shared_gate_up, const LosslessBf16Gemv* shared_down) {
  const bool packed_both = gate_up && down;
  if ((!gate_up && !down) ||
      !can_fuse_qwen_top8(x, gate_w, shared_gu_w, shared_down_w, shared_gate_w,
                         w13, w2, packed_both) ||
      w2.size(2) != 512 || (down && down->size() != 256) ||
      (gate_up && gate_up->size() != 256)) {
    return std::nullopt;
  }
  static thread_local at::Tensor out_cache;
  if (!out_cache.defined() || out_cache.scalar_type() != x.scalar_type() ||
      out_cache.sizes() != x.sizes() || out_cache.device() != x.device()) {
    out_cache = at::empty_like(x);
  }
  auto& out = out_cache;
  run_fused_qwen_top8(x, gate_w, shared_gu_w, shared_down_w, shared_gate_w,
                     w13, w2, out, down, gate_up, shared_gate_up, shared_down);
  return out;
}

std::optional<at::Tensor> vllm::riscv::try_qwen_top8_lossless_down(
    const at::Tensor& x, const at::Tensor& gate_w, const at::Tensor& shared_gu_w,
    const at::Tensor& shared_down_w, const at::Tensor& shared_gate_w,
    const at::Tensor& w13, const at::Tensor& w2, const LosslessExpertDown& down) {
  return try_qwen_top8_lossless_weights(
      x, gate_w, shared_gu_w, shared_down_w, shared_gate_w, w13, w2,
      nullptr, &down);
}

TORCH_LIBRARY_FRAGMENT(_C, qwen_rvv_ffn_ops) {
  qwen_rvv_ffn_ops.def(
      "try_qwen_shared_routed_top8_single_token(Tensor x, Tensor gate_w, "
      "Tensor shared_gu_w, Tensor shared_down_w, Tensor shared_gate_w, "
      "Tensor w13, Tensor w2) -> Tensor?");
  qwen_rvv_ffn_ops.impl("try_qwen_shared_routed_top8_single_token",
                        c10::DispatchKey::CPU,
                        &try_qwen_shared_routed_top8_single_token);
}

void qwen_shared_routed_top8_single_token(
    const at::Tensor& x, const at::Tensor& gate_w,
    const at::Tensor& shared_gu_w, const at::Tensor& shared_down_w,
    const at::Tensor& shared_gate_w, const at::Tensor& w13,
    const at::Tensor& w2, at::Tensor& out) {
  constexpr int64_t kExperts = vllm::riscv::QwenRouterGate::kExperts;
  constexpr int64_t kHidden = vllm::riscv::QwenRouterGate::kHidden;
  constexpr int64_t kTopK = QwenFfnRouting::kTopK;
  TORCH_CHECK(x.sizes() == at::IntArrayRef({1, kHidden}) &&
                  x.scalar_type() == at::kBFloat16,
              "Qwen Top-8 FFN expects BF16 [1, 2048] input");
  TORCH_CHECK(w13.dim() == 3 && w13.size(0) == kExperts &&
                  w2.dim() == 3 && w2.size(0) == kExperts,
              "Qwen Top-8 FFN expects 256 experts");
  if (can_fuse_qwen_top8(x, gate_w, shared_gu_w, shared_down_w, shared_gate_w,
                         w13, w2) && qwen_dense_bf16(out, {1, kHidden})) {
    run_fused_qwen_top8(x, gate_w, shared_gu_w, shared_down_w, shared_gate_w,
                       w13, w2, out);
    return;
  }

  static thread_local at::Tensor logits = at::empty({1, kExperts}, x.options());
  std::optional<float> precomputed_gate;
  float gate_value;
  if (vllm::riscv::try_qwen_router_and_shared_gate(
          x, gate_w, shared_gate_w, logits, gate_value)) {
    precomputed_gate = gate_value;
  } else {
    vllm::riscv::riscv_linear(x, gate_w, kExperts, std::nullopt, false, logits);
  }
  at::Tensor selected;
  at::Tensor ids;
  if (qwen_rvv_top8_enabled()) {
    static thread_local at::Tensor values = at::empty({1, kTopK}, x.options());
    static thread_local at::Tensor experts =
        at::empty({1, kTopK}, x.options().dtype(at::kInt));
    vllm::riscv::select_moe_top8_bf16(
        reinterpret_cast<const uint16_t*>(logits.const_data_ptr()),
        reinterpret_cast<uint16_t*>(values.data_ptr()),
        experts.data_ptr<int32_t>());
    selected = values;
    ids = experts;
  } else {
    auto [values, indices] = at::topk(logits, kTopK, -1, true, false);
    selected = std::move(values);
    ids = indices.to(at::kInt);
  }
  at::Tensor weights;
  if (qwen_rvv_softmax_enabled()) {
    static thread_local at::Tensor buffer =
        at::empty({1, kTopK}, x.options().dtype(at::kFloat));
    if (vllm::riscv::softmax_moe_top8_bf16(
            reinterpret_cast<const uint16_t*>(selected.const_data_ptr()),
            buffer.data_ptr<float>())) {
      weights = buffer;
    }
  }
  if (!weights.defined()) {
    // Match CPURouter's BF16 softmax before widening.
    weights = at::softmax(selected, -1).to(at::kFloat);
  }
  qwen_shared_routed_single_token_impl(x, shared_gu_w, shared_down_w,
      shared_gate_w, w13, w2, weights, ids, precomputed_gate, out);
}
#else
void qwen_ffn_single_token(const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, int64_t, bool, at::Tensor&) {
  TORCH_CHECK(false, "qwen_ffn_single_token is RISC-V RVV BF16 only");
}

void qwen_shared_routed_single_token(const at::Tensor&, const at::Tensor&,
                                     const at::Tensor&, const at::Tensor&,
                                     const at::Tensor&, const at::Tensor&,
                                     const at::Tensor&, const at::Tensor&,
                                     at::Tensor&) {
  TORCH_CHECK(false, "qwen_shared_routed_single_token is RISC-V RVV BF16 only");
}
#endif
