// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "pacc_moe.h"

#include <omp.h>

#include <atomic>
#include <array>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <tuple>

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <torch/all.h>
#include <torch/library.h>

#include "device_runtime.h"
#include "device_stats.h"
#include "local_pack/mat_mul.h"
#include "local_pack/pacc_pack.h"
#include "pacc_context.h"
#include "pacc_epilogue.h"

#if defined(__riscv_zvfbfmin)
  #include <riscv_vector.h>
  #include "cpu/riscv/moe_reduce.h"
#endif

namespace vllm_pacc {
namespace {

struct MoeLayer {
  int64_t experts = 0;
  int64_t hidden = 0;
  int64_t inter = 0;
  at::ScalarType dtype = at::kBFloat16;
  std::vector<int64_t> w13;
  std::vector<int64_t> w2;
};

std::mutex g_moe_mutex;
std::unordered_map<int64_t, MoeLayer> g_moe_layers;
int64_t g_moe_next = 1;

ggml_type ggml_type_for(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBFloat16:
      return GGML_TYPE_BF16;
    case at::kHalf:
      return GGML_TYPE_F16;
    case at::kFloat:
      return GGML_TYPE_F32;
    default:
      TORCH_CHECK(false, "Unsupported PACC MoE dtype");
  }
}

template <typename T>
void store_native(const float* src, T* dst, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    dst[i] = static_cast<T>(src[i]);
  }
}

const MoeLayer& get_moe_layer(int64_t handle) {
  std::lock_guard lock(g_moe_mutex);
  auto it = g_moe_layers.find(handle);
  TORCH_CHECK(it != g_moe_layers.end(), "Invalid PACC MoE handle");
  return it->second;
}

struct MoeTask {
  int64_t first;
  int64_t count;
  const void* w13;
  const void* w2;
};

struct MoeWorkspace {
  std::vector<int64_t> id_store;
  std::vector<int64_t> counts;
  std::vector<int64_t> offsets;
  std::vector<int64_t> pair_token;
  std::vector<int64_t> pair_slot;
  std::vector<int64_t> cursor;
  std::vector<int64_t> device_experts;
  std::vector<int64_t> local_experts;
  std::vector<int64_t> device_offsets;
  std::vector<const float*> pair_rows;
  std::vector<MoeTask> tasks;
  std::vector<const void*> input_rows;
  std::vector<const void*> activation_rows;
  std::vector<void*> up_rows;
  std::vector<void*> down_rows;
  at::Tensor down;
  at::Tensor gate_up;
  at::Tensor act;
  at::Tensor tmp;
  at::Tensor shared_down;
};

struct SharedArgs {
  const void* gu = nullptr;
  const void* down = nullptr;
  const uint16_t* gate_w = nullptr;
};

void ensure_tensor(at::Tensor& tensor, int64_t numel, at::ScalarType dtype,
                   const at::TensorOptions& options) {
  if (!tensor.defined() || tensor.scalar_type() != dtype ||
      tensor.numel() < numel) {
    tensor = at::empty({numel}, options.dtype(dtype));
  }
}

#if defined(__riscv_zvfbfmin)
inline uint16_t shared_f32_to_bf16_bits(float f) {
  uint32_t raw;
  std::memcpy(&raw, &f, sizeof(raw));
  if ((raw & 0x7fffffffu) == 0u) {
    return static_cast<uint16_t>(raw >> 16);
  }
  if ((raw & 0x7f800000u) == 0x7f800000u && (raw & 0x007fffffu)) {
    return 0x7fc0;
  }
  const uint32_t lsb = (raw >> 16) & 1u;
  return static_cast<uint16_t>((raw + 0x7fffu + lsb) >> 16);
}

inline const uint16_t* shared_bf16_sigmoid_table() {
  static const auto table = at::sigmoid(
      at::arange(65536, at::TensorOptions().device(at::kCPU).dtype(at::kInt))
          .to(at::kShort)
          .view(at::kBFloat16));
  return reinterpret_cast<const uint16_t*>(
      table.const_data_ptr<at::BFloat16>());
}

inline float shared_gate_sigmoid(const uint16_t* x_row, const uint16_t* w,
                                 int64_t hidden) {
  const auto* xb = reinterpret_cast<const __bf16*>(x_row);
  const auto* wb = reinterpret_cast<const __bf16*>(w);
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  auto acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t p = 0; p < hidden;) {
    const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(hidden - p));
    const auto wv = __riscv_vle16_v_bf16m2(wb + p, vl);
    const auto xv = __riscv_vle16_v_bf16m2(xb + p, vl);
    acc = __riscv_vfwmaccbf16_vv_f32m4_tu(acc, xv, wv, vl);
    p += static_cast<int64_t>(vl);
  }
  const auto zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  const float dot = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax));
  const uint16_t gate_bits = shared_f32_to_bf16_bits(dot);
  const uint32_t sig_bits =
      static_cast<uint32_t>(shared_bf16_sigmoid_table()[gate_bits]) << 16;
  float sig;
  std::memcpy(&sig, &sig_bits, sizeof(sig));
  return sig;
}

inline void reduce_moe_shared_cols(const float* const* rows,
                                   const float* weights, int64_t topk,
                                   int64_t col, size_t vl,
                                   const float* shared_row, float sig,
                                   uint16_t* out) {
  auto acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
  for (int64_t slot = 0; slot < topk; ++slot) {
    if (const float* src = rows[slot]) {
      acc = __riscv_vfmacc_vf_f32m8(
          acc, weights ? weights[slot] : 1.0f,
          __riscv_vle32_v_f32m8(src + col, vl), vl);
    }
  }
  const auto routed_u = __riscv_vreinterpret_v_bf16m4_u16m4(
      __riscv_vfncvtbf16_f_f_w_bf16m4(acc, vl));
  const auto shared_f = __riscv_vle32_v_f32m8(shared_row + col, vl);
  const auto shared_u = __riscv_vreinterpret_v_bf16m4_u16m4(
      __riscv_vfncvtbf16_f_f_w_bf16m4(shared_f, vl));
  const auto shared_w = __riscv_vreinterpret_v_u32m8_f32m8(
      __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(shared_u, vl), 16, vl));
  const auto gated_u = __riscv_vreinterpret_v_bf16m4_u16m4(
      __riscv_vfncvtbf16_f_f_w_bf16m4(
          __riscv_vfmul_vf_f32m8(shared_w, sig, vl), vl));
  const auto gated_w = __riscv_vreinterpret_v_u32m8_f32m8(
      __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(gated_u, vl), 16, vl));
  const auto routed_w = __riscv_vreinterpret_v_u32m8_f32m8(
      __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(routed_u, vl), 16, vl));
  const auto sum = __riscv_vfadd_vv_f32m8(routed_w, gated_w, vl);
  const auto out_u = __riscv_vreinterpret_v_bf16m4_u16m4(
      __riscv_vfncvtbf16_f_f_w_bf16m4(sum, vl));
  __riscv_vse16_v_u16m4(out + col, out_u, vl);
}

inline void reduce_moe_with_shared_bf16(const float* const* rows,
                                        const float* weights, int64_t topk,
                                        int64_t hidden,
                                        const float* shared_row, float sig,
                                        uint16_t* out) {
  const size_t vlmax = __riscv_vsetvlmax_e32m8();
  int64_t col = 0;
  for (; col + 2 * static_cast<int64_t>(vlmax) <= hidden;
       col += 2 * static_cast<int64_t>(vlmax)) {
    reduce_moe_shared_cols(rows, weights, topk, col, vlmax, shared_row, sig,
                           out);
    reduce_moe_shared_cols(rows, weights, topk, col + vlmax, vlmax,
                           shared_row, sig, out);
  }
  for (; col < hidden;) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(hidden - col));
    reduce_moe_shared_cols(rows, weights, topk, col, vl, shared_row, sig, out);
    col += static_cast<int64_t>(vl);
  }
}
#endif

inline double moe_now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline bool moe_timing_enabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("VLLM_PACC_MOE_TIMING");
    return value != nullptr && std::atoi(value) != 0;
  }();
  return enabled;
}

class GatherLane {
 public:
  GatherLane() : thread_([this] { loop(); }) {}

  ~GatherLane() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    cv_work_.notify_all();
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  void start(const uint16_t* x_ptr, const int64_t* pair_token, int64_t hidden,
             int64_t e, int64_t p0, int64_t npairs, int64_t row_start,
             uint16_t* dst, bool timing) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = Job{x_ptr, pair_token, hidden, e, p0, npairs, row_start, dst,
                 timing};
      ++generation_;
    }
    cv_work_.notify_one();
  }

  long long wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [&] { return completed_ == generation_; });
    return elapsed_ns_;
  }

 private:
  struct Job {
    const uint16_t* x_ptr = nullptr;
    const int64_t* pair_token = nullptr;
    int64_t hidden = 0;
    int64_t e = 0;
    int64_t p0 = 0;
    int64_t npairs = 0;
    int64_t row_start = 0;
    uint16_t* dst = nullptr;
    bool timing = false;
  };

  void loop() {
    std::array<const uint16_t*, 64> row_ptrs;
    size_t seen = 0;
    for (;;) {
      Job job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_work_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        job = job_;
      }
      const double t0 = job.timing ? moe_now_us() : 0.0;
      for (int64_t m0 = 0; m0 < job.npairs; m0 += 64) {
        const int64_t nrow = std::min<int64_t>(64, job.npairs - m0);
        if (job.e < 0) {
          for (int64_t r = 0; r < nrow; ++r) {
            row_ptrs[r] =
                job.x_ptr + (job.row_start + m0 + r) * job.hidden;
          }
        } else {
          for (int64_t r = 0; r < nrow; ++r) {
            const int64_t tok = job.pair_token[job.p0 + m0 + r];
            row_ptrs[r] = job.x_ptr + tok * job.hidden;
          }
        }
        pacc_gather_transpose_e16_zve32x(
            static_cast<size_t>(nrow), static_cast<size_t>(job.hidden),
            row_ptrs.data(),
            job.dst + static_cast<size_t>(m0 / 64) * job.hidden * 64, 64);
      }
      const long long ns =
          job.timing ? static_cast<long long>((moe_now_us() - t0) * 1000.0)
                     : 0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        elapsed_ns_ = ns;
        completed_ = seen;
      }
      cv_done_.notify_one();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::thread thread_;
  Job job_;
  size_t generation_ = 0;
  size_t completed_ = 0;
  long long elapsed_ns_ = 0;
  bool stop_ = false;
};

GatherLane* gather_lane(int lane) {
  static std::array<GatherLane, 4> lanes;
  return &lanes[lane];
}

bool moe_host_helper_enabled() {
  const char* value = std::getenv("VLLM_PACC_MOE_HOST_HELPER");
  return value == nullptr || std::atoi(value) != 0;
}

int64_t moe_helper_min_tokens() {
  const char* value = std::getenv("VLLM_PACC_MOE_HELPER_MIN_TOKENS");
  if (value == nullptr) return 1024;
  const int64_t parsed = std::atoll(value);
  return parsed >= 0 ? parsed : 1024;
}

}  // namespace

int64_t pack_moe_weight(const at::Tensor& w13, const at::Tensor& w2) {
  TORCH_CHECK(w13.dim() == 3 && w2.dim() == 3, "PACC MoE weights must be 3D");
  const int64_t experts = w13.size(0);
  TORCH_CHECK(w2.size(0) == experts, "PACC MoE expert count mismatch");
  TORCH_CHECK(w13.size(1) % 2 == 0, "PACC MoE w13 must pack gate/up");
  const int64_t hidden = w13.size(2);
  const int64_t inter = w13.size(1) / 2;
  TORCH_CHECK(hidden > 0 && inter > 0 && w2.size(1) == hidden &&
                  w2.size(2) == inter,
              "PACC MoE w2 shape mismatch");
  TORCH_CHECK(w13.scalar_type() == w2.scalar_type(), "PACC MoE dtype mismatch");

  MoeLayer layer;
  layer.experts = experts;
  layer.hidden = hidden;
  layer.inter = inter;
  layer.dtype = w13.scalar_type();
  layer.w13.reserve(experts);
  layer.w2.reserve(experts);

  const at::Tensor w13c = w13.contiguous();
  const at::Tensor w2c = w2.contiguous();
  auto release_all = [&layer]() {
    for (int64_t h : layer.w13) release_weight(h);
    for (int64_t h : layer.w2) release_weight(h);
    layer.w13.clear();
    layer.w2.clear();
  };
  for (int64_t e = 0; e < experts; ++e) {
    const int64_t h13 = pack_weight(w13c[e]);
    if (h13 < 0) {
      release_all();
      return -1;
    }
    layer.w13.push_back(h13);
    const int64_t h2 = pack_weight(w2c[e]);
    if (h2 < 0) {
      release_all();
      return -1;
    }
    layer.w2.push_back(h2);
  }

  std::lock_guard<std::mutex> lock(g_moe_mutex);
  const int64_t handle = g_moe_next++;
  g_moe_layers[handle] = std::move(layer);
  return handle;
}

void run_moe_impl(const at::Tensor& x, int64_t handle,
                  const at::Tensor& topk_weights, const at::Tensor& topk_ids,
                  at::Tensor& out, const SharedArgs* shared) {
  record(Stat::moe_calls);
  const bool moe_timing = moe_timing_enabled();
  const double moe_t0 = moe_timing ? moe_now_us() : 0.0;
  const MoeLayer& layer = get_moe_layer(handle);
  std::shared_lock weight_lease(context().weight_mutex);
  const at::Tensor xc = x.contiguous();
  const int64_t tokens = xc.size(0);
  const int64_t hidden = layer.hidden;
  const int64_t inter = layer.inter;
  TORCH_CHECK(xc.dim() == 2 && xc.size(1) == hidden &&
                  xc.scalar_type() == layer.dtype,
              "PACC MoE input shape or dtype mismatch");
  TORCH_CHECK(topk_ids.dim() == 2, "PACC MoE topk ids must be 2D");
  TORCH_CHECK(topk_ids.size(0) == tokens, "PACC MoE topk ids mismatch");
  const int64_t topk = topk_ids.size(1);
  TORCH_CHECK(topk_weights.numel() == tokens * topk,
              "PACC MoE topk weights mismatch");

  static thread_local MoeWorkspace* workspace = new MoeWorkspace();
  MoeWorkspace& ws = *workspace;
  const at::Tensor ids = topk_ids.contiguous();
  const at::Tensor weights = topk_weights.to(at::kFloat).contiguous();
  const int64_t* id_ptr = nullptr;
  if (ids.scalar_type() == at::kInt) {
    const int32_t* p = ids.data_ptr<int32_t>();
    ws.id_store.resize(ids.numel());
    for (int64_t i = 0; i < ids.numel(); ++i) {
      ws.id_store[i] = p[i];
    }
    id_ptr = ws.id_store.data();
  } else {
    id_ptr = ids.data_ptr<int64_t>();
  }
  const float* weight_ptr = weights.data_ptr<float>();

  std::vector<int64_t>& counts = ws.counts;
  counts.assign(layer.experts, 0);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s < topk; ++s) {
      const int64_t e = id_ptr[t * topk + s];
      if (e >= 0) {
        TORCH_CHECK(e < layer.experts, "PACC MoE expert id out of range");
        counts[e]++;
      }
    }
  }
  std::vector<int64_t>& offsets = ws.offsets;
  offsets.resize(layer.experts + 1);
  offsets[0] = 0;
  for (int64_t e = 0; e < layer.experts; ++e) {
    offsets[e + 1] = offsets[e] + counts[e];
  }
  const int64_t pairs = offsets[layer.experts];
  std::vector<int64_t>& pair_token = ws.pair_token;
  std::vector<int64_t>& pair_slot = ws.pair_slot;
  pair_token.resize(pairs);
  pair_slot.resize(pairs);
  std::vector<int64_t>& cursor = ws.cursor;
  cursor = offsets;
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s < topk; ++s) {
      const int64_t e = id_ptr[t * topk + s];
      if (e >= 0) {
        const int64_t p = cursor[e]++;
        pair_token[p] = t;
        pair_slot[p] = s;
      }
    }
  }
  if (pairs == 0) {
    out.zero_();
    return;
  }

  const at::ScalarType dtype = layer.dtype;
  const size_t itemsize = (dtype == at::kFloat) ? 4 : 2;
  const ggml_type vec_dot_type = ggml_type_for(dtype);

  ensure_tensor(ws.down, pairs * hidden, at::kFloat, xc.options());
  float* down_ptr = ws.down.data_ptr<float>();
  float* shared_down_ptr = nullptr;
  bool shared_done = false;
  if (shared != nullptr) {
    ensure_tensor(ws.shared_down, tokens * hidden, at::kFloat, xc.options());
    shared_down_ptr = ws.shared_down.data_ptr<float>();
    ensure_tensor(ws.gate_up, tokens * 2 * inter, at::kFloat, xc.options());
    ensure_tensor(ws.act, tokens * inter, dtype, xc.options());
  }

  const int64_t device_rows = []() -> int64_t {
    const char* value = std::getenv("VLLM_PACC_MOE_DEVICE_ROWS");
    if (value == nullptr) return 24;
    const int64_t parsed = std::atoll(value);
    return parsed > 0 ? parsed : 24;
  }();

  std::vector<int64_t>& device_experts = ws.device_experts;
  std::vector<int64_t>& local_experts = ws.local_experts;
  device_experts.clear();
  local_experts.clear();
  for (int64_t e = 0; e < layer.experts; ++e) {
    if (counts[e] == 0) {
      continue;
    }
    if (counts[e] >= device_rows) {
      device_experts.push_back(e);
    } else {
      local_experts.push_back(e);
    }
  }
  const auto more_rows = [&counts](int64_t a, int64_t b) {
    return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
  };
  std::sort(device_experts.begin(), device_experts.end(), more_rows);
  std::sort(local_experts.begin(), local_experts.end(), more_rows);

  auto run_local = [&](const std::vector<int64_t>& experts, int threads) {
    if (experts.empty()) return;
    int64_t rows = 0;
    for (int64_t e : experts) rows += counts[e];
    ensure_tensor(ws.gate_up, rows * 2 * inter, at::kFloat, xc.options());
    ensure_tensor(ws.act, rows * inter, dtype, xc.options());
    at::Tensor& gate_up = ws.gate_up;
    at::Tensor& act = ws.act;
    float* gate_up_ptr = gate_up.data_ptr<float>();
    const auto* input = static_cast<const char*>(xc.const_data_ptr());
    auto* act_bytes = static_cast<char*>(act.data_ptr());
    std::vector<MoeTask>& tasks = ws.tasks;
    tasks.clear();
    tasks.reserve(experts.size());
    std::vector<const void*>& input_rows = ws.input_rows;
    std::vector<const void*>& activation_rows = ws.activation_rows;
    std::vector<void*>& up_rows = ws.up_rows;
    std::vector<void*>& down_rows = ws.down_rows;
    input_rows.clear();
    activation_rows.clear();
    up_rows.clear();
    down_rows.clear();
    for (int64_t e : experts) {
      const int64_t first = offsets[e];
      tasks.push_back({static_cast<int64_t>(input_rows.size()), counts[e],
                       get_layer(layer.w13[e]).value().weight,
                       get_layer(layer.w2[e]).value().weight});
      record(Stat::moe_local_rows, counts[e]);
      for (int64_t p = first; p < offsets[e + 1]; ++p) {
        const int64_t row = input_rows.size();
        input_rows.push_back(input + pair_token[p] * hidden * itemsize);
        up_rows.push_back(gate_up_ptr + row * 2 * inter);
        activation_rows.push_back(act_bytes + row * inter * itemsize);
        down_rows.push_back(down_ptr + p * hidden);
      }
    }

    at::Tensor tmp;
    if (dtype != at::kBFloat16) {
      ensure_tensor(ws.tmp, threads * inter, at::kFloat, xc.options());
      tmp = ws.tmp;
    }
    constexpr int64_t tile = 64;
    const int64_t up_tiles = (2 * inter + tile - 1) / tile;
    const int64_t down_tiles = (hidden + tile - 1) / tile;
    const int64_t expert_count = tasks.size();
#pragma omp parallel num_threads(threads)
    {
#pragma omp for schedule(dynamic, 1)
      for (int64_t job = 0; job < expert_count * up_tiles; ++job) {
        const auto& e = tasks[job / up_tiles];
        const int64_t n0 = (job % up_tiles) * tile;
        gemm_rvv_opt_moe_pack_rows(
            2 * inter, hidden, vec_dot_type, n0, std::min(2 * inter, n0 + tile),
            0, e.count, input_rows.data() + e.first, up_rows.data() + e.first,
            e.w13);
      }

      auto* act_tmp = tmp.defined()
                          ? tmp.data_ptr<float>() + omp_get_thread_num() * inter
                          : nullptr;
#pragma omp for
      for (int64_t row = 0; row < rows; ++row) {
        const float* gu = gate_up_ptr + row * 2 * inter;
        char* dst = act_bytes + row * inter * itemsize;
        if (dtype == at::kBFloat16) {
          swiglu_bf16(inter, gu, gu + inter, reinterpret_cast<uint16_t*>(dst));
          continue;
        }
        swiglu_f32(inter, gu, gu + inter, act_tmp);
        if (dtype == at::kHalf) {
          epilogue_f16(act_tmp, nullptr, reinterpret_cast<uint16_t*>(dst), 1,
                       static_cast<int>(inter));
        } else {
          std::copy_n(act_tmp, inter, reinterpret_cast<float*>(dst));
        }
      }

#pragma omp for schedule(dynamic, 1)
      for (int64_t job = 0; job < expert_count * down_tiles; ++job) {
        const auto& e = tasks[job / down_tiles];
        const int64_t n0 = (job % down_tiles) * tile;
        gemm_rvv_opt_moe_pack_rows(
            hidden, inter, vec_dot_type, n0, std::min(hidden, n0 + tile), 0,
            e.count, activation_rows.data() + e.first,
            down_rows.data() + e.first, e.w2);
      }
    }
  };

  auto run_shared = [&](int threads) {
    if (shared == nullptr || shared_done) return;
    shared_done = true;
    const auto* x_ptr = reinterpret_cast<const uint16_t*>(xc.const_data_ptr());
    float* gu_ptr = ws.gate_up.data_ptr<float>();
    auto* act_ptr = reinterpret_cast<uint16_t*>(ws.act.data_ptr());
    constexpr int64_t tile = 64;
    const int64_t up_tiles = (2 * inter + tile - 1) / tile;
    const int64_t down_tiles = (hidden + tile - 1) / tile;
#pragma omp parallel num_threads(threads)
    {
#pragma omp for schedule(dynamic, 1)
      for (int64_t job = 0; job < up_tiles; ++job) {
        const int64_t n0 = job * tile;
        const int64_t n1 = std::min(2 * inter, n0 + tile);
        gemm_rvv_opt_pack_dispatch(
            static_cast<size_t>(2 * inter), static_cast<size_t>(hidden),
            GGML_TYPE_BF16, n0, n1, 0, tokens, x_ptr,
            static_cast<size_t>(hidden), shared->gu, gu_ptr,
            static_cast<size_t>(2 * inter));
      }
#pragma omp for
      for (int64_t row = 0; row < tokens; ++row) {
        const float* gu = gu_ptr + row * 2 * inter;
        swiglu_bf16(inter, gu, gu + inter, act_ptr + row * inter);
      }
#pragma omp for schedule(dynamic, 1)
      for (int64_t job = 0; job < down_tiles; ++job) {
        const int64_t n0 = job * tile;
        const int64_t n1 = std::min(hidden, n0 + tile);
        gemm_rvv_opt_pack_dispatch(
            static_cast<size_t>(hidden), static_cast<size_t>(inter),
            GGML_TYPE_BF16, n0, n1, 0, tokens, act_ptr,
            static_cast<size_t>(inter), shared->down, shared_down_ptr,
            static_cast<size_t>(hidden));
      }
    }
  };

  auto* runtime = dtype == at::kBFloat16 && !device_experts.empty() &&
                          (2 * inter) % 64 == 0 && hidden % 64 == 0 &&
                          inter % 64 == 0
                      ? device_runtime()
                      : nullptr;
  bool completed = false;
  bool local_done = false;
  std::unique_lock<std::mutex> call_lock;
  float* device_down = nullptr;
  bool shared_device = false;
  int64_t shared_offset = 0;
  int64_t shared_tasks = 0;
  const int64_t shared_block = 128;
  const char* skip_flag = std::getenv("VLLM_PACC_MOE_SKIP_HOST");
  const int skip_host = skip_flag ? std::atoi(skip_flag) : 0;
  const bool use_host_helper = moe_host_helper_enabled() && skip_host == 0 &&
                               tokens >= moe_helper_min_tokens();
  std::vector<int64_t>& device_offsets = ws.device_offsets;
  const int cpu_threads = std::max(1, omp_get_max_threads());
  std::atomic<long long> worker_wait_ns{0};
  std::atomic<long long> worker_host_ns{0};
  double phase_prep_us = moe_timing ? moe_now_us() - moe_t0 : 0.0;
  double phase_run_us = 0.0;
  double phase_local_us = 0.0;
  if (runtime) {
    Context& ctx = context();
    call_lock = std::unique_lock(runtime->call_mutex);
    const int workers = std::min<int>(ctx.fd_count, device_experts.size());
    const int64_t max_k = std::max(hidden, inter);
    const int64_t max_n = std::max(2 * inter, hidden);
    int64_t max_rows = 0;
    for (int64_t e : device_experts) {
      max_rows = std::max(max_rows, counts[e]);
    }
    if (shared != nullptr) {
      max_rows = std::max(max_rows, std::min<int64_t>(tokens, 128));
    }

    const int64_t padded_rows = (max_rows + 63) / 64 * 64;
    // The SDK computes BO sizes with int arithmetic.
    if (max_n <= INT_MAX / max_k / itemsize &&
        padded_rows <= INT_MAX / max_k / itemsize &&
        max_rows <= INT_MAX / max_n / sizeof(float)) {
      const size_t a_slot_bytes =
          static_cast<size_t>(padded_rows) * hidden * itemsize;
      const size_t a2_slot_bytes =
          static_cast<size_t>(padded_rows) * inter * itemsize;
      const size_t c_slot_bytes =
          static_cast<size_t>(max_rows) * max_n * sizeof(float);
      const size_t a_reserve_bytes =
          2 * a_slot_bytes + 2 * a2_slot_bytes;
      const size_t c_reserve_bytes = 2 * c_slot_bytes;
      std::array<DeviceRuntime::Scratch, 4> scratch{};
      bool reserved = true;
      for (int lane = 0; lane < workers; ++lane) {
        scratch[lane] =
            runtime->reserve_moe(lane, a_reserve_bytes, c_reserve_bytes);
        if (!scratch[lane].c) {
          reserved = false;
          break;
        }
      }
      if (reserved && skip_host) {
        for (int lane = 0; lane < workers; ++lane) {
          if (scratch[lane].a) std::memset(scratch[lane].a, 0, a_reserve_bytes);
          if (scratch[lane].c) std::memset(scratch[lane].c, 0, c_reserve_bytes);
        }
      }
      if (reserved) {
        int64_t device_output_rows = 0;
        const char* direct = std::getenv("VLLM_PACC_MOE_DIRECT_W2");
        if (direct && *direct == '1') {
          device_offsets.assign(layer.experts, -1);
          for (int64_t e : device_experts) {
            device_offsets[e] = device_output_rows;
            device_output_rows += counts[e];
          }
          if (shared != nullptr) {
            shared_device = true;
            shared_tasks = (tokens + shared_block - 1) / shared_block;
            shared_offset = device_output_rows;
            device_output_rows += tokens;
          }
          device_down = runtime->reserve_moe_output(
              static_cast<size_t>(device_output_rows) * hidden * sizeof(float));
          if (!device_down) {
            shared_device = false;
            shared_tasks = 0;
            shared_offset = 0;
          }
        }
        std::atomic<int64_t> next{0};
        auto run_device_worker = [&](int w) {
          if (w >= workers) return true;
          const auto& s = scratch[w];
          const int fd = ctx.fds[w];
          std::array<const uint16_t*, 64> row_ptrs;
          // The device worker reuses this tile across experts and layers.
          thread_local std::vector<uint16_t> activation_tile;
          const size_t tile_elements = row_ptrs.size() * inter;
          if (activation_tile.size() < tile_elements) {
            activation_tile.resize(tile_elements);
          }
          const uint16_t* x_ptr =
              reinterpret_cast<const uint16_t*>(xc.data_ptr());

          if (!device_down) {
            // Non-direct output path keeps the original synchronous loop.
            while (!ctx.quarantined.load(std::memory_order_relaxed)) {
              const int64_t ei = next.fetch_add(1, std::memory_order_relaxed);
              if (ei >= static_cast<int64_t>(device_experts.size())) {
                break;
              }
              const int64_t e = device_experts[ei];
              const int64_t p0 = offsets[e];
              const int64_t p1 = offsets[e + 1];
              const int64_t npairs = p1 - p0;
              if (npairs == 0) {
                continue;
              }
              for (int64_t m0 = 0; m0 < npairs; m0 += 64) {
                const int64_t nrow = std::min<int64_t>(64, npairs - m0);
                for (int64_t r = 0; r < nrow; ++r) {
                  const int64_t t = pair_token[p0 + m0 + r];
                  row_ptrs[r] = x_ptr + t * hidden;
                }
                pacc_gather_transpose_e16_zve32x(
                    static_cast<size_t>(nrow), static_cast<size_t>(hidden),
                    row_ptrs.data(),
                    reinterpret_cast<uint16_t*>(s.a) +
                        static_cast<size_t>(m0 / 64) * hidden * 64,
                    64);
              }
              auto w13_opt = get_layer(layer.w13[e]);
              auto w2_opt = get_layer(layer.w2[e]);
              if (!w13_opt.has_value() || !w2_opt.has_value()) return false;
              pacc_error_t err = pacc_mul_mat_bf16(
                  static_cast<int>(npairs), static_cast<int>(2 * inter),
                  static_cast<int>(hidden),
                  reinterpret_cast<const uint16_t*>(s.a),
                  static_cast<int>(npairs),
                  reinterpret_cast<const uint16_t*>(w13_opt->weight),
                  static_cast<int>(2 * inter), reinterpret_cast<float*>(s.c),
                  static_cast<int>(hidden), fd, nullptr, nullptr, nullptr, 0,
                  ctx.msg_ptrs[w], ctx.msg_ptrs[w] ? &ctx.msg_bos[w] : nullptr);
              if (err != paccSuccess) return false;
              record(Stat::moe_w13_completed);
              for (int64_t m0 = 0; m0 < npairs; m0 += 64) {
                const int64_t nrow = std::min<int64_t>(64, npairs - m0);
                for (int64_t r = 0; r < nrow; ++r) {
                  const float* gu = reinterpret_cast<float*>(s.c) +
                                    (m0 + r) * 2 * inter;
                  swiglu_bf16(inter, gu, gu + inter,
                              activation_tile.data() + r * inter);
                }
                pacc_transpose_e16_zve32x(
                    static_cast<size_t>(nrow), static_cast<size_t>(inter),
                    activation_tile.data(), static_cast<size_t>(inter),
                    reinterpret_cast<uint16_t*>(s.a) +
                        static_cast<size_t>(m0 / 64) * inter * 64,
                    64);
              }
              err = pacc_mul_mat_bf16(
                  static_cast<int>(npairs), static_cast<int>(hidden),
                  static_cast<int>(inter),
                  reinterpret_cast<const uint16_t*>(s.a),
                  static_cast<int>(npairs),
                  reinterpret_cast<const uint16_t*>(w2_opt->weight),
                  static_cast<int>(hidden), reinterpret_cast<float*>(s.c),
                  static_cast<int>(inter), fd, nullptr, nullptr, nullptr, 0,
                  ctx.msg_ptrs[w], ctx.msg_ptrs[w] ? &ctx.msg_bos[w] : nullptr);
              if (err != paccSuccess) return false;
              record(Stat::moe_w2_completed);
              record(Stat::moe_device_rows, npairs);
              std::memcpy(down_ptr + p0 * hidden, s.c,
                          static_cast<size_t>(npairs) * hidden *
                              sizeof(float));
            }
            return true;
          }

          char* const a_base = static_cast<char*>(s.a);
          float* const c_base = static_cast<float*>(s.c);
          const int64_t c_slot_floats =
              static_cast<int64_t>(c_slot_bytes / sizeof(float));
          auto a13_ptr = [&](int slot) {
            return reinterpret_cast<uint16_t*>(a_base +
                                               slot * a_slot_bytes);
          };
          auto a2_ptr = [&](int slot) {
            return reinterpret_cast<uint16_t*>(
                a_base + 2 * a_slot_bytes + slot * a2_slot_bytes);
          };
          auto c13_ptr = [&](int slot) {
            return c_base + slot * c_slot_floats;
          };

          alignas(64) pacc_msg_t msg13[2]{};
          alignas(64) pacc_msg_t msg2[2]{};
          unsigned long h13[2] = {0, 0};
          unsigned long h2[2] = {0, 0};

          struct TaskInfo {
            bool valid = false;
            int64_t e = 0;
            int64_t p0 = 0;
            int64_t npairs = 0;
            const void* w13 = nullptr;
            const void* w2 = nullptr;
            float* out = nullptr;
            int64_t row_start = 0;
          };
          bool task_error = false;
          const int64_t routed_tasks =
              static_cast<int64_t>(device_experts.size());
          const int64_t total_tasks =
              routed_tasks + (shared_device ? shared_tasks : 0);
          auto fetch_task = [&]() -> TaskInfo {
            while (!ctx.quarantined.load(std::memory_order_relaxed)) {
              const int64_t idx = next.fetch_add(1, std::memory_order_relaxed);
              if (idx >= total_tasks) {
                return {};
              }
              if (idx >= routed_tasks) {
                const int64_t si = idx - routed_tasks;
                const int64_t row0 = si * shared_block;
                if (row0 >= tokens) continue;
                const int64_t npairs =
                    std::min<int64_t>(shared_block, tokens - row0);
                return {true, -1, 0, npairs, shared->gu, shared->down,
                        device_down + (shared_offset + row0) * hidden, row0};
              }
              const int64_t e = device_experts[idx];
              const int64_t p0 = offsets[e];
              const int64_t npairs = offsets[e + 1] - p0;
              if (npairs <= 0) continue;
              auto w13_opt = get_layer(layer.w13[e]);
              auto w2_opt = get_layer(layer.w2[e]);
              if (!w13_opt.has_value() || !w2_opt.has_value()) {
                task_error = true;
                return {};
              }
              return {true, e, p0, npairs, w13_opt->weight, w2_opt->weight,
                      device_down + device_offsets[e] * hidden, 0};
            }
            return {};
          };
          auto gather_task = [&](const TaskInfo& t, uint16_t* dst) {
            if (skip_host & 1) return;
            const double h0 = moe_timing ? moe_now_us() : 0.0;
            for (int64_t m0 = 0; m0 < t.npairs; m0 += 64) {
              const int64_t nrow = std::min<int64_t>(64, t.npairs - m0);
              if (t.e < 0) {
                for (int64_t r = 0; r < nrow; ++r) {
                  row_ptrs[r] = x_ptr + (t.row_start + m0 + r) * hidden;
                }
              } else {
                for (int64_t r = 0; r < nrow; ++r) {
                  const int64_t tok = pair_token[t.p0 + m0 + r];
                  row_ptrs[r] = x_ptr + tok * hidden;
                }
              }
              pacc_gather_transpose_e16_zve32x(
                  static_cast<size_t>(nrow), static_cast<size_t>(hidden),
                  row_ptrs.data(),
                  dst + static_cast<size_t>(m0 / 64) * hidden * 64, 64);
            }
            if (moe_timing)
              worker_host_ns.fetch_add(
                  static_cast<long long>((moe_now_us() - h0) * 1000.0),
                  std::memory_order_relaxed);
          };
          auto run_swiglu = [&](const TaskInfo& t, const float* src,
                                uint16_t* dst) {
            if (skip_host & 2) return;
            const double h0 = moe_timing ? moe_now_us() : 0.0;
            for (int64_t m0 = 0; m0 < t.npairs; m0 += 64) {
              const int64_t nrow = std::min<int64_t>(64, t.npairs - m0);
              for (int64_t r = 0; r < nrow; ++r) {
                const float* gu = src + (m0 + r) * 2 * inter;
                swiglu_bf16(inter, gu, gu + inter,
                            activation_tile.data() + r * inter);
              }
              pacc_transpose_e16_zve32x(
                  static_cast<size_t>(nrow), static_cast<size_t>(inter),
                  activation_tile.data(), static_cast<size_t>(inter),
                  dst + static_cast<size_t>(m0 / 64) * inter * 64, 64);
            }
            if (moe_timing)
              worker_host_ns.fetch_add(
                  static_cast<long long>((moe_now_us() - h0) * 1000.0),
                  std::memory_order_relaxed);
          };
          auto launch_w13 = [&](const TaskInfo& t, int slot,
                                unsigned long* handle) {
            pacc_error_t err = pacc_mul_mat_bf16_async(
                static_cast<int>(t.npairs), static_cast<int>(2 * inter),
                static_cast<int>(hidden), a13_ptr(slot),
                static_cast<int>(t.npairs),
                reinterpret_cast<const uint16_t*>(t.w13),
                static_cast<int>(2 * inter), c13_ptr(slot),
                static_cast<int>(hidden), fd, &msg13[slot], handle);
            if (err == paccSuccess) record(Stat::moe_w13_completed);
            return err == paccSuccess;
          };
          auto launch_w2 = [&](const TaskInfo& t, int slot,
                               unsigned long* handle) {
            pacc_error_t err = pacc_mul_mat_bf16_async(
                static_cast<int>(t.npairs), static_cast<int>(hidden),
                static_cast<int>(inter), a2_ptr(slot),
                static_cast<int>(t.npairs),
                reinterpret_cast<const uint16_t*>(t.w2),
                static_cast<int>(hidden), t.out,
                static_cast<int>(inter), fd, &msg2[slot], handle);
            if (err == paccSuccess) {
              record(Stat::moe_w2_completed);
              record(Stat::moe_device_rows, t.npairs);
            }
            return err == paccSuccess;
          };
          auto wait_handle = [&](unsigned long handle) {
            const double w0 = moe_timing ? moe_now_us() : 0.0;
            const bool ok = pacc_wait_async(fd, handle) == paccSuccess;
            if (moe_timing)
              worker_wait_ns.fetch_add(
                  static_cast<long long>((moe_now_us() - w0) * 1000.0),
                  std::memory_order_relaxed);
            return ok;
          };

          GatherLane* const helper =
              use_host_helper ? gather_lane(w) : nullptr;
          bool gather_pending = false;
          auto start_gather = [&](const TaskInfo& t, uint16_t* dst) {
            if (!helper) {
              gather_task(t, dst);
              return;
            }
            helper->start(x_ptr, pair_token.data(), hidden, t.e, t.p0,
                          t.npairs, t.row_start, dst, moe_timing);
            gather_pending = true;
          };
          auto finish_gather = [&]() {
            if (!gather_pending) return;
            const long long ns = helper->wait();
            gather_pending = false;
            if (moe_timing) {
              worker_host_ns.fetch_add(ns, std::memory_order_relaxed);
            }
          };

          TaskInfo cur = fetch_task();
          if (!cur.valid) return !task_error;
          int cur_slot = 0;
          gather_task(cur, a13_ptr(cur_slot));
          if (!launch_w13(cur, cur_slot, &h13[cur_slot])) return false;
          TaskInfo nxt = fetch_task();
          bool has_next = nxt.valid;
          if (has_next) start_gather(nxt, a13_ptr(cur_slot ^ 1));
          if (!wait_handle(h13[cur_slot])) {
            finish_gather();
            return false;
          }

          while (true) {
            const int next_slot = cur_slot ^ 1;
            if (has_next) {
              finish_gather();
              if (!launch_w13(nxt, next_slot, &h13[next_slot])) {
                return false;
              }
            }
            TaskInfo third = fetch_task();
            const bool has_third = third.valid;
            if (has_third) start_gather(third, a13_ptr(cur_slot));
            run_swiglu(cur, c13_ptr(cur_slot), a2_ptr(cur_slot));
            if (!launch_w2(cur, cur_slot, &h2[cur_slot])) {
              finish_gather();
              return false;
            }

            if (has_next) {
              if (!wait_handle(h13[next_slot])) {
                finish_gather();
                return false;
              }
            }
            if (!has_next) {
              if (!wait_handle(h2[cur_slot])) {
                finish_gather();
                return false;
              }
              break;
            }
            cur = nxt;
            cur_slot = next_slot;
            nxt = third;
            has_next = has_third;
          }
          finish_gather();
          return !task_error;
        };
        static const bool overlap = [] {
          const char* value = std::getenv("VLLM_PACC_MOE_OVERLAP");
          return value && *value == '1';
        }();
        DeviceRuntime::HostWork host_work;
        const bool have_local = !local_experts.empty();
        const bool host_shared = shared != nullptr && !shared_device;
        if (overlap && (have_local || host_shared)) {
          host_work = [&] {
            const int helper_threads =
                (use_host_helper && workers > 0) ? 4 : 0;
            const int host_threads =
                std::max(1, cpu_threads - workers - helper_threads);
            if (have_local) run_local(local_experts, host_threads);
            if (host_shared) run_shared(host_threads);
            local_done = true;
          };
        }
        const double r0 = moe_timing ? moe_now_us() : 0.0;
        completed = runtime->run(run_device_worker, host_work);
        if (moe_timing) phase_run_us = moe_now_us() - r0;
        if (!completed) {
          device_down = nullptr;
          shared_device = false;
          for (int64_t e : device_experts) {
            record(Stat::moe_recomputed_rows, counts[e]);
          }
        } else if (device_down) {
          if (shared_device) {
            shared_down_ptr = device_down + shared_offset * hidden;
            shared_done = true;
          }
          record(Stat::moe_direct_rows, device_output_rows);
        }
      }
    }
  }
  // Direct output stays leased until the reduction consumes it.
  if (!device_down && call_lock.owns_lock()) call_lock.unlock();

  const double l0 = moe_timing ? moe_now_us() : 0.0;
  // Recompute every device expert if any shard failed. CPU experts already
  // finished during overlap use disjoint output rows and can be kept.
  if (!completed && !local_done) {
    local_experts.insert(local_experts.end(), device_experts.begin(),
                         device_experts.end());
  } else if (!completed) {
    run_local(device_experts, cpu_threads);
  }
  if (!local_done) run_local(local_experts, cpu_threads);
  if (!shared_done) run_shared(cpu_threads);
  if (moe_timing) phase_local_us = moe_now_us() - l0;

  const double red0 = moe_timing ? moe_now_us() : 0.0;
  std::vector<const float*>& pair_rows = ws.pair_rows;
  pair_rows.assign(tokens * topk, nullptr);
  for (int64_t e = 0; e < layer.experts; ++e) {
    const int64_t first = offsets[e];
    const float* rows = device_down && device_offsets[e] >= 0
                            ? device_down + device_offsets[e] * hidden
                            : down_ptr + first * hidden;
    for (int64_t p = first; p < offsets[e + 1]; ++p) {
      pair_rows[pair_token[p] * topk + pair_slot[p]] =
          rows + (p - first) * hidden;
    }
  }

  at::Tensor outc = out.contiguous();
  TORCH_CHECK(outc.scalar_type() == dtype, "PACC MoE output dtype mismatch");
  auto* out_ptr = static_cast<char*>(outc.mutable_data_ptr());
  const int reduce_threads = std::min<int64_t>(tokens, cpu_threads);
#if defined(__riscv_zvfbfmin)
  if (dtype == at::kBFloat16) {
    const auto* x_rows =
        reinterpret_cast<const uint16_t*>(xc.const_data_ptr());
#pragma omp parallel for num_threads(reduce_threads)
    for (int64_t t = 0; t < tokens; ++t) {
      auto* out_row = reinterpret_cast<uint16_t*>(out_ptr) + t * hidden;
      if (shared != nullptr) {
        const float sig =
            shared_gate_sigmoid(x_rows + t * hidden, shared->gate_w, hidden);
        reduce_moe_with_shared_bf16(
            pair_rows.data() + t * topk, weight_ptr + t * topk, topk, hidden,
            shared_down_ptr + t * hidden, sig, out_row);
      } else {
        vllm::riscv::reduce_moe_bf16(
            pair_rows.data() + t * topk, weight_ptr + t * topk, topk, hidden,
            out_row);
      }
    }
  } else
#endif
  {
    at::Tensor acc = at::empty({reduce_threads, hidden},
                               xc.options().dtype(at::kFloat));
    float* acc_ptr = acc.data_ptr<float>();
#pragma omp parallel num_threads(reduce_threads)
    {
      float* dst = acc_ptr + omp_get_thread_num() * hidden;
#pragma omp for
      for (int64_t t = 0; t < tokens; ++t) {
        std::fill_n(dst, hidden, 0.0f);
        for (int64_t s = 0; s < topk; ++s) {
          const float* src = pair_rows[t * topk + s];
          if (!src) {
            continue;
          }
          const float scale = weight_ptr[t * topk + s];
          for (int64_t j = 0; j < hidden; ++j) {
            dst[j] += scale * src[j];
          }
        }

        char* out_row = out_ptr + t * hidden * itemsize;
        if (dtype == at::kBFloat16) {
          epilogue_bf16(dst, nullptr, reinterpret_cast<uint16_t*>(out_row), 1,
                        hidden);
        } else if (dtype == at::kHalf) {
          epilogue_f16(dst, nullptr, reinterpret_cast<uint16_t*>(out_row), 1,
                       hidden);
        } else {
          epilogue_f32(dst, nullptr, reinterpret_cast<float*>(out_row), 1,
                       hidden);
        }
      }
    }
  }
  if (call_lock.owns_lock()) call_lock.unlock();
  if (outc.data_ptr() != out.data_ptr()) {
    out.copy_(outc);
  }
  if (moe_timing) {
    const double total_us = moe_now_us() - moe_t0;
    const double reduce_us = total_us - phase_prep_us - phase_run_us -
                             phase_local_us;
    fprintf(stderr,
            "[MOE-T] total=%.2f prep=%.2f run=%.2f local=%.2f reduce=%.2f "
            "wait=%.2f host=%.2f ms\n",
            total_us / 1e3, phase_prep_us / 1e3, phase_run_us / 1e3,
            phase_local_us / 1e3, reduce_us / 1e3,
            worker_wait_ns.load(std::memory_order_relaxed) / 1e6,
            worker_host_ns.load(std::memory_order_relaxed) / 1e6);
  }
}

void run_moe(const at::Tensor& x, int64_t handle,
             const at::Tensor& topk_weights, const at::Tensor& topk_ids,
             at::Tensor& out) {
  run_moe_impl(x, handle, topk_weights, topk_ids, out, nullptr);
}

void run_moe_shared(const at::Tensor& x, int64_t handle,
                    const at::Tensor& topk_weights, const at::Tensor& topk_ids,
                    const at::Tensor& shared_gu, const at::Tensor& shared_down,
                    const at::Tensor& gate_weight, at::Tensor& out) {
  const MoeLayer& layer = get_moe_layer(handle);
  TORCH_CHECK(layer.dtype == at::kBFloat16,
              "PACC shared MoE requires BF16 weights");
  TORCH_CHECK(layer.inter % 64 == 0 && layer.hidden % 64 == 0,
              "PACC shared MoE requires tile-aligned dimensions");
  TORCH_CHECK(shared_gu.is_cpu() && shared_down.is_cpu() &&
                  gate_weight.is_cpu(),
              "PACC shared MoE weights must be on CPU");
  TORCH_CHECK(shared_gu.scalar_type() == at::kBFloat16 &&
                  shared_down.scalar_type() == at::kBFloat16 &&
                  gate_weight.scalar_type() == at::kBFloat16 &&
                  shared_gu.is_contiguous() && shared_down.is_contiguous() &&
                  gate_weight.is_contiguous(),
              "PACC shared MoE weights must be contiguous BF16");
  TORCH_CHECK(shared_gu.numel() == 2 * layer.inter * layer.hidden &&
                  shared_down.numel() == layer.hidden * layer.inter &&
                  gate_weight.numel() == layer.hidden,
              "PACC shared MoE weight shape mismatch");
  SharedArgs args{
      shared_gu.const_data_ptr(), shared_down.const_data_ptr(),
      reinterpret_cast<const uint16_t*>(gate_weight.const_data_ptr())};
  run_moe_impl(x, handle, topk_weights, topk_ids, out, &args);
}

}  // namespace vllm_pacc

#if defined(__riscv_v)
#include <riscv_vector.h>

namespace {

inline void select_top8_bf16(const uint16_t* logits, uint16_t* selected,
                             int32_t* experts) {
  constexpr size_t kExperts = 256;
  constexpr int kTopK = 8;
  std::array<uint32_t, kExperts> queue;
  for (size_t col = 0; col < kExperts;) {
    const size_t vl = __riscv_vsetvl_e16m2(kExperts - col);
    const auto bits = __riscv_vle16_v_u16m2(logits + col, vl);
    const auto magnitude = __riscv_vand_vx_u16m2(bits, 0x7fff, vl);
    const auto negative = __riscv_vmsgtu_vx_u16m2_b8(bits, 0x7fff, vl);
    auto rank = __riscv_vxor_vx_u16m2(bits, 0x8000, vl);
    rank = __riscv_vxor_vx_u16m2_mu(negative, rank, bits, 0xffff, vl);
    const auto zero = __riscv_vmseq_vx_u16m2_b8(magnitude, 0, vl);
    const auto nan = __riscv_vmsgtu_vx_u16m2_b8(magnitude, 0x7f80, vl);
    rank = __riscv_vmerge_vxm_u16m2(rank, 0x8000, zero, vl);
    rank = __riscv_vmerge_vxm_u16m2(rank, 0xffff, nan, vl);
    const auto wide_rank = __riscv_vzext_vf2_u32m4(rank, vl);
    const auto ids = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), col, vl);
    const auto entries = __riscv_vor_vv_u32m4(
        __riscv_vsll_vx_u32m4(wide_rank, 16, vl), ids, vl);
    __riscv_vse32_v_u32m4(queue.data() + col, entries, vl);
    col += vl;
  }
  std::nth_element(queue.begin(), queue.begin() + kTopK - 1, queue.end(),
                   [](uint32_t a, uint32_t b) {
                     return (a >> 16) > (b >> 16);
                   });
  for (int i = 0; i < kTopK; ++i) {
    const int32_t expert = static_cast<int32_t>(queue[i] & 0xffff);
    experts[i] = expert;
    selected[i] = logits[expert];
  }
}

inline float bf16_bits_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) == 0u) {
    return static_cast<uint16_t>(u >> 16);
  }
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) {
    return 0x7fc0;
  }
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

std::tuple<at::Tensor, at::Tensor> riscv_softmax_top8(
    const at::Tensor& logits) {
  TORCH_CHECK(logits.is_cpu() && logits.scalar_type() == at::kBFloat16 &&
                  logits.dim() == 2 && logits.size(1) == 256 &&
                  logits.is_contiguous(),
              "riscv_softmax_top8 expects contiguous CPU BF16 [N, 256]");
  const int64_t tokens = logits.size(0);
  auto weights = at::empty({tokens, 8}, logits.options().dtype(at::kFloat));
  auto ids = at::empty({tokens, 8}, logits.options().dtype(at::kInt));
  const auto* in = reinterpret_cast<const uint16_t*>(logits.const_data_ptr());
  auto* out_w = weights.data_ptr<float>();
  auto* out_i = ids.data_ptr<int32_t>();

#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < tokens; ++r) {
    const uint16_t* row = in + r * 256;
    alignas(16) uint16_t sel[8];
    int32_t* id = out_i + r * 8;
    select_top8_bf16(row, sel, id);
    float x[8];
    for (int i = 0; i < 8; ++i) {
      x[i] = bf16_bits_to_f32(sel[i]);
    }
    float mx = x[0];
    for (int i = 1; i < 8; ++i) mx = std::max(mx, x[i]);
    float e[8];
    for (int i = 0; i < 8; ++i) e[i] = std::exp(x[i] - mx);
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) sum += e[i];
    float* w = out_w + r * 8;
    for (int i = 0; i < 8; ++i) {
      const float p = e[i] / sum;
      const uint16_t b = f32_to_bf16_bits(p);
      uint32_t wb = static_cast<uint32_t>(b) << 16;
      std::memcpy(w + i, &wb, sizeof(wb));
    }
  }
  return {weights, ids};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, pacc_router_ops) {
  pacc_router_ops.def("riscv_softmax_top8(Tensor logits) -> (Tensor, Tensor)");
  pacc_router_ops.impl("riscv_softmax_top8", c10::DispatchKey::CPU,
                       &riscv_softmax_top8);
  pacc_router_ops.def(
      "pacc_moe_shared(Tensor x, int handle, Tensor topk_weights, "
      "Tensor topk_ids, Tensor shared_gu, Tensor shared_down, "
      "Tensor gate_weight, Tensor(a!) out) -> ()");
  pacc_router_ops.impl("pacc_moe_shared", c10::DispatchKey::CPU,
                       &vllm_pacc::run_moe_shared);
}
#endif
