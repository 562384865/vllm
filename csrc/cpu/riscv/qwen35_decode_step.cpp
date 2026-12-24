// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/irange.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__riscv_zvfbfwma)
#include <ATen/Parallel.h>
#include "cpu/riscv/attention_lossless.h"
#include "cpu/riscv/gdn_lossless.h"
#include "cpu/riscv/moe_lossless_primary.h"
#include "cpu/riscv/qwen_lossless_ffn.h"
#include "cpu/riscv/residual_rms_norm.h"
#include "decode_subprofile.h"
#endif

#if defined(__riscv_zvfbfwma)
namespace vllm::riscv::subprof {
double g_ns[24] = {};
long long g_steps = 0;
at::Tensor values() {
  std::vector<double> out(24);
  const double n = std::max<long long>(1, g_steps);
  for (int i = 0; i < 24; ++i) out[i] = g_ns[i] / n / 1e6;
  return at::tensor(out, at::TensorOptions().dtype(at::kDouble));
}
}  // namespace vllm::riscv::subprof
#endif

namespace {

using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;
using TensorPair = std::tuple<OptionalTensor, OptionalTensor>;
using TensorRows = c10::List<c10::List<Tensor>>;
using Options = c10::List<c10::List<int64_t>>;
using Scalars = c10::List<c10::List<double>>;

using Norm = TensorPair(const Tensor&, const Tensor&, const Tensor&, double);
using Experts = OptionalTensor(const Tensor&, const Tensor&, const Tensor&,
                               const Tensor&, const Tensor&, const Tensor&, const Tensor&);
using Gdn = OptionalTensor(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                           const Tensor&, Tensor&, const Tensor&, const Tensor&,
                           const Tensor&, const Tensor&, const Tensor&, double, int64_t,
                           const Tensor&, bool);
using Attention = TensorPair(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                             const Tensor&, const Tensor&, double, at::IntArrayRef, bool,
                             Tensor&, const Tensor&, const Tensor&, const Tensor&,
                             const Tensor&, const Tensor&, double, int64_t);
using AttentionOutput = OptionalTensor(const Tensor&, const Tensor&, const Tensor&);

#if defined(__riscv_zvfbfwma)
void pack_lossless(vllm::riscv::LosslessBf16Gemv& packed, const Tensor& weight,
                   int64_t k, int64_t n) {
  using vllm::riscv::kPackTile;
  TORCH_CHECK(weight.is_cpu() && weight.scalar_type() == at::kBFloat16 &&
              weight.is_contiguous() &&
              weight.sizes() == at::IntArrayRef({n / kPackTile, k, kPackTile}));
  const auto* source = reinterpret_cast<const uint16_t*>(
      weight.const_data_ptr<at::BFloat16>());
  at::parallel_for(0, n / kPackTile, 1, [&](int64_t begin, int64_t end) {
    for (int64_t tile = begin; tile < end; ++tile) packed.pack_tile(source, tile * kPackTile);
  });
  packed.finish_pack();
}

void pack_lossless_down(vllm::riscv::LosslessExpertDown& packed, const Tensor& weight) {
  constexpr int64_t experts = 256;
  constexpr int64_t n = 2048;
  constexpr int64_t k = 512;
  constexpr int64_t tile = vllm::riscv::kPackTile;
  constexpr int64_t tiles = n / tile;
  TORCH_CHECK(weight.is_cpu() && weight.scalar_type() == at::kBFloat16 &&
              weight.is_contiguous() && weight.sizes() == at::IntArrayRef({experts, n, k}));
  const auto* source = reinterpret_cast<const uint16_t*>(
      weight.const_data_ptr<at::BFloat16>());
  packed.reserve(experts);
  for (int64_t expert = 0; expert < experts; ++expert) packed.emplace_back(k, n);
  at::parallel_for(0, experts * tiles, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = task / tiles;
      packed[expert].pack_moe_tile(source + expert * n * k, (task % tiles) * tile);
    }
  });
  for (auto& expert : packed) expert.finish_pack();
}

void pack_lossless_gate_up(vllm::riscv::LosslessExpertGateUp& packed, const Tensor& weight) {
  constexpr int64_t experts = 256;
  constexpr int64_t n = 1024;
  constexpr int64_t k = 2048;
  constexpr int64_t tile = vllm::riscv::kPackTile;
  constexpr int64_t tiles = n / tile;
  TORCH_CHECK(weight.is_cpu() && weight.scalar_type() == at::kBFloat16 &&
              weight.is_contiguous() && weight.sizes() == at::IntArrayRef({experts, n, k}));
  const auto* source = reinterpret_cast<const uint16_t*>(
      weight.const_data_ptr<at::BFloat16>());
  packed.reserve(experts);
  for (int64_t expert = 0; expert < experts; ++expert) packed.emplace_back(k, n);
  at::parallel_for(0, experts * tiles, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t expert = task / tiles;
      packed[expert].pack_moe_tile(source + expert * n * k, (task % tiles) * tile);
    }
  });
  for (auto& expert : packed) expert.finish_pack();
}
#endif

template <class Signature>
auto op(const char* name, const char* overload = "") {
  return c10::Dispatcher::singleton().findSchemaOrThrow(name, overload).typed<Signature>();
}

struct Layer {
  Tensor input_norm;
  Tensor post_norm;
  std::array<Tensor, 6> experts;
  std::vector<Tensor> attention;
  double input_eps;
  double post_eps;
  double attention_eps;
  double attention_scale;
  bool gdn;
  int64_t activation_or_window;
#if defined(__riscv_zvfbfwma)
  std::unique_ptr<vllm::riscv::gdn::LosslessWeights> lossless;
  std::unique_ptr<vllm::riscv::attn::LosslessWeights> lossless_attn;
  std::unique_ptr<vllm::riscv::LosslessExpertGateUp> lossless_gate_up;
  std::unique_ptr<vllm::riscv::LosslessExpertDown> lossless_down;
  std::unique_ptr<vllm::riscv::LosslessBf16Gemv> shared_gate_up_lossless;
  std::unique_ptr<vllm::riscv::LosslessBf16Gemv> shared_down_lossless;
  std::shared_ptr<const vllm::riscv::MoeLosslessEntry> lossless_moe;
#endif
};

class Qwen35Bf16DecodeStep : public torch::CustomClassHolder {
 public:
  Qwen35Bf16DecodeStep(TensorRows all_weights, Options options, Scalars scalars,
                      c10::List<int64_t> sections, bool interleaved, bool conv_dim_first)
      : interleaved_(interleaved), conv_dim_first_(conv_dim_first) {
    const char* profile_flag = std::getenv("VLLM_DECODE_PROFILE");
    profile_enabled_ = profile_flag && std::string_view(profile_flag) == "1";
    TORCH_CHECK(all_weights.size() == 40 && options.size() == 40 && scalars.size() == 40);
#if defined(__riscv_zvfbfwma)
    const char* flag = std::getenv("VLLM_EXPERIMENT_RVV_GDN_LOSSLESS");
    const bool use_lossless = flag && std::string_view(flag) == "1";
    const char* w2_flag = std::getenv("VLLM_EXPERIMENT_RVV_W2_LOSSLESS");
    const bool use_lossless_down = w2_flag && std::string_view(w2_flag) == "1";
    const char* attn_flag = std::getenv("VLLM_EXPERIMENT_RVV_ATTENTION_LOSSLESS");
    const bool use_lossless_attn = attn_flag && std::string_view(attn_flag) == "1";
    const char* w13_flag = std::getenv("VLLM_EXPERIMENT_RVV_W13_LAYERS");
    const char* primary_flag =
        std::getenv("VLLM_EXPERIMENT_RVV_MOE_PRIMARY");
    const bool primary = primary_flag &&
        std::string_view(primary_flag) == "1";
    int64_t w13_layers = 0;
    if (w13_flag != nullptr) {
      const std::string_view value(w13_flag);
      w13_layers = value == "all" ? 40 : std::atoi(w13_flag);
      if (w13_layers < 0) w13_layers = 0;
      if (w13_layers > 40) w13_layers = 40;
    }
#endif
    sections_.reserve(sections.size());
    for (const auto index : c10::irange(sections.size())) sections_.push_back(sections.get(index));
    layers_.reserve(all_weights.size());
    for (const auto index : c10::irange(all_weights.size())) {
      const auto weights = all_weights.get(index);
      const auto flags = options.get(index);
      const auto numbers = scalars.get(index);
      TORCH_CHECK(flags.size() == 2 && numbers.size() == 4);
      const bool gdn = flags.get(0) != 0;
      TORCH_CHECK(weights.size() == (gdn ? 15 : 13));
      Layer layer{
          weights.get(0), weights.get(1),
          {weights.get(2), weights.get(3), weights.get(4),
           weights.get(5), weights.get(6), weights.get(7)}, {},
          numbers.get(0), numbers.get(1), numbers.get(2), numbers.get(3),
          gdn, flags.get(1),
      };
      for (size_t i = 8; i < weights.size(); ++i) layer.attention.push_back(weights.get(i));
#if defined(__riscv_zvfbfwma)
      if (gdn && use_lossless) {
        layer.lossless = std::make_unique<vllm::riscv::gdn::LosslessWeights>();
        pack_lossless(layer.lossless->qkvz, layer.attention[0], 2048, 12288);
        pack_lossless(layer.lossless->output, layer.attention[6], 4096, 2048);
        lossless_bytes_ += layer.lossless->qkvz.payload_bytes() +
                           layer.lossless->output.payload_bytes();
      }
      if (!gdn && use_lossless_attn) {
        layer.lossless_attn =
            std::make_unique<vllm::riscv::attn::LosslessWeights>();
        pack_lossless(layer.lossless_attn->qkv, layer.attention[0], 2048, 9216);
        pack_lossless(layer.lossless_attn->output, layer.attention[4], 4096, 2048);
        lossless_attn_bytes_ += layer.lossless_attn->qkv.payload_bytes() +
                                layer.lossless_attn->output.payload_bytes();
      }
      if (use_lossless_down && !primary) {
        layer.lossless_down = std::make_unique<vllm::riscv::LosslessExpertDown>();
        pack_lossless_down(*layer.lossless_down, layer.experts[5]);
        for (const auto& expert : *layer.lossless_down) {
          lossless_down_bytes_ += expert.payload_bytes();
        }
      }
      if (primary) {
        layer.shared_gate_up_lossless =
            std::make_unique<vllm::riscv::LosslessBf16Gemv>(2048, 1024);
        pack_lossless(*layer.shared_gate_up_lossless, layer.experts[1], 2048, 1024);
        layer.shared_down_lossless =
            std::make_unique<vllm::riscv::LosslessBf16Gemv>(512, 2048);
        pack_lossless(*layer.shared_down_lossless, layer.experts[2], 512, 2048);
      }
      if (!primary && static_cast<int64_t>(index) < w13_layers) {
        layer.lossless_gate_up =
            std::make_unique<vllm::riscv::LosslessExpertGateUp>();
        pack_lossless_gate_up(*layer.lossless_gate_up, layer.experts[4]);
        for (const auto& expert : *layer.lossless_gate_up) {
          lossless_gate_up_bytes_ += expert.payload_bytes();
        }
      }
#endif
      layers_.push_back(std::move(layer));
    }
  }

  void set_moe_lossless_handles(c10::List<int64_t> handles) {
#if defined(__riscv_zvfbfwma)
    TORCH_CHECK(handles.size() == layers_.size());
    for (const auto index : c10::irange(handles.size())) {
      const int64_t handle = handles.get(index);
      if (handle != 0) {
        layers_[index].lossless_moe = vllm::riscv::get_moe_lossless(handle);
      }
    }
#else
    (void)handles;
#endif
  }

  std::tuple<Tensor, Tensor> run(Tensor hidden, Tensor residual,
                                  const Tensor& positions, TensorRows dynamic) {
    if (!profile_enabled_ && std::getenv("VLLM_RVV_QWEN35_PROFILE") != nullptr) {
      profile_enabled_ = true;
    }
    static const auto norm = op<Norm>("_C::riscv_add_rms_norm_mixed_bf16", "try_run");
    static const auto experts = op<Experts>("_C::try_qwen_shared_routed_top8_single_token");
    static const auto gdn = op<Gdn>("_C::try_rvv_gdn_decode_layer");
    static const auto attend = op<Attention>("_C::try_rvv_qwen_decode_paged_attention");
    static const auto gate = op<AttentionOutput>("_C::try_riscv_sigmoid_gate_project_bf16");
    TORCH_CHECK(dynamic.size() == layers_.size());
    const char* norm_flag = std::getenv("VLLM_EXPERIMENT_RVV_NORM_WORKSPACE");
    const bool use_norm_workspace = norm_flag && std::string_view(norm_flag) == "1";
    Tensor normalized_row;
    Tensor residual_row;
    if (use_norm_workspace) {
      TORCH_CHECK(hidden.is_cpu() && hidden.scalar_type() == at::kBFloat16 &&
                  hidden.dim() == 2 && hidden.size(0) == 1 &&
                  hidden.size(1) > 0 && hidden.size(1) % 32 == 0,
                  "Unsupported BF16 Decode shape");
      auto workspace = at::empty({2, hidden.size(1)}, hidden.options());
      normalized_row = workspace.narrow(0, 0, 1);
      residual_row = workspace.narrow(0, 1, 1);
    }
    auto normalize = [&](const Tensor& input, const Tensor& weight, double epsilon) {
      if (use_norm_workspace) {
        TORCH_CHECK(input.is_contiguous() && input.sizes() == normalized_row.sizes() &&
                    input.scalar_type() == at::kBFloat16 && input.is_cpu() &&
                    residual.is_contiguous() && residual.sizes() == input.sizes() &&
                    residual.scalar_type() == at::kBFloat16 && residual.is_cpu() &&
                    weight.is_contiguous() && weight.numel() == input.size(1) &&
                    weight.scalar_type() == at::kFloat && weight.is_cpu(),
                    "Unsupported BF16 Decode RMSNorm");
        vllm::riscv::residual_rms_norm_bf16_row(
            reinterpret_cast<const __bf16*>(input.const_data_ptr()),
            reinterpret_cast<const __bf16*>(residual.const_data_ptr()),
            weight.const_data_ptr<float>(),
            reinterpret_cast<__bf16*>(normalized_row.mutable_data_ptr()),
            reinterpret_cast<__bf16*>(residual_row.mutable_data_ptr()),
            input.size(1), epsilon);
        residual = residual_row;
        return normalized_row;
      }
      auto [normalized, sum] = norm.call(input, residual, weight, epsilon);
      TORCH_CHECK(normalized && sum, "Unsupported BF16 Decode RMSNorm");
      residual = std::move(*sum);
      return std::move(*normalized);
    };
    const auto profile_start = std::chrono::steady_clock::now();
    auto profile_mark = profile_start;
    auto elapsed_ms = [&]() {
      const auto now = std::chrono::steady_clock::now();
      const double ms = std::chrono::duration<double, std::milli>(now - profile_mark).count();
      profile_mark = now;
      return ms;
    };
    for (const auto index : c10::irange(layers_.size())) {
      const auto& layer = layers_[index];
      const auto& attention = layer.attention;
      const auto& w = layer.experts;
      const auto state = dynamic.get(index);
      if (profile_enabled_) profile_mark = std::chrono::steady_clock::now();
      if (index != 0) {
        hidden = normalize(hidden, layer.input_norm, layer.input_eps);
      }
      if (profile_enabled_) prof_[0] += elapsed_ms();

      OptionalTensor attn_out;
      if (layer.gdn) {
        TORCH_CHECK(state.size() == 4);
        auto ssm = state.get(1);
#if defined(__riscv_zvfbfwma)
        if (layer.lossless) {
          attn_out = vllm::riscv::gdn::decode_layer_lossless(
              hidden, attention[0], attention[1], attention[2], state.get(0),
              ssm, state.get(2), state.get(3), attention[3], attention[4],
              attention[5], layer.attention_eps, layer.activation_or_window,
              attention[6], conv_dim_first_, *layer.lossless);
        } else
#endif
        {
          attn_out = gdn.call(hidden, attention[0], attention[1], attention[2],
                             state.get(0), ssm, state.get(2), state.get(3),
                             attention[3], attention[4], attention[5], layer.attention_eps,
                             layer.activation_or_window, attention[6], conv_dim_first_);
        }
      } else {
        TORCH_CHECK(state.size() == 6);
        auto kv = state.get(0);
        OptionalTensor value;
        OptionalTensor output_gate;
#if defined(__riscv_zvfbfwma)
        const long long attn_t0 = profile_enabled_ ? vllm::riscv::subprof::now_ns() : 0;
#endif
#if defined(__riscv_zvfbfwma)
        if (layer.lossless_attn) {
          std::tie(value, output_gate) = vllm::riscv::attn::decode_paged_attention(
              hidden, attention[0], positions, attention[3], attention[1], attention[2],
              layer.attention_eps, sections_, interleaved_, kv, state.get(1), state.get(2),
              state.get(3), state.get(4), state.get(5), layer.attention_scale,
              layer.activation_or_window, &layer.lossless_attn->qkv);
        } else
#endif
        {
          std::tie(value, output_gate) = attend.call(
              hidden, attention[0], positions, attention[3], attention[1], attention[2],
              layer.attention_eps, sections_, interleaved_, kv, state.get(1), state.get(2),
              state.get(3), state.get(4), state.get(5), layer.attention_scale,
              layer.activation_or_window);
        }
        TORCH_CHECK(value && output_gate, "Unsupported BF16 paged attention");
#if defined(__riscv_zvfbfwma)
        const long long attn_t1 = profile_enabled_ ? vllm::riscv::subprof::now_ns() : 0;
        if (profile_enabled_) vllm::riscv::subprof::add(0, attn_t1 - attn_t0);
        if (layer.lossless_attn) {
          attn_out = vllm::riscv::attn::sigmoid_gate_project(
              *value, *output_gate, attention[4], &layer.lossless_attn->output);
        } else
#endif
        {
          attn_out = gate.call(*value, *output_gate, attention[4]);
        }
#if defined(__riscv_zvfbfwma)
        if (profile_enabled_) {
          vllm::riscv::subprof::add(1, vllm::riscv::subprof::now_ns() - attn_t1);
        }
#endif
      }
      if (profile_enabled_) {
        const double ms = elapsed_ms();
        prof_[layer.gdn ? 1 : 2] += ms;
      }

      TORCH_CHECK(attn_out, "Unsupported Qwen BF16 attention output");
      auto normalized = normalize(*attn_out, layer.post_norm, layer.post_eps);
      if (profile_enabled_) prof_[4] += elapsed_ms();
      OptionalTensor out;
#if defined(__riscv_zvfbfwma)
      if (layer.lossless_moe) {
        const auto* entry = layer.lossless_moe.get();
        out = vllm::riscv::try_qwen_top8_lossless_weights(
            normalized, w[0], w[1], w[2], w[3], w[4], w[5],
            &entry->gate_up, &entry->down,
            layer.shared_gate_up_lossless.get(),
            layer.shared_down_lossless.get());
      } else if (layer.lossless_gate_up || layer.lossless_down) {
        out = vllm::riscv::try_qwen_top8_lossless_weights(
            normalized, w[0], w[1], w[2], w[3], w[4], w[5],
            layer.lossless_gate_up ? layer.lossless_gate_up.get() : nullptr,
            layer.lossless_down ? layer.lossless_down.get() : nullptr);
      } else
#endif
      {
        out = experts.call(normalized, w[0], w[1], w[2], w[3], w[4], w[5]);
      }
      TORCH_CHECK(out, "Unsupported BF16 Top-8 FFN");
      hidden = std::move(*out);
      if (profile_enabled_) prof_[5] += elapsed_ms();
    }
    if (profile_enabled_) {
      prof_[6] += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - profile_start).count();
      ++prof_calls_;
#if defined(__riscv_zvfbfwma)
      ++vllm::riscv::subprof::g_steps;
#endif
    }
    return {hidden, residual};
  }

  int64_t lossless_bytes() const { return lossless_bytes_; }
  int64_t lossless_down_bytes() const { return lossless_down_bytes_; }
  int64_t lossless_gate_up_bytes() const { return lossless_gate_up_bytes_; }
  int64_t lossless_attn_bytes() const { return lossless_attn_bytes_; }

  Tensor profile() const {
    const double n = std::max<int64_t>(1, prof_calls_);
    std::vector<double> out(prof_.size());
    for (size_t i = 0; i < prof_.size(); ++i) out[i] = prof_[i] / n;
    return at::tensor(out, at::TensorOptions().dtype(at::kDouble));
  }

 private:
  std::vector<Layer> layers_;
  std::vector<int64_t> sections_;
  bool interleaved_;
  bool conv_dim_first_;
  int64_t lossless_bytes_ = 0;
  int64_t lossless_down_bytes_ = 0;
  int64_t lossless_gate_up_bytes_ = 0;
  int64_t lossless_attn_bytes_ = 0;
  bool profile_enabled_ = false;
  std::array<double, 7> prof_{};
  int64_t prof_calls_ = 0;
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, rvv_qwen35_decode_step) {
  rvv_qwen35_decode_step.class_<Qwen35Bf16DecodeStep>("Qwen35Bf16DecodeStep")
      .def(torch::init<TensorRows, Options, Scalars, c10::List<int64_t>, bool, bool>())
      .def("run", &Qwen35Bf16DecodeStep::run)
      .def("lossless_bytes", &Qwen35Bf16DecodeStep::lossless_bytes)
      .def("lossless_down_bytes", &Qwen35Bf16DecodeStep::lossless_down_bytes)
      .def("lossless_gate_up_bytes", &Qwen35Bf16DecodeStep::lossless_gate_up_bytes)
      .def("lossless_attn_bytes", &Qwen35Bf16DecodeStep::lossless_attn_bytes)
      .def("set_moe_lossless_handles",
           &Qwen35Bf16DecodeStep::set_moe_lossless_handles)
      .def("profile", &Qwen35Bf16DecodeStep::profile);
#if defined(__riscv_zvfbfwma)
  rvv_qwen35_decode_step.def("decode_subprofile",
                             &vllm::riscv::subprof::values);
#endif
}
