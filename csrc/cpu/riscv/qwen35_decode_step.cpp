// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/irange.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <array>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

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
};

class Qwen35Bf16DecodeStep : public torch::CustomClassHolder {
 public:
  Qwen35Bf16DecodeStep(TensorRows all_weights, Options options, Scalars scalars,
                      c10::List<int64_t> sections, bool interleaved, bool conv_dim_first)
      : interleaved_(interleaved), conv_dim_first_(conv_dim_first) {
    TORCH_CHECK(all_weights.size() == 40 && options.size() == 40 && scalars.size() == 40);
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
      layers_.push_back(std::move(layer));
    }
  }

  std::tuple<Tensor, Tensor> run(Tensor hidden, Tensor residual,
                                  const Tensor& positions, TensorRows dynamic) {
    static const auto norm = op<Norm>("_C::riscv_add_rms_norm_mixed_bf16", "try_run");
    static const auto experts = op<Experts>("_C::try_qwen_shared_routed_top8_single_token");
    static const auto gdn = op<Gdn>("_C::try_rvv_gdn_decode_layer");
    static const auto attend = op<Attention>("_C::try_rvv_qwen_decode_paged_attention");
    static const auto gate = op<AttentionOutput>("_C::try_riscv_sigmoid_gate_project_bf16");
    TORCH_CHECK(dynamic.size() == layers_.size());
    for (const auto index : c10::irange(layers_.size())) {
      const auto& layer = layers_[index];
      const auto& attention = layer.attention;
      const auto& w = layer.experts;
      const auto state = dynamic.get(index);
      if (index != 0) {
        auto [normalized, sum] = norm.call(hidden, residual, layer.input_norm, layer.input_eps);
        TORCH_CHECK(normalized && sum, "Unsupported BF16 input RMSNorm");
        hidden = std::move(*normalized);
        residual = std::move(*sum);
      }

      OptionalTensor attn_out;
      if (layer.gdn) {
        TORCH_CHECK(state.size() == 4);
        auto ssm = state.get(1);
        attn_out = gdn.call(hidden, attention[0], attention[1], attention[2],
                             state.get(0), ssm, state.get(2), state.get(3), attention[3],
                             attention[4], attention[5], layer.attention_eps,
                             layer.activation_or_window, attention[6], conv_dim_first_);
      } else {
        TORCH_CHECK(state.size() == 6);
        auto kv = state.get(0);
        auto [value, output_gate] = attend.call(
            hidden, attention[0], positions, attention[3], attention[1], attention[2],
            layer.attention_eps, sections_, interleaved_, kv, state.get(1), state.get(2),
            state.get(3), state.get(4), state.get(5), layer.attention_scale,
            layer.activation_or_window);
        TORCH_CHECK(value && output_gate, "Unsupported BF16 paged attention");
        attn_out = gate.call(*value, *output_gate, attention[4]);
      }

      TORCH_CHECK(attn_out, "Unsupported Qwen BF16 attention output");
      auto [normalized, sum] = norm.call(*attn_out, residual, layer.post_norm, layer.post_eps);
      TORCH_CHECK(normalized && sum, "Unsupported BF16 post-attention RMSNorm");
      auto out = experts.call(*normalized, w[0], w[1], w[2], w[3], w[4], w[5]);
      TORCH_CHECK(out, "Unsupported BF16 Top-8 FFN");
      hidden = std::move(*out);
      residual = std::move(*sum);
    }
    return {hidden, residual};
  }

 private:
  std::vector<Layer> layers_;
  std::vector<int64_t> sections_;
  bool interleaved_;
  bool conv_dim_first_;
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, rvv_qwen35_decode_step) {
  rvv_qwen35_decode_step.class_<Qwen35Bf16DecodeStep>("Qwen35Bf16DecodeStep")
      .def(torch::init<TensorRows, Options, Scalars, c10::List<int64_t>, bool, bool>())
      .def("run", &Qwen35Bf16DecodeStep::run);
}
