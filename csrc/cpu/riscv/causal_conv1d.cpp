// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>

#include <optional>

#include "causal_conv1d.h"

namespace vllm::riscv {
namespace {

const uint16_t* silu_table() {
  // All BF16 inputs, evaluated once with the same activation as Torch prefill.
  static const auto table =
      at::silu(at::arange(65536, at::kInt).to(at::kShort).view(at::kBFloat16));
  return reinterpret_cast<const uint16_t*>(
      table.const_data_ptr<at::BFloat16>());
}

at::Tensor causal_conv1d(const at::Tensor& x, const at::Tensor& weight,
                         at::Tensor state, const at::Tensor& slots,
                         const std::optional<at::Tensor>& starts,
                         const std::optional<at::Tensor>& initial,
                         int64_t pad_slot) {
  TORCH_CHECK(x.is_cpu() && x.dim() == 2 && x.stride(1) == 1 &&
              x.scalar_type() == at::kBFloat16);
  const int64_t dim = x.size(1);
  const int64_t tiles = (dim + kPackTile - 1) / kPackTile;
  TORCH_CHECK(dim > 0 && weight.is_cpu() && weight.is_contiguous() &&
              weight.sizes() == at::IntArrayRef({tiles, 4, kPackTile}) &&
              weight.scalar_type() == at::kBFloat16);
  TORCH_CHECK(state.is_cpu() && state.dim() == 3 && state.size(1) == dim &&
              state.size(2) == 3 && state.scalar_type() == at::kBFloat16);
  at::assert_no_internal_overlap(state);
  TORCH_CHECK(slots.is_cpu() && slots.dim() == 1 &&
              slots.scalar_type() == at::kInt);
  const bool prefill = starts.has_value();
  const int64_t batch = slots.numel();
  TORCH_CHECK(prefill == initial.has_value());
  if (prefill) {
    TORCH_CHECK(starts->is_cpu() && starts->dim() == 1 &&
                starts->numel() == batch + 1 &&
                starts->scalar_type() == at::kInt);
    TORCH_CHECK(initial->is_cpu() && initial->dim() == 1 &&
                initial->numel() == batch &&
                initial->scalar_type() == at::kBool);
  } else {
    TORCH_CHECK(batch == x.size(0));
  }
  const auto ids = slots.contiguous();
  const auto offsets = prefill ? starts->contiguous() : at::Tensor();
  const auto flags = prefill ? initial->contiguous() : at::Tensor();
  const auto* idx = ids.const_data_ptr<int32_t>();
  const auto* loc = prefill ? offsets.const_data_ptr<int32_t>() : nullptr;
  const auto* has_state = prefill ? flags.const_data_ptr<bool>() : nullptr;
  TORCH_CHECK(!prefill || (loc[0] == 0 && loc[batch] == x.size(0)));
  for (int64_t i = 0; i < batch; ++i) {
    if (prefill) {
      TORCH_CHECK(loc[i] <= loc[i + 1], "Invalid sequence offsets");
      if (loc[i] == loc[i + 1]) continue;
    }
    TORCH_CHECK(idx[i] == pad_slot || (idx[i] >= 0 && idx[i] < state.size(0)),
                "Invalid convolution state slot");
  }

  auto out = at::empty(x.sizes(), x.options());
  const auto* src =
      reinterpret_cast<const uint16_t*>(x.const_data_ptr<at::BFloat16>());
  const auto* w =
      reinterpret_cast<const uint16_t*>(weight.const_data_ptr<at::BFloat16>());
  auto* cache =
      reinterpret_cast<uint16_t*>(state.mutable_data_ptr<at::BFloat16>());
  auto* dst = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
  const auto* lut = prefill ? silu_table() : nullptr;
  const auto* decode_table =
      !prefill && std::fegetround() == FE_TONEAREST
          ? sigmoid_lut::table().data()
          : nullptr;
  auto kernel = prefill ? conv4::forward<true> : conv4::forward<false>;
  kernel(src, x.stride(0), w, cache, state.stride(0), state.stride(1),
         state.stride(2), dst, dim, batch, idx, loc, has_state, pad_slot, lut,
         decode_table);
  return out;
}

}  // namespace
}  // namespace vllm::riscv

TORCH_LIBRARY_FRAGMENT(_C, rvv_conv_ops) {
  rvv_conv_ops.def(
      "riscv_causal_conv1d(Tensor x, Tensor weight, Tensor(a!) state, "
      "Tensor slots, Tensor? starts, Tensor? initial, int pad_slot) -> Tensor");
  rvv_conv_ops.impl("riscv_causal_conv1d", c10::DispatchKey::CPU,
                    &vllm::riscv::causal_conv1d);
}
