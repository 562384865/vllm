// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/ATen.h>
#include <torch/library.h>

#include "device_stats.h"
#include "pacc_context.h"
#include "pacc_fa.h"
#include "pacc_moe.h"


namespace {

c10::Dict<std::string, int64_t> pacc_device_stats(bool reset) {
  c10::Dict<std::string, int64_t> result;
  for (const auto& [name, value] : vllm_pacc::stats(reset)) {
    result.insert(name, value);
  }
  return result;
}

bool pacc_is_available() { return vllm_pacc::is_available(); }

int64_t pacc_pack_weight(const at::Tensor& weight) {
  return vllm_pacc::pack_weight(weight);
}

void pacc_release_weight(int64_t handle) {
  vllm_pacc::release_weight(handle);
}

void pacc_linear(
    const at::Tensor& x,
    int64_t handle,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out) {
  vllm_pacc::run_linear(x, handle, bias, out);
}

std::vector<int64_t> pacc_cma_info() { return vllm_pacc::cma_info(); }

int64_t pacc_pack_moe_weight(
    const at::Tensor& w13, const at::Tensor& w2) {
  return vllm_pacc::pack_moe_weight(w13, w2);
}

void pacc_moe(
    const at::Tensor& x,
    int64_t handle,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    at::Tensor& out) {
  vllm_pacc::run_moe(x, handle, topk_weights, topk_ids, out);
}

bool pacc_fa_is_available() { return vllm_pacc::fa_is_available(); }

bool pacc_fa_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const std::optional<at::Tensor>& mask,
    const std::optional<at::Tensor>& sinks,
    double scale,
    bool causal,
    at::Tensor& out) {
  return vllm_pacc::fa_forward(q, k, v, mask, sinks, scale, causal, out);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, pacc_ops) {
  pacc_ops.def("pacc_is_available() -> bool", &pacc_is_available);

  pacc_ops.def("pacc_pack_weight(Tensor weight) -> int");
  pacc_ops.impl("pacc_pack_weight", c10::DispatchKey::CPU, &pacc_pack_weight);

  pacc_ops.def("pacc_release_weight(int handle) -> ()", &pacc_release_weight);

  pacc_ops.def(
      "pacc_linear(Tensor x, int handle, Tensor? bias, Tensor(a!) out) -> ()");
  pacc_ops.impl("pacc_linear", c10::DispatchKey::CPU, &pacc_linear);

  pacc_ops.def("pacc_device_stats(bool reset=False) -> Dict(str, int)",
               &pacc_device_stats);
  pacc_ops.def("pacc_cma_info() -> int[]", &pacc_cma_info);

  pacc_ops.def("pacc_pack_moe_weight(Tensor w13, Tensor w2) -> int");
  pacc_ops.impl("pacc_pack_moe_weight", c10::DispatchKey::CPU, &pacc_pack_moe_weight);

  pacc_ops.def(
      "pacc_moe(Tensor x, int handle, Tensor topk_weights, Tensor topk_ids, "
      "Tensor(a!) out) -> ()");
  pacc_ops.impl("pacc_moe", c10::DispatchKey::CPU, &pacc_moe);

  pacc_ops.def("pacc_fa_is_available() -> bool", &pacc_fa_is_available);
  pacc_ops.def(
      "pacc_fa_forward(Tensor q, Tensor k, Tensor v, Tensor? mask, "
      "Tensor? sinks, float scale, bool causal, Tensor(a!) out) -> bool");
  pacc_ops.impl("pacc_fa_forward", c10::DispatchKey::CPU, &pacc_fa_forward);
}
