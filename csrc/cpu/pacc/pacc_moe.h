// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <ATen/ATen.h>

namespace vllm_pacc {

int64_t pack_moe_weight(
    const at::Tensor& w13,
    const at::Tensor& w2);

void run_moe(
    const at::Tensor& x,
    int64_t handle,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    at::Tensor& out);

void run_moe_shared(
    const at::Tensor& x,
    int64_t handle,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const at::Tensor& shared_gu,
    const at::Tensor& shared_down,
    const at::Tensor& gate_weight,
    at::Tensor& out);

}  // namespace vllm_pacc
