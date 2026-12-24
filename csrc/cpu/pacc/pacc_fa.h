// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <ATen/ATen.h>

namespace vllm_pacc {

// Experimental PACC FlashAttention entry points. The backend stays disabled
// until the Q/K/V/mask tiling is validated on b2p02 hardware.
bool fa_is_available();

bool fa_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const std::optional<at::Tensor>& mask,
    const std::optional<at::Tensor>& sinks,
    double scale,
    bool causal,
    at::Tensor& out);

}  // namespace vllm_pacc
