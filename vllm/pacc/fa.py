# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental PACC FlashAttention entry points (disabled by default)."""

import torch

from vllm import envs


def pacc_fa_available() -> bool:
    if not envs.VLLM_PACC_FA:
        return False
    if not hasattr(torch.ops._C, "pacc_fa_is_available"):
        return False
    return bool(torch.ops._C.pacc_fa_is_available())


def pacc_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    causal: bool,
    mask: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> bool:
    return bool(torch.ops._C.pacc_fa_forward(q, k, v, mask, sinks, scale, causal, out))
