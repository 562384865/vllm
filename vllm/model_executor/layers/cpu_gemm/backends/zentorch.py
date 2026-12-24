# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZenDNN CPU GEMM backend."""

import torch

from vllm import envs
from vllm.platforms import current_platform

from ..base import (
    CpuGemmBackend,
    CpuGemmBinding,
    CpuGemmContext,
    clear_cpu_linear_weight,
)


class ZenTorchCpuGemmBackend(CpuGemmBackend):
    name = "zentorch"
    priority = 20

    @classmethod
    def is_available(cls) -> bool:
        return current_platform.is_zen_cpu() and hasattr(
            torch.ops.zentorch, "zentorch_linear_unary"
        )

    @classmethod
    def supports(cls, ctx: CpuGemmContext) -> bool:
        return ctx.layer.weight.ndim == 2

    @classmethod
    def bind(cls, ctx: CpuGemmContext) -> CpuGemmBinding:
        zen_weight = ctx.layer.weight.detach()
        is_prepacked = False
        if envs.VLLM_ZENTORCH_WEIGHT_PREPACK and hasattr(
            torch.ops.zentorch, "zentorch_weight_prepack_for_linear"
        ):
            zen_weight = torch.ops.zentorch.zentorch_weight_prepack_for_linear(
                zen_weight
            )
            is_prepacked = True
        if ctx.remove_weight:
            clear_cpu_linear_weight(ctx.layer, ctx.dtype)

        def linear(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
            _weight: torch.Tensor = zen_weight,
            _prepacked: bool = is_prepacked,
        ) -> torch.Tensor:
            return torch.ops.zentorch.zentorch_linear_unary(
                x, _weight, bias, is_weight_prepacked=_prepacked
            )

        return CpuGemmBinding(fn=linear, backend=cls.name)
