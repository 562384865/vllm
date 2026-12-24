# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch fallback CPU GEMM backend."""

import torch

from ..base import CpuGemmBackend, CpuGemmBinding, CpuGemmContext


class TorchCpuGemmBackend(CpuGemmBackend):
    name = "torch"
    priority = 100

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def supports(cls, ctx: CpuGemmContext) -> bool:
        return ctx.layer.weight.ndim == 2

    @classmethod
    def bind(cls, ctx: CpuGemmContext) -> CpuGemmBinding:
        return CpuGemmBinding(
            fn=torch.nn.functional.linear,
            backend=cls.name,
        )
