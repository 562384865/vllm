# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""oneDNN CPU GEMM backend."""

from vllm import _cpu_ops as cpu_ops
from vllm.platforms import CpuArchEnum, current_platform

from ..base import (
    CpuGemmBackend,
    CpuGemmBinding,
    CpuGemmContext,
    clear_cpu_linear_weight,
)


class OneDnnCpuGemmBackend(CpuGemmBackend):
    name = "onednn"
    priority = 40

    @classmethod
    def is_available(cls) -> bool:
        return (
            cpu_ops._supports_onednn
            and current_platform.get_cpu_architecture() != CpuArchEnum.POWERPC
        )

    @classmethod
    def supports(cls, ctx: CpuGemmContext) -> bool:
        return ctx.layer.weight.ndim == 2

    @classmethod
    def bind(cls, ctx: CpuGemmContext) -> CpuGemmBinding:
        handler = cpu_ops.create_onednn_mm(ctx.layer.weight.t(), 32)
        if ctx.remove_weight:
            clear_cpu_linear_weight(ctx.layer, ctx.dtype)

        def linear(
            x,
            weight,
            bias,
            _handler=handler,
        ):
            return cpu_ops.onednn_mm(_handler, x, bias)

        return CpuGemmBinding(fn=linear, backend=cls.name)
