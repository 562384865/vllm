# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SGL (AMX) CPU GEMM backend."""

import torch

from vllm import _cpu_ops as cpu_ops

from ..base import (
    CpuGemmBackend,
    CpuGemmBinding,
    CpuGemmContext,
    clear_cpu_linear_weight,
)


class SglCpuGemmBackend(CpuGemmBackend):
    name = "sgl"
    priority = 30

    @classmethod
    def is_available(cls) -> bool:
        return hasattr(cpu_ops, "weight_packed_linear_cpu") and hasattr(
            torch.ops._C, "convert_weight_packed"
        )

    @classmethod
    def supports(cls, ctx: CpuGemmContext) -> bool:
        from vllm.model_executor.layers.utils import check_cpu_sgl_kernel

        return check_cpu_sgl_kernel(ctx.n, ctx.k, ctx.dtype)

    @classmethod
    def bind(cls, ctx: CpuGemmContext) -> CpuGemmBinding:
        packed_weight = torch.ops._C.convert_weight_packed(ctx.layer.weight)
        bias = getattr(ctx.layer, "bias", None)
        if bias is not None:
            ctx.layer.bias.data = ctx.layer.bias.to(torch.float32)
        if ctx.remove_weight:
            clear_cpu_linear_weight(ctx.layer, ctx.dtype)

        def linear(
            x,
            weight,
            bias,
            _packed=packed_weight,
            _n=ctx.n,
        ):
            return cpu_ops.weight_packed_linear_cpu(x, _packed, _n, bias)

        return CpuGemmBinding(fn=linear, backend=cls.name)
