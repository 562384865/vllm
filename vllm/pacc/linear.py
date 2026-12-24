# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RISC-V BF16 linear bindings for RVV and PACC."""

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.config import CompilationMode, get_current_vllm_config_or_none
from vllm.model_executor.layers.cpu_gemm.base import (
    CpuGemmBackend,
    CpuGemmBinding,
    CpuGemmContext,
    clear_cpu_linear_weight,
)

from .plan import get_forward_plan


def _is_eager() -> bool:
    config = get_current_vllm_config_or_none()
    return config is None or config.compilation_config.mode == CompilationMode.NONE


class RvvCpuGemmBackend(CpuGemmBackend):
    name = "rvv"
    priority = 11
    requests_cma = False

    @classmethod
    def is_available(cls) -> bool:
        return hasattr(torch.ops._C, "riscv_linear_bf16")

    @classmethod
    def supports(cls, ctx: CpuGemmContext) -> bool:
        return ctx.dtype == torch.bfloat16 and ctx.n > 0 and ctx.k > 0

    @classmethod
    def bind(cls, ctx: CpuGemmContext) -> CpuGemmBinding | None:
        if not _is_eager():
            return CpuGemmBinding(fn=F.linear, backend="torch")

        n, k = ctx.n, ctx.k
        orig_weight = ctx.layer.weight
        packed = None
        in_cma = False
        if ctx.remove_weight:
            request_cma = cls.requests_cma and k % 64 == 0
            packed, in_cma = torch.ops._C.riscv_pack_bf16_weight(
                orig_weight, request_cma
            )
            if request_cma and not in_cma and envs.VLLM_PACC_STRICT:
                raise RuntimeError(
                    "PACC could not pack layer "
                    f"N={ctx.n} K={ctx.k} dtype={ctx.dtype}"
                )
            clear_cpu_linear_weight(ctx.layer, ctx.dtype)

        ctx.layer._riscv_linear_orig_weight = orig_weight
        stored_weight = packed if packed is not None else orig_weight
        ctx.layer._riscv_linear_weight = stored_weight
        ctx.layer._riscv_linear_in_cma = in_cma
        ctx.layer._riscv_linear_backend = "pacc" if in_cma else "rvv"

        def linear(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> torch.Tensor:
            flat_x = x.reshape(-1, k)
            step = get_forward_plan() if in_cma else None
            allow_device = step is not None and step.allow_device
            linear_weight = stored_weight
            if allow_device and n == 1 and k == 2048 and 128 <= flat_x.shape[0] <= 512:
                # The RVV dot-product kernel shares weight loads across
                # token rows. The device pads the projection to 64 columns.
                linear_weight = orig_weight
                allow_device = False
            out = x.new_empty((*x.shape[:-1], n))
            torch.ops._C.riscv_linear_bf16(
                flat_x,
                linear_weight,
                n,
                bias,
                allow_device,
                out.reshape(-1, n),
            )
            return out

        return CpuGemmBinding(fn=linear, backend="pacc" if in_cma else "rvv")


class PaccCpuGemmBackend(RvvCpuGemmBackend):
    name = "pacc"
    priority = 10
    requests_cma = True

    @classmethod
    def is_available(cls) -> bool:
        return super().is_available() and hasattr(torch.ops._C, "pacc_is_available")
