# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from torch import Tensor

from vllm import ir
from vllm.platforms import CpuArchEnum, current_platform

current_platform.import_kernels()

CUDA_ALIKE = current_platform.is_cuda_alike()
"""Most kernels in this file are supported on all CUDA-alike platforms."""
IS_ROCM = current_platform.is_rocm()
"""ROCm needs shape normalization before calling some vLLM C kernels."""
IS_RISCV_CPU = (
    current_platform.is_cpu()
    and current_platform.get_cpu_architecture() == CpuArchEnum.RISCV
)
"""The RISC-V CPU kernels take the same contiguous-row layout."""
GPGPU_DEVICE = CUDA_ALIKE or current_platform.is_xpu()
VLLM_C_NORM = GPGPU_DEVICE or IS_RISCV_CPU

rms_no_var_size = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None
    and (
        weight is None
        or weight.dtype == x.dtype
        or (IS_RISCV_CPU and weight.dtype == torch.float32)
    )
)
"""vLLM kernel requires no variance_size override and matching input/weight dtype.
RISC-V also accepts FP32 weights for Gemma-style norms."""


@ir.ops.rms_norm.register_impl(
    "vllm_c", supports_args=rms_no_var_size, supported=VLLM_C_NORM
)
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    assert variance_size is None
    if (
        IS_RISCV_CPU
        and x.ndim == 3
        and not x.is_contiguous()
        and x.stride(-1) == 1
        and x.dtype == torch.bfloat16
        and weight is not None
        and weight.dtype == torch.float32
        and weight.is_contiguous()
        and weight.numel() == x.size(-1)
    ):
        op = getattr(torch.ops._C, "rms_norm_mixed_strided_out", None)
        if op is not None:
            output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            op(output, x, weight, epsilon)
            return output
    # ROCm and RISC-V C kernels operate on contiguous rows. Higher-rank callers
    # still normalize over the last dimension, so flatten all leading dims.
    flatten = (IS_ROCM or IS_RISCV_CPU) and (x.dim() > 2 or not x.is_contiguous())
    if flatten:
        original_shape = x.shape
        x = x.reshape(-1, original_shape[-1])
        output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    else:
        original_shape = None
        output = torch.empty(x.shape, device=x.device, dtype=x.dtype)

    if IS_RISCV_CPU and weight is not None and weight.dtype == torch.float32:
        torch.ops._C.rms_norm_mixed(output, x, weight, epsilon)
    else:
        torch.ops._C.rms_norm(output, x, weight, epsilon)
    if original_shape is not None:
        return output.reshape(original_shape)
    return output


rms_add_no_var_size = lambda x, x_residual, weight, epsilon, variance_size=None: (
    variance_size is None
    and (
        weight is None
        or weight.dtype == x.dtype
        or (IS_RISCV_CPU and weight.dtype == torch.float32)
    )
)
"""vLLM Kernel does not support variance_size parameter and requires
matching input/weight dtype."""


RISCV_FUNCTIONAL_MIXED_NORM = IS_RISCV_CPU and hasattr(
    torch.ops._C, "riscv_add_rms_norm_mixed_bf16"
)

if RISCV_FUNCTIONAL_MIXED_NORM:

    @torch.library.register_fake("_C::riscv_add_rms_norm_mixed_bf16")
    def _riscv_add_rms_norm_mixed_bf16_fake(
        input: Tensor, residual: Tensor, weight: Tensor, epsilon: float
    ) -> tuple[Tensor, Tensor]:
        return torch.empty_like(input), torch.empty_like(residual)

    @torch.library.register_fake("_C::fused_add_rms_norm_mixed_out")
    def _fused_add_rms_norm_mixed_out_fake(
        input: Tensor, residual: Tensor, weight: Tensor, epsilon: float
    ) -> tuple[Tensor, Tensor]:
        return torch.empty_like(input), torch.empty_like(residual)


def fused_add_rms_norm_functional(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    if (
        variance_size is None
        and x.ndim == 2
        and x.dtype == x_residual.dtype == torch.bfloat16
        and x.shape == x_residual.shape
        and x.is_contiguous()
        and x_residual.is_contiguous()
        and weight is not None
        and weight.dtype == torch.float32
        and weight.numel() == x.size(1)
        and weight.is_contiguous()
    ):
        if x.size(0) == 1 and x.size(1) > 0 and x.size(1) % 32 == 0:
            return torch.ops._C.riscv_add_rms_norm_mixed_bf16(
                x, x_residual, weight, epsilon
            )
        op = getattr(torch.ops._C, "fused_add_rms_norm_mixed_out", None)
        if op is not None:
            return op(x, x_residual, weight, epsilon)
    return fused_add_rms_norm.impl_fn(
        x.clone(), x_residual.clone(), weight, epsilon, variance_size
    )


@ir.ops.fused_add_rms_norm.register_impl(
    "vllm_c",
    supports_args=rms_add_no_var_size,
    supported=VLLM_C_NORM,
    inplace=True,
    functional_impl=(
        fused_add_rms_norm_functional if RISCV_FUNCTIONAL_MIXED_NORM else None
    ),
)
def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    assert variance_size is None
    contiguous = x.is_contiguous() and x_residual.is_contiguous()
    if (IS_ROCM or IS_RISCV_CPU) and not contiguous:
        output, residual = ir.ops.fused_add_rms_norm.impls["native"].impl_fn(
            x, x_residual, weight, epsilon
        )
        x.copy_(output)
        x_residual.copy_(residual)
        return x, x_residual

    # ROCm and RISC-V C kernels operate on contiguous rows. Higher-rank
    # callers still normalize over the last dimension, so flatten all leading
    # dims.
    original_shape = None
    if (IS_ROCM or IS_RISCV_CPU) and x.dim() > 2:
        original_shape = x.shape
        x = x.view(-1, original_shape[-1])
        x_residual = x_residual.view(-1, original_shape[-1])

    if IS_RISCV_CPU and weight is not None and weight.dtype == torch.float32:
        torch.ops._C.fused_add_rms_norm_mixed(x, x_residual, weight, epsilon)
    else:
        torch.ops._C.fused_add_rms_norm(x, x_residual, weight, epsilon)
    if original_shape is not None:
        return x.view(original_shape), x_residual.view(original_shape)
    return x, x_residual


def rope_supported_args(
    positions: Tensor,
    query: Tensor,
    key: Tensor | None,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> bool:
    # The C++ kernels need a [max_position, rot_dim] cache (FoPE uses 3D). They
    # read it in its own dtype, so it need not match the query's.
    return cos_sin_cache.dim() == 2 and (key is None or key.dtype == query.dtype)


def rotary_embedding_functional(
    positions: Tensor,
    query: Tensor,
    key: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> tuple[Tensor, Tensor]:
    from vllm import _custom_ops as ops

    num_tokens = positions.numel()
    q = query.reshape(num_tokens, -1, head_size)
    k = key.reshape(num_tokens, -1, head_size)
    query_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    key_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    ops.rotary_embedding_out(
        positions.flatten(), q, k, query_out, key_out, head_size, cos_sin_cache, is_neox
    )
    return query_out.view(query.shape), key_out.view(key.shape)


@ir.ops.rotary_embedding.register_impl(
    "vllm_c",
    supports_args=rope_supported_args,
    supported=CUDA_ALIKE,
    inplace=True,
    functional_impl=rotary_embedding_functional,
)
def rotary_embedding(
    positions: Tensor,
    query: Tensor,
    key: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> tuple[Tensor, Tensor]:
    from vllm import _custom_ops as ops

    ops.rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox)
    return query, key


def rope_query_only_supported_args(
    positions: Tensor,
    query: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> bool:
    return rope_supported_args(
        positions, query, None, head_size, cos_sin_cache, is_neox
    )


def rotary_embedding_query_only_functional(
    positions: Tensor,
    query: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> Tensor:
    from vllm import _custom_ops as ops

    q = query.reshape(positions.numel(), -1, head_size)
    query_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    ops.rotary_embedding_out(
        positions.flatten(), q, None, query_out, None, head_size, cos_sin_cache, is_neox
    )
    return query_out.view(query.shape)


@ir.ops.rotary_embedding_query_only.register_impl(
    "vllm_c",
    supports_args=rope_query_only_supported_args,
    supported=CUDA_ALIKE,
    inplace=True,
    functional_impl=rotary_embedding_query_only_functional,
)
def rotary_embedding_query_only(
    positions: Tensor,
    query: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> Tensor:
    from vllm import _custom_ops as ops

    ops.rotary_embedding(positions, query, None, head_size, cos_sin_cache, is_neox)
    return query
