# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Built-in CPU GEMM backends."""

from vllm.model_executor.layers.cpu_gemm.registry import (
    register_cpu_gemm_backend,
)

from .onednn import OneDnnCpuGemmBackend
from .sgl import SglCpuGemmBackend
from .torch import TorchCpuGemmBackend
from .zentorch import ZenTorchCpuGemmBackend

for _backend in (
    ZenTorchCpuGemmBackend,
    SglCpuGemmBackend,
    OneDnnCpuGemmBackend,
    TorchCpuGemmBackend,
):
    register_cpu_gemm_backend(_backend)

__all__ = [
    "OneDnnCpuGemmBackend",
    "SglCpuGemmBackend",
    "TorchCpuGemmBackend",
    "ZenTorchCpuGemmBackend",
]
