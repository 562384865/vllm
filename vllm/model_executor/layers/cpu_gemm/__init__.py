# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU GEMM backend registry."""

from .base import CpuGemmBackend, CpuGemmBinding, CpuGemmContext
from .registry import (
    dispatch_cpu_gemm,
    register_cpu_gemm_backend,
    registered_cpu_gemm_backends,
    wrap_cpu_gemm_binding,
)

# Importing the built-in backends registers them.
from . import backends  # noqa: E402,F401

__all__ = [
    "CpuGemmBackend",
    "CpuGemmBinding",
    "CpuGemmContext",
    "dispatch_cpu_gemm",
    "register_cpu_gemm_backend",
    "registered_cpu_gemm_backends",
    "wrap_cpu_gemm_binding",
]
