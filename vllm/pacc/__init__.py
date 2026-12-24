# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RISC-V CPU and PACC acceleration."""


def register_cpu_backends() -> None:
    from vllm import envs
    from vllm.model_executor.layers.cpu_gemm import register_cpu_gemm_backend

    from .linear import PaccCpuGemmBackend, RvvCpuGemmBackend

    register_cpu_gemm_backend(RvvCpuGemmBackend)
    if envs.VLLM_PACC:
        register_cpu_gemm_backend(PaccCpuGemmBackend)
