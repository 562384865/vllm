# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selection and runtime dispatch for CPU GEMM backends."""

import torch

from vllm import envs
from vllm.logger import init_logger

from .base import CpuGemmBackend, CpuGemmBinding, CpuGemmContext

logger = init_logger(__name__)

_BACKENDS: dict[str, type[CpuGemmBackend]] = {}


def register_cpu_gemm_backend(backend: type[CpuGemmBackend]) -> None:
    if backend.name in _BACKENDS:
        if _BACKENDS[backend.name] is backend:
            return
        raise ValueError(f"CPU GEMM backend {backend.name!r} is already registered")

    _BACKENDS[backend.name] = backend


def registered_cpu_gemm_backends() -> list[type[CpuGemmBackend]]:
    return sorted(_BACKENDS.values(), key=lambda backend: backend.priority)


def _selected_backends() -> list[type[CpuGemmBackend]]:
    spec = envs.VLLM_CPU_GEMM_BACKEND.strip()
    if spec in ("", "auto"):
        return registered_cpu_gemm_backends()

    strict = envs.VLLM_CPU_GEMM_BACKEND_STRICT
    selected = []
    for raw_name in spec.split(","):
        name = raw_name.strip()
        if not name:
            continue
        backend = _BACKENDS.get(name)
        if backend is None:
            message = f"Unknown CPU GEMM backend {name!r}"
            if strict:
                raise ValueError(message)
            logger.warning_once("%s; skipping", message)
            continue
        selected.append(backend)
    return selected


def wrap_cpu_gemm_binding(binding: CpuGemmBinding) -> CpuGemmBinding:
    """Wrap a binding so runtime failures can use its fallback."""

    if binding.fallback is None:
        return binding

    fallback = binding.fallback

    def wrapped(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        try:
            return binding.fn(x, weight, bias)
        except Exception as exc:
            logger.warning_once(
                "CPU GEMM backend %s failed at runtime: %s; using fallback",
                binding.backend,
                exc,
            )
            return fallback(x, weight, bias)

    return CpuGemmBinding(
        fn=wrapped,
        backend=binding.backend,
        fallback=None,
    )


def dispatch_cpu_gemm(ctx: CpuGemmContext) -> CpuGemmBinding | None:
    strict = envs.VLLM_CPU_GEMM_BACKEND_STRICT
    explicit = envs.VLLM_CPU_GEMM_BACKEND.strip() not in ("", "auto")

    for backend in _selected_backends():
        if not backend.is_available():
            message = f"CPU GEMM backend {backend.name!r} is unavailable"
            if strict and explicit:
                raise RuntimeError(message)
            if explicit:
                logger.warning_once("%s; trying next backend", message)
            continue

        if not backend.supports(ctx):
            message = (
                f"CPU GEMM backend {backend.name!r} does not support "
                f"N={ctx.n} K={ctx.k} dtype={ctx.dtype}"
            )
            if strict and explicit:
                raise RuntimeError(message)
            continue

        try:
            binding = backend.bind(ctx)
        except Exception as exc:
            if strict and explicit:
                raise
            logger.warning_once(
                "CPU GEMM backend %s failed to bind: %s", backend.name, exc
            )
            continue

        if binding is None:
            continue

        logger.debug_once(
            "CPU unquantized GEMM dispatch: using %s", binding.backend
        )
        return binding

    return None
