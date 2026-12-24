# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend interface for CPU unquantized GEMM dispatch."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import torch

CpuLinearFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None],
    torch.Tensor,
]


@dataclass(frozen=True, slots=True)
class CpuGemmContext:
    layer: torch.nn.Module
    n: int
    k: int
    dtype: torch.dtype
    remove_weight: bool


@dataclass(frozen=True, slots=True)
class CpuGemmBinding:
    fn: CpuLinearFn
    backend: str
    fallback: CpuLinearFn | None = None


class CpuGemmBackend(ABC):
    """One CPU GEMM implementation that can be selected by the registry."""

    name: ClassVar[str]
    priority: ClassVar[int]

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Cheap, side-effect free availability check."""

    @classmethod
    @abstractmethod
    def supports(cls, ctx: CpuGemmContext) -> bool:
        """Whether this backend can handle the layer without allocating."""

    @classmethod
    @abstractmethod
    def bind(cls, ctx: CpuGemmContext) -> CpuGemmBinding | None:
        """Create the bound linear function; may repack weights or allocate."""


def clear_cpu_linear_weight(layer: torch.nn.Module, dtype: torch.dtype) -> None:
    layer.weight = torch.nn.Parameter(
        torch.empty(0, dtype=dtype, device=layer.weight.device),
        requires_grad=False,
    )
