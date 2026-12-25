# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execution policy for a CPU model step."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.worker.cpu.input_batch import InputBatch


@dataclass(frozen=True, slots=True)
class ForwardPlan:
    prefill_tokens: int
    decode_tokens: int

    @property
    def allow_device(self) -> bool:
        # PACC dense/MoE kernels can execute the prefill rows of a mixed
        # prefill+decode batch; pure decode still stays on the CPU fast path.
        return self.prefill_tokens > 0

    @classmethod
    def from_batch(cls, batch: "InputBatch") -> "ForwardPlan":
        if batch.decode_graph_eligible or not batch.has_prefill:
            return cls(0, batch.num_tokens)
        is_prefill = batch.is_prefilling_np
        if batch.prefill_runs_as_decode_np is not None:
            is_prefill = is_prefill & ~batch.prefill_runs_as_decode_np
        count = int(batch.num_scheduled_tokens[is_prefill].sum())
        return cls(count, batch.num_tokens - count)


_forward_plan: ContextVar[ForwardPlan | None] = ContextVar(
    "pacc_forward_plan", default=None
)


def get_forward_plan() -> ForwardPlan | None:
    return _forward_plan.get()


@contextmanager
def use_forward_plan(plan: ForwardPlan) -> Iterator[None]:
    token = _forward_plan.set(plan)
    try:
        yield
    finally:
        _forward_plan.reset(token)
