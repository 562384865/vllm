# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the per-step execution plan used by the RISC-V linear backend."""

import numpy as np

from vllm.pacc.plan import ForwardPlan
from vllm.v1.worker.cpu.input_batch import BatchReqState


def _batch(
    scheduled: list[int],
    prefilling: list[bool],
    *,
    runs_as_decode: list[bool] | None = None,
    decode_graph_eligible: bool = False,
) -> BatchReqState:
    scheduled_np = np.asarray(scheduled, dtype=np.int32)
    prefilling_np = np.asarray(prefilling, dtype=np.bool_)
    return BatchReqState(
        req_ids=[str(i) for i in range(len(scheduled))],
        num_scheduled_tokens=scheduled_np,
        num_tokens=int(scheduled_np.sum()),
        idx_mapping_np=np.arange(len(scheduled), dtype=np.intp),
        prefill_len_np=np.zeros(len(scheduled), dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(len(scheduled), dtype=np.int32),
        is_prefilling_np=prefilling_np,
        max_seq_len_np=None,
        has_prefill=bool(prefilling_np.any()),
        prefill_runs_as_decode_np=(
            np.asarray(runs_as_decode, dtype=np.bool_)
            if runs_as_decode is not None
            else None
        ),
        decode_graph_eligible=decode_graph_eligible,
    )


def test_plan_disables_device_for_decode_only_batch():
    batch = _batch([1, 1, 1], [False] * 3, decode_graph_eligible=True)
    plan = ForwardPlan.from_batch(batch)

    assert plan.prefill_tokens == 0
    assert plan.decode_tokens == 3
    assert not plan.allow_device


def test_plan_allows_device_for_pure_prefill_batch():
    plan = ForwardPlan.from_batch(_batch([8, 4], [True, True]))

    assert plan.prefill_tokens == 12
    assert plan.decode_tokens == 0
    assert plan.allow_device


def test_plan_disables_device_for_mixed_batch():
    plan = ForwardPlan.from_batch(_batch([2, 1], [True, False]))

    assert plan.prefill_tokens == 2
    assert plan.decode_tokens == 1
    assert not plan.allow_device


def test_plan_counts_one_token_extensions_as_decode():
    plan = ForwardPlan.from_batch(
        _batch([1, 5], [True, True], runs_as_decode=[True, False])
    )

    assert plan.prefill_tokens == 5
    assert plan.decode_tokens == 1
    assert not plan.allow_device


def test_plan_disables_device_when_prefill_rows_run_as_decode():
    plan = ForwardPlan.from_batch(
        _batch([1, 1], [True, True], runs_as_decode=[True, True])
    )

    assert plan.prefill_tokens == 0
    assert plan.decode_tokens == 2
    assert not plan.allow_device
