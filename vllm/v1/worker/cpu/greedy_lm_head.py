# SPDX-License-Identifier: Apache-2.0
"""Exact-greedy bounded LM head for single-row Qwen3.6 BF16 decode.

Ported from build-system/third_party/vllm-dev rvv_lm_head_greedy.py / .c.
The packed layouts are lossy Q6/Q8 approximations accompanied by per-row norm
bounds and exact BF16 candidate re-scoring. The selected token is guaranteed
to match an exact BF16 greedy projection when the bound check succeeds; any
unsupported request or failed bound falls back to the original lossless path.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
_LIB_PATH = Path(__file__).with_name("liblmheadgreedy.so")
_lib = None


def _load_lib():
    global _lib
    if _lib is not None:
        return _lib
    if not _LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        for name in (
            "rvv_prepare_lm_head_greedy6_bf16",
            "rvv_prepare_lm_head_greedy_bf16",
        ):
            fn = getattr(lib, name)
            fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long]
            fn.restype = ctypes.c_int
        for name in ("rvv_lm_head_greedy6_bf16", "rvv_lm_head_greedy_bf16"):
            fn = getattr(lib, name)
            fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_long] * 2
            fn.restype = ctypes.c_int
        _lib = lib
        return lib
    except Exception as exc:  # pragma: no cover - optional optimization
        logger.warning("RVV greedy LM head disabled: %s", exc)
        return None


class GreedyLmHead:
    def __init__(self, weight: torch.Tensor):
        self.lib = _load_lib()
        if self.lib is None:
            raise RuntimeError("missing greedy LM head library")
        if (
            weight.dtype != torch.bfloat16
            or weight.device.type != "cpu"
            or not weight.is_contiguous()
            or weight.dim() != 2
        ):
            raise ValueError("unsupported LM head weight layout")
        n, k = weight.shape
        if k != 2048 or n <= 0 or n % 16 != 0:
            raise ValueError("unsupported LM head shape")
        self.weight = weight
        self.n = int(n)
        self.k = int(k)
        self.upper = torch.empty((1, n), dtype=torch.bfloat16)
        self.winners = torch.empty((1, 1), dtype=torch.int64)
        self.compact = self._prepare(
            "rvv_prepare_lm_head_greedy6_bf16", "rvv_lm_head_greedy6_bf16",
            n * k * 3 // 4,
        )
        self.byte = None
        self.compact_hits = 0
        self.byte_hits = 0
        self.fallbacks = 0

    def _prepare(self, prep_name, select_name, size):
        packed = torch.empty(size, dtype=torch.uint8)
        bounds = torch.empty((self.n, 3), dtype=torch.float32)
        prep = getattr(self.lib, prep_name)
        select = getattr(self.lib, select_name)
        if not prep(
            self.weight.data_ptr(), packed.data_ptr(), bounds.data_ptr(), self.n
        ):
            return None
        return select, packed, bounds

    def _select(self, layout, values):
        if layout is None:
            return None
        select, packed, bounds = layout
        status = select(
            values.data_ptr(),
            self.weight.data_ptr(),
            packed.data_ptr(),
            bounds.data_ptr(),
            self.upper.data_ptr(),
            self.winners.data_ptr(),
            self.n,
            1,
        )
        if status != 1:
            return None
        return self.winners.view(1, 1)

    def try_winner(self, runner, hidden_states, input_batch, grammar_output):
        fast_batch = getattr(self, "_fast_input_batch", None)
        if (
            fast_batch is input_batch
            and grammar_output is None
            and hidden_states.shape == (1, self.k)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.device.type == "cpu"
        ):
            values = hidden_states.contiguous()
            winners = self._select(self.compact, values)
            if winners is None:
                if self.byte is None and os.environ.get(
                    "VLLM_EXPERIMENT_RVV_LM_HEAD_GREEDY_BYTE"
                ) != "0":
                    self.byte = self._prepare(
                        "rvv_prepare_lm_head_greedy_bf16",
                        "rvv_lm_head_greedy_bf16",
                        self.n * self.k,
                    )
                winners = self._select(self.byte, values)
                if winners is not None:
                    self.byte_hits += 1
            else:
                self.compact_hits += 1
            if winners is not None:
                return winners
            self.fallbacks += 1
            return None
        if grammar_output is not None or runner.masked_token_ids is not None:
            return None
        if (
            input_batch.num_reqs != 1
            or input_batch.num_tokens != 1
            or input_batch.has_prefill
            or input_batch.logits_indices.numel() != 1
        ):
            return None
        from vllm.v1.worker.cpu.sampler import CPUSampler, SamplerOutput

        sampler = runner.sampler
        if (
            type(sampler) is not CPUSampler
            or sampler.compute_nans
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
        ):
            return None
        idx = int(input_batch.idx_mapping_np[0])
        state = sampler.sampling_states
        if (
            sampler.needs_logits_processing[idx]
            or state.num_logprobs[idx] != -1
            or sampler.logprob_token_ids_state.num_token_ids_np[idx] != 0
            or state.temperature_np[idx] != 0.0
            or state.top_k_np[idx] != self.n
            or state.top_p_np[idx] != 1.0
            or state.min_p_np[idx] != 0.0
        ):
            return None
        if (
            hidden_states.dtype != torch.bfloat16
            or hidden_states.device.type != "cpu"
            or hidden_states.shape[0] != 1
            or hidden_states.shape[1] != self.k
        ):
            return None
        values = hidden_states.contiguous()
        winners = self._select(self.compact, values)
        if winners is not None:
            self.compact_hits += 1
        else:
            if self.byte is None and os.environ.get(
                "VLLM_EXPERIMENT_RVV_LM_HEAD_GREEDY_BYTE"
            ) != "0":
                self.byte = self._prepare(
                    "rvv_prepare_lm_head_greedy_bf16",
                    "rvv_lm_head_greedy_bf16",
                    self.n * self.k,
                )
            winners = self._select(self.byte, values)
            if winners is not None:
                self.byte_hits += 1
        if winners is None:
            self.fallbacks += 1
            return None
        self._fast_input_batch = input_batch
        return winners

    def try_sample(self, runner, hidden_states, input_batch, grammar_output):
        winners = self.try_winner(runner, hidden_states, input_batch, grammar_output)
        if winners is None:
            return None
        from vllm.v1.worker.cpu.sampler import SamplerOutput

        counts = getattr(self, "_count_tensors", None)
        if counts is None:
            num_sampled = torch.ones(1, dtype=torch.int32)
            num_rejected = torch.zeros(1, dtype=torch.int32)
            counts = (num_sampled, num_rejected)
            self._count_tensors = counts
        else:
            num_sampled, num_rejected = counts
        return (
            SamplerOutput(winners, None, None, num_sampled, num_rejected),
            num_sampled,
            num_rejected,
        )


def maybe_create_greedy_lm_head(runner):
    if os.environ.get("VLLM_EXPERIMENT_RVV_LM_HEAD_GREEDY", "1") == "0":
        return None
    try:
        model = getattr(runner.model, "language_model", runner.model)
        lm_head = model.lm_head
        weight = getattr(lm_head, "_riscv_linear_weight", None)
        if weight is None:
            weight = getattr(lm_head, "weight", None)
        if weight is None or weight.dim() != 2:
            return None
        greedy = GreedyLmHead(weight)
        logger.info(
            "RVV greedy LM head enabled: N=%d K=%d compact=%s",
            greedy.n, greedy.k, greedy.compact is not None,
        )
        return greedy
    except Exception as exc:
        logger.info("RVV greedy LM head unavailable: %s", exc)
        return None
