# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import compute_mm_prefix_ranges
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.cpu.attn_utils import build_attn_metadata
from vllm.v1.worker.cpu.encoder_cache import EncoderCache
from vllm.v1.worker.cpu.input_batch import InputBatch
from vllm.v1.worker.cpu.mm_pruning import maybe_create_mm_pruner
from vllm.v1.worker.cpu.model_states.interface import (
    ModelSpecificAttnMetadata,
    ModelState,
)
from vllm.v1.worker.cpu.rope import get_rope_state
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.utils import AttentionGroup


class DefaultModelState(ModelState):
    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)

        self.rope_state = get_rope_state(
            self.model_config,
            model,
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            max_model_len=self.max_model_len,
            device=self.device,
        )
        self.mm_pruner = maybe_create_mm_pruner(
            self.model_config, model, self.rope_state, encoder_cache
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        if self.rope_state is not None:
            # `prompt_embeds` is a passthrough modality with no grid info, but
            # M-RoPE assumes per-feature grids. Filter it out.
            mm_features = [
                f for f in new_req_data.mm_features if f.modality != "prompt_embeds"
            ]
            self.rope_state.init_prefill_positions(
                req_index,
                self.model,
                new_req_data.prefill_token_ids,
                mm_features=mm_features,
            )

    def dummy_inputs_embeds(self, num_tokens: int) -> torch.Tensor:
        """Pre-allocated inputs_embeds buffer for dummy runs (contents unused)."""
        return self.encoder_runner.inputs_embeds[:num_tokens]

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: CPURequestState,
    ) -> torch.Tensor | None:
        if not scheduled_encoder_inputs and self.encoder_cache is not None:
            mm_features = self.encoder_cache.mm_features
            if not any(mm_features.get(rid) for rid in input_batch.req_ids):
                return None
        # Use unpadded input_ids to match is_mm_embed size (num_tokens).
        input_ids_unpadded = input_batch.input_ids[: input_batch.num_tokens]

        self.execute_mm_encoder(scheduled_encoder_inputs)

        mm_embeds, is_mm_embed = super().gather_mm_embeddings(input_batch)
        if self.mm_pruner is not None and mm_embeds:
            # EVS: recompute mrope positions for pruned media.
            mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)

        inputs_embeds = self.encoder_runner.get_inputs_embeds(
            input_ids_unpadded, mm_embeds, is_mm_embed
        )
        return inputs_embeds[: input_batch.num_tokens_after_padding]

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: CPURequestState
    ) -> dict[str, torch.Tensor | None]:
        if self.rope_state is None:
            return {}  # Common case (1D positions).

        self.rope_state.prepare_positions(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            req_states.prefill_len,
            req_states.num_computed_tokens,
        )
        positions = self.rope_state.get_positions(input_batch.num_tokens_after_padding)
        return {"positions": positions}

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = {}
        if self.supports_mm_inputs:
            model_inputs["inputs_embeds"] = self.dummy_inputs_embeds(num_tokens)
        if self.rope_state is not None:
            model_inputs["positions"] = self.rope_state.get_positions(num_tokens)
        return model_inputs

    def prepare_attn(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        fast = getattr(self, "_single_decode_fast", None)
        if (
            fast is not None
            and input_batch is fast[0]
            and block_tables is fast[1]
            and slot_mappings is fast[2]
        ):
            attn_metadata = fast[3]
            max_seq_len = int(fast[5][0])
            for common, attn_group, layer_names, previous in fast[4]:
                common.max_seq_len = max_seq_len
                metadata = attn_group.build_metadata(common)
                if metadata is not previous:
                    for layer_name in layer_names:
                        attn_metadata[layer_name] = metadata
            return attn_metadata
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
        if (
            num_reqs == 1
            and num_tokens == 1
            and not input_batch.has_prefill
            and model_specific_attn_metadata is None
            and input_batch.fast_prefill is None
            and not (
                self.supports_mm_inputs
                and self.encoder_cache is not None
                and self.model_config.is_mm_prefix_lm
            )
        ):
            return self._prepare_single_decode_attn(
                input_batch,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                input_batch.query_start_loc[:2],
                input_batch.seq_lens,
                int(input_batch.seq_lens_cpu_upper_bound.numpy()[0]),
            )
        query_start_loc = input_batch.query_start_loc[: num_reqs + 1]
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

        req_doc_ranges: dict[int, list[tuple[int, int]]] | None = None
        if (
            self.supports_mm_inputs
            and self.encoder_cache is not None
            and self.model_config.is_mm_prefix_lm
        ):
            mm_features = self.encoder_cache.mm_features
            hf_text_config = self.model_config.hf_text_config
            req_doc_ranges = compute_mm_prefix_ranges(
                [mm_features.get(req_id, ()) for req_id in input_batch.req_ids],
                sliding_window=self.model_config.get_sliding_window(),
                clamp_sliding_window=getattr(
                    self.model, "mm_prefix_clamp_sliding_window", False
                )
                or getattr(hf_text_config, "mm_prefix_clamp_sliding_window", False),
                span_pad=getattr(self.model, "mm_prefix_span_leading_pad_modulus", 0),
            )

        if (
            num_reqs == 1
            and num_tokens == 1
            and not input_batch.has_prefill
            and model_specific_attn_metadata is None
            and req_doc_ranges is None
            and input_batch.fast_prefill is None
        ):
            return self._prepare_single_decode_attn(
                input_batch,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                query_start_loc,
                seq_lens_cpu_upper_bound,
                max_seq_len,
            )

        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc=query_start_loc,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            positions=input_batch.positions,
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np),
            mm_req_doc_ranges=req_doc_ranges,
            rswa_prefix_lens=input_batch.prompt_lens,
            req_idx=input_batch.idx_mapping_np,
            fast_prefill=input_batch.fast_prefill,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        return attn_metadata

    def _prepare_single_decode_attn(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int,
    ) -> dict[str, Any]:
        positions = input_batch.positions
        req_idx = input_batch.idx_mapping_np
        is_prefilling = getattr(self, "_single_decode_is_prefilling", None)
        if is_prefilling is None:
            is_prefilling = torch.zeros(1, dtype=torch.bool)
            self._single_decode_is_prefilling = is_prefilling
        plan = getattr(self, "_single_decode_plan", None)
        if plan is None:
            num_groups = len(kv_cache_config.kv_cache_groups)
            plan = []
            for i in range(num_groups):
                if not attn_groups[i]:
                    continue
                entries = []
                for attn_group in attn_groups[i]:
                    builder = attn_group.get_metadata_builder()
                    reuse_key = None
                    if builder.supports_update_block_table and isinstance(
                        attn_group.kv_cache_spec, MambaSpec
                    ):
                        reuse_key = (attn_group.kv_cache_spec, type(builder))
                    entries.append(
                        (attn_group, builder, reuse_key, attn_group.layer_names)
                    )
                plan.append((i, entries))
            self._single_decode_plan = plan
            self._single_decode_common = [None] * num_groups
        commons = self._single_decode_common
        last = getattr(self, "_single_decode_last", None)
        if (
            last is not None
            and last[0] is input_batch
            and last[1] is block_tables
            and last[2] is slot_mappings
        ):
            attn_metadata = last[3]
            cached_metadata: dict[tuple[object, type], Any] = {}
            for i, entries in plan:
                common = commons[i][1]
                common.max_seq_len = max_seq_len
                for attn_group, builder, reuse_key, layer_names in entries:
                    if reuse_key is not None and reuse_key in cached_metadata:
                        metadata = builder.update_block_table(
                            cached_metadata[reuse_key],
                            block_tables[i],
                            slot_mappings[i],
                        )
                    else:
                        metadata = attn_group.build_metadata(common)
                    if reuse_key is not None and reuse_key not in cached_metadata:
                        cached_metadata[reuse_key] = metadata
                    if layer_names and attn_metadata.get(layer_names[0]) is not metadata:
                        for layer_name in layer_names:
                            attn_metadata[layer_name] = metadata
            return attn_metadata
        attn_metadata: dict[str, Any] = {}
        cached_metadata: dict[tuple[object, type], Any] = {}
        qsl_ptr = query_start_loc.data_ptr()
        qsl_stride = query_start_loc.stride()
        seq_ptr = seq_lens.data_ptr()
        seq_stride = seq_lens.stride()
        pos_ptr = positions.data_ptr()
        pos_stride = positions.stride()
        req_id = id(req_idx)
        for i, entries in plan:
            block_table = block_tables[i]
            slot_mapping = slot_mappings[i]
            key = (
                qsl_ptr,
                qsl_stride,
                seq_ptr,
                seq_stride,
                block_table.data_ptr(),
                block_table.shape,
                block_table.stride(),
                slot_mapping.data_ptr(),
                slot_mapping.shape,
                slot_mapping.stride(),
                pos_ptr,
                pos_stride,
                req_id,
            )
            cached_common = commons[i]
            if cached_common is not None and cached_common[0] == key:
                common = cached_common[1]
                common.max_seq_len = max_seq_len
            else:
                common = CommonAttentionMetadata(
                    query_start_loc=query_start_loc,
                    query_start_loc_cpu=query_start_loc,
                    seq_lens=seq_lens,
                    seq_lens_cpu_upper_bound=seq_lens,
                    max_seq_len=max_seq_len,
                    num_reqs=1,
                    num_actual_tokens=1,
                    max_query_len=1,
                    block_table_tensor=block_table,
                    slot_mapping=slot_mapping,
                    causal=True,
                    positions=positions,
                    is_prefilling=is_prefilling,
                    rswa_prefix_lens=input_batch.prompt_lens,
                    req_idx=req_idx,
                )
                commons[i] = (key, common)
            for attn_group, builder, reuse_key, layer_names in entries:
                if reuse_key is not None and reuse_key in cached_metadata:
                    metadata = builder.update_block_table(
                        cached_metadata[reuse_key], block_table, slot_mapping
                    )
                else:
                    metadata = attn_group.build_metadata(common)
                if reuse_key is not None and reuse_key not in cached_metadata:
                    cached_metadata[reuse_key] = metadata
                for layer_name in layer_names:
                    attn_metadata[layer_name] = metadata
        refresh = []
        for i, entries in plan:
            for attn_group, builder, reuse_key, layer_names in entries:
                if not hasattr(builder, "_single_decode_cache"):
                    refresh.append(
                        (
                            commons[i][1],
                            attn_group,
                            layer_names,
                            attn_metadata[layer_names[0]],
                        )
                    )
        self._single_decode_fast = (
            input_batch,
            block_tables,
            slot_mappings,
            attn_metadata,
            refresh,
            seq_lens.numpy(),
        )
        return attn_metadata
