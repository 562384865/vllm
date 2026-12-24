# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import time
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm.envs as envs
from vllm.compilation.wrapper import compile_model_with_stock_torch
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode
from vllm.distributed.parallel_state import get_pp_group
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.model_loader.utils import log_layer_backends
from vllm.model_executor.models.interfaces import requires_raw_input_tokens
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.pacc.plan import ForwardPlan, use_forward_plan
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.mem_utils import DeviceMemoryProfiler, format_gib
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.outputs import ECConnectorOutput, ModelRunnerOutput
from vllm.v1.watermarking import create_watermarker
from vllm.v1.worker.cpu.attn_utils import (
    FastPrefillHelper,
    build_slot_mappings_by_layer,
    get_kv_cache_layer_configs,
    init_attn_backend,
    init_kv_cache,
)
from vllm.v1.worker.cpu.block_table import CPUBlockTables, _fast_decode_lib
from vllm.v1.worker.cpu.ec_connector import get_ec_connector
from vllm.v1.worker.cpu.encoder_cache import EncoderCache
from vllm.v1.worker.cpu.input_batch import (
    BatchReqState,
    InputBatch,
    InputBuffers,
    combine_sampled_and_draft_tokens,
    post_update,
    post_update_num_computed_tokens,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
)
from vllm.v1.worker.cpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.cpu.logprob import CPUPromptLogprobsWorker
from vllm.v1.worker.cpu.lora_utils import LoraState
from vllm.v1.worker.cpu.model_states import init_model_state
from vllm.v1.worker.cpu.pooling_runner import PoolingRunner
from vllm.v1.worker.cpu.pp_utils import PPHandler
from vllm.v1.worker.cpu.sampler import (
    CPUSampler,
    CPUWatermarkSampler,
    SamplerOutput,
)
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.cpu.structured_outputs import CPUStructuredOutputsWorker
from vllm.v1.worker.cpu.utils import CPUKVBlockZeroer, free_before_shutdown
from vllm.v1.worker.dp_utils import coordinate_batch_across_dp
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import (
    clear_layer_kv_caches,
    copy_kv_cache_blocks_inplace,
    get_uniform_decode_token_count,
    raise_if_nan_logits,
)

logger = init_logger(__name__)


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    hidden_states: torch.Tensor | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None


def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int], decode_query_len: int
) -> list[str]:
    key = lambda r: (
        (num := num_tokens_per_req[r]) != decode_query_len,
        num,
    )
    return sorted(num_tokens_per_req, key=key)


class StandaloneCPUModelRunner(LoRAModelRunnerMixin):
    """Standalone MRV2 implementation for CPUs without mature Triton support.

    It follows the GPU MRV2 architecture with a smaller feature set. Batch
    preparation, request bookkeeping, KV-cache metadata, and sampling use C++
    and PyTorch operations instead of Triton.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.jit_warmup_registry = JitWarmupRegistry(vllm_config)

        self.device = device
        self.model: torch.nn.Module
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # Lazily initialized in _init_kv_zero_meta() when the KV cache needs
        # zeroing (e.g. hybrid models with fp8 KV cache).
        self.kv_block_zeroer: CPUKVBlockZeroer | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        masked = self.model_config.masked_token_ids
        self.masked_token_ids = (
            torch.tensor(masked, dtype=torch.int64, device=self.device)
            if masked
            else None
        )
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank

        # PP broadcast/receive helper.
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
        self.uses_inputs_embeds = self.supports_mm_inputs
        self.encoder_cache: EncoderCache | None = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()
        self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)

        # General request states.
        self.req_states = CPURequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            vocab_size=self.vocab_size,
            device=self.device,
        )

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=device,
        )
        self.fast_prefill: FastPrefillHelper | None = None
        if self.use_pp:
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                device=device,
            )

        # Created in load_model() after the model state is available.
        self.sampler: CPUSampler | None = None
        self.prompt_logprobs_worker: CPUPromptLogprobsWorker | None = None
        self.structured_outputs_worker: CPUStructuredOutputsWorker | None = None

        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)

        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR
        self.execute_model_state: ExecuteModelState | None = None
        self._single_decode_req_state = None
        self._decode_expanded_local_pos = None
        self._decode_cu_num_logits = None
        self._decode_cu_num_logits_np = None
        self._greedy_lm_head = None

        set_offloader(create_offloader(self.vllm_config.offload_config))

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: torch.nn.Module | None = None,
        **kwargs,
    ) -> None:
        time_before_load = time.perf_counter()
        if model is None and load_dummy_weights:
            self.load_config.load_format = "dummy"

        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info_once("Loading model from scratch...")

            # Capture warmup providers selected while constructing the model.
            with self.jit_warmup_registry.activate():
                self.model = model or model_loader.load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.vllm_config.model_config,
                )
            log_layer_backends(self.model, self.vllm_config.model_config)
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )
        time_after_load = time.perf_counter()

        self.model_memory_usage = m.consumed_memory
        logger.info(
            "Model loading took %s GiB memory and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )
        self.decode_query_len = self.model_state.num_new_sampled_tokens_per_step
        if self.decode_query_len != 1:
            raise NotImplementedError(
                "CPU Model Runner V2 without Triton supports one sampled "
                "token per decode step."
            )

        if self.is_last_pp_rank and not self.is_pooling_model:
            sampler_kwargs: dict[str, Any] = {
                "vllm_config": self.vllm_config,
                "max_num_reqs": self.max_num_reqs,
                "vocab_size": self.vocab_size,
                "device": self.device,
                "req_states": self.req_states,
                "logprobs_mode": self.model_config.logprobs_mode,
                "use_fp64_gumbel": self.model_config.use_fp64_gumbel,
                "enable_trace_replay": self.model_config.enable_trace_replay,
                "return_sampling_mask": self.model_config.return_sampling_mask,
            }
            if self.vllm_config.watermark_config is None:
                self.sampler = CPUSampler(**sampler_kwargs)
            else:
                wm_config = self.vllm_config.watermark_config
                watermarker = create_watermarker(wm_config)
                self.sampler = CPUWatermarkSampler(
                    watermarker,
                    deduplicate_contexts=wm_config.deduplicate_contexts,
                    deduplicate_contexts_max_history=(
                        wm_config.deduplicate_contexts_max_history
                    ),
                    **sampler_kwargs,
                )
            self.prompt_logprobs_worker = CPUPromptLogprobsWorker(
                self.max_num_reqs,
                self.device,
                logprobs_mode=self.model_config.logprobs_mode,
            )
            self.structured_outputs_worker = CPUStructuredOutputsWorker(
                max_num_logits=self.max_num_reqs * self.decode_query_len,
                vocab_size=self.vocab_size,
                device=self.device,
                mask_stride=self.decode_query_len,
            )

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)

        if not self.is_first_pp_rank:
            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                batch_size=self.max_num_tokens,
                dtype=self.model_config.dtype,
                device=self.device,
            )

        get_offloader().post_init()

        if self.is_last_pp_rank and not self.is_pooling_model:
            from vllm.v1.worker.cpu.greedy_lm_head import maybe_create_greedy_lm_head

            self._greedy_lm_head = maybe_create_greedy_lm_head(self)

        if self.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
            compile_model_with_stock_torch(self.model, self.vllm_config)

    @property
    def dp_size(self) -> int:
        return self.parallel_config.data_parallel_size

    @property
    def dp_rank(self) -> int:
        return self.parallel_config.data_parallel_rank

    def get_model(self) -> torch.nn.Module:
        return self.model

    def get_draft_model(self) -> torch.nn.Module | None:
        return None

    def on_target_weights_replaced(self) -> None:
        """Called by the worker after a weight transfer; nothing derives from them."""

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload weights in place."""
        vllm_config = self.vllm_config
        model = self.get_model()
        reload_weights(
            vllm_config, model, weights_iterator, weights_path, is_checkpoint_format
        )
        self.reset_encoder_cache()
        self.reset_mm_cache()

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        encoder_runner = getattr(self.model_state, "encoder_runner", None)
        return encoder_runner.get_encoder_timing_stats() if encoder_runner else {}

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return get_kv_cache_layer_configs(self.vllm_config)

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            block_table_max_model_len = max(
                block_table_max_model_len,
                self.scheduler_config.max_num_encoder_input_tokens,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        block_sizes = []
        max_num_blocks_per_group = []
        slot_mapping_enabled = []
        sliding_window_reach = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            block_sizes.append(kv_cache_group.block_size)
            slot_mapping_enabled.append(kv_cache_group.uses_slot_mapping)
            sliding_window_reach.append(kv_cache_group.sliding_window_reach)
            max_num_blocks_per_group.append(
                kv_cache_group.block_table_width(
                    self.vllm_config, block_table_max_model_len
                )
            )

        with self.jit_warmup_registry.activate():
            self.attn_groups, self.kernel_block_sizes = init_attn_backend(
                self.kv_cache_config,
                self.vllm_config,
                self.device,
            )

        self.block_tables = CPUBlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            slot_mapping_enabled=slot_mapping_enabled,
            sliding_window_reach=sliding_window_reach,
        )
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
        )
        if self.cache_config.kv_sharing_fast_prefill:
            self.fast_prefill = FastPrefillHelper()

        with self.jit_warmup_registry.activate():
            kv_caches_dict = init_kv_cache(
                self.compilation_config.static_forward_context,
                self.kv_cache_config,
                self.device,
                self.kernel_block_sizes,
                self.vllm_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
                attn_groups=(group for groups in self.attn_groups for group in groups),
            )
        self.kv_caches = [
            cache for cache in kv_caches_dict.values() if cache.device == self.device
        ]
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
        if is_profiling:
            self.kv_connector = NO_OP_KV_CONNECTOR
        else:
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)

    def _init_kv_zero_meta(self) -> None:
        self.kv_block_zeroer = CPUKVBlockZeroer(
            self.device,
            attn_groups_iter=(group for groups in self.attn_groups for group in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    @torch.inference_mode()
    def _dummy_run(
        self,
        num_tokens: int,
        *,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        is_profile: bool = False,
        randomize_inputs: bool = False,
        num_active_loras: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )

        # Create a dummy scheduler output.
        num_reqs = min(num_tokens, self.max_num_reqs)
        if uniform_decode:
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0

        assert num_tokens <= self.max_num_tokens, (
            f"Dummy run with {num_tokens} tokens exceeds max_num_batched_tokens "
            f"({self.max_num_tokens})"
        )

        # Distribute the remainder evenly so no dummy request exceeds
        # ceil(num_tokens / num_reqs) <= max_model_len tokens.
        num_tokens_per_request = [
            num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs)
            for i in range(num_reqs)
        ]

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        if num_active_loras is None:
            num_active_loras = (
                self.lora_config.max_loras if self.lora_config is not None else 0
            )
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens=np.array(num_tokens_per_request, dtype=np.int32),
            num_sampled_tokens=None,
            remove_lora=True,
            num_active_loras=num_active_loras,
        ):
            # Execute the model.
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
                randomize_inputs=randomize_inputs,
            )
        self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        self.execute_model_state = None

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        input_batch = InputBatch.make_dummy(num_reqs, num_reqs, self.input_buffers)
        assert self.sampler is not None
        self.sampler(logits, input_batch)

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    @torch.inference_mode()
    def profile_run(self, randomize_inputs: bool = False) -> None:
        if self.supports_mm_inputs and self.is_first_pp_rank:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                mm_budget = MultiModalBudget(
                    self.vllm_config, self.mm_registry, enable_cache=False
                )
                dummy_mm_inputs = mm_budget.get_dummy_encoder_profile_inputs()
                self.model_state.encoder_runner.profile_encoder_cache(
                    dummy_mm_inputs, mm_budget
                )

        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens,
            skip_attn=True,
            is_profile=True,
            randomize_inputs=randomize_inputs,
        )

        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                assert hidden_states is not None
                self._dummy_pooler_run(hidden_states)

        del hidden_states, sample_hidden_states
        self.reset_encoder_cache()
        gc.collect()

    def warming_up_model(self) -> None:
        logger.info("Warming up model for the compilation...")
        self.profile_run()
        logger.info("Warming up done.")

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        if self.pooling_runner is not None:
            self.pooling_runner.clear()
        self.ec_connector.reset()

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        if self.pooling_runner is not None:
            self.pooling_runner.release_late_interaction_query_cache(query_keys)

    def _remove_request(self, req_id: str) -> bool:
        self.model_state.remove_request(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        if self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        if self.pooling_runner is not None:
            # Preempted docs keep their query-use reservation until rescheduled.
            self.pooling_runner.on_requests_finished(finished_req_ids)
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        # Sorted so every TP rank frees request slots in the same order.
        # Features like batch-sharded sampling derive rank request ownership
        # from the slot index.
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(self) -> None:
        if self.pp_handler is not None:
            outputs = self.pp_handler.get_prev_sampled_outputs()
            if outputs is not None:
                self.postprocess_sampled(**outputs)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id

            # Streaming input update: request already exists from a prior
            # chunk. Remove old state so it can be cleanly re-added below
            # with the updated prompt_token_ids and mm_features.
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )
            req_index = self.req_states.req_id_to_index[req_id]

            if self.pooling_runner is not None:
                assert new_req_data.pooling_params is not None
                self.pooling_runner.add_request(
                    req_id,
                    req_index,
                    new_req_data.pooling_params,
                    new_req_data.prompt_token_ids,
                )

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            self.model_state.add_request(req_index, new_req_data)
            self.block_tables.append_block_ids(
                req_index, new_req_data.block_ids, overwrite=True
            )
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(req_index, new_req_data.sampling_params)
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, new_req_data.sampling_params
                )

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        if (
            len(reqs.req_ids) == 1
            and reqs.new_block_ids[0] is None
            and not scheduler_output.new_block_ids_to_zero
            and not scheduler_output.kv_cache_block_copies
        ):
            req_id = reqs.req_ids[0]
            req_index = self.req_states.req_id_to_index.get(req_id)
            if req_index is not None:
                num_computed_tokens_np[req_index] = reqs.num_computed_tokens[0]
                if (
                    self.req_states.num_computed_prefill_tokens[req_index]
                    >= self.req_states.prefill_len_np[req_index]
                ):
                    return
                np.minimum(
                    self.req_states.num_computed_tokens_np,
                    self.req_states.prefill_len_np,
                    out=self.req_states.num_computed_prefill_tokens,
                )
                return
        for req_id, num_computed_tokens, req_new_block_ids in zip(
            reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            if req_new_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )

        # Update CPU num_computed_prefill_tokens.
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len_np,
            out=self.req_states.num_computed_prefill_tokens,
        )

        # Zero memory for freshly allocated cache blocks to prevent stale
        # NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)

        # Apply copy-on-write block copies for partial prefix-cache hits, after
        # zeroing new blocks and before the forward pass reads them.
        if scheduler_output.kv_cache_block_copies:
            copy_kv_cache_blocks_inplace(
                self.kv_caches,
                self.kv_cache_config.num_blocks,
                scheduler_output.kv_cache_block_copies,
            )

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple[BatchReqState | None, int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())

        if not dummy_run and num_reqs == 1 and num_toks == 1:
            req_id = next(iter(num_tokens_per_req))
            req_index = self.req_states.req_id_to_index[req_id]
            prefill_len = int(self.req_states.prefill_len_np[req_index])
            computed_prefill = int(
                self.req_states.num_computed_prefill_tokens[req_index]
            )
            if computed_prefill >= prefill_len:
                cache_key = (req_id, req_index, prefill_len, computed_prefill)
                cached = self._single_decode_req_state
                if cached is not None and cached[0] == cache_key:
                    return cached[1], 1
                state = BatchReqState(
                    req_ids=[req_id],
                    num_scheduled_tokens=np.array([1], dtype=np.int32),
                    num_tokens=1,
                    idx_mapping_np=np.array([req_index], dtype=np.intp),
                    prefill_len_np=np.array([prefill_len], dtype=np.int32),
                    num_computed_prefill_tokens_np=np.array(
                        [computed_prefill], dtype=np.int32
                    ),
                    is_prefilling_np=np.array([False], dtype=bool),
                    has_prefill=False,
                    prefill_runs_as_decode_np=None,
                    decode_graph_eligible=True,
                    max_seq_len_np=None,
                )
                self._single_decode_req_state = (cache_key, state)
                return state, 1

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, decode_graph_eligible=True
            )

        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(num_tokens_per_req, self.decode_query_len)

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len_np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
        max_seq_len_np = None
        if self.use_pp and has_prefill:
            # consumed by the PP `compute_need_sampled_mask` for batches with prefill.
            max_seq_len_np = self.req_states.max_seq_len[idx_mapping_np]

        prefill_runs_as_decode_np = None
        decode_graph_eligible = not has_prefill
        if has_prefill:
            # One new prompt token over existing context runs as a decode.
            num_new_tokens = num_scheduled_tokens
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
            decode_graph_eligible = bool(
                (prefill_runs_as_decode_np | ~is_prefilling_np).all()
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
    ) -> InputBatch:
        if getattr(self, "_single_decode_prewritten", False):
            cached_batch = getattr(self, "_single_decode_input_batch", None)
            if cached_batch is not None and cached_batch[0] is batch_req_state:
                cached_input = cached_batch[1]
                self._single_decode_prewritten = False
                cached_input.has_structured_output_reqs = (
                    scheduler_output.has_structured_output_requests
                )
                if envs.VLLM_MOE_SKIP_PADDING:
                    cached_input.is_padding.fill_(False)
                return cached_input
            self._single_decode_prewritten = False
        num_tokens = batch_req_state.num_tokens
        assert num_tokens > 0
        req_ids = batch_req_state.req_ids
        num_reqs = len(req_ids)

        if (
            num_reqs == 1
            and num_tokens == 1
            and not batch_req_state.has_prefill
            and self.fast_prefill is None
            and self.model_config.rswa_window is None
        ):
            cached_batch = getattr(self, "_single_decode_input_batch", None)
            if cached_batch is not None and cached_batch[0] is batch_req_state:
                cached_input = cached_batch[1]
                if getattr(self, "_single_decode_prewritten", False):
                    self._single_decode_prewritten = False
                    cached_input.has_structured_output_reqs = (
                        scheduler_output.has_structured_output_requests
                    )
                    if envs.VLLM_MOE_SKIP_PADDING:
                        cached_input.is_padding.fill_(False)
                    return cached_input
                run_cache = self._single_decode_run_cache
                (
                    _,
                    qsl_np,
                    positions_np,
                    seq_lens_np,
                    input_ids_np,
                    last_np,
                    computed_np,
                    _,
                ) = run_cache
                req_state_idx = int(cached_input.idx_mapping_np[0])
                position = int(computed_np[req_state_idx])
                qsl_np[0] = 0
                qsl_np[1] = 1
                positions_np[0] = position
                seq_lens_np[0] = position + 1
                input_ids_np[0] = int(last_np[req_state_idx, 0])
                cached_input.num_computed_tokens_np[0] = position
                cached_input.has_structured_output_reqs = (
                    scheduler_output.has_structured_output_requests
                )
                if envs.VLLM_MOE_SKIP_PADDING:
                    cached_input.is_padding.fill_(False)
                return cached_input

        is_padding = self.input_buffers.is_padding[:num_tokens]
        if envs.VLLM_MOE_SKIP_PADDING:
            is_padding.fill_(False)

        num_scheduled_tokens = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_cache = getattr(self, "_decode_idx_tensor_cache", None)
        if idx_cache is not None and idx_cache[0] is idx_mapping_np:
            idx_mapping = idx_cache[1]
        else:
            idx_mapping = torch.from_numpy(idx_mapping_np)
            self._decode_idx_tensor_cache = (idx_mapping_np, idx_mapping)
        expanded_idx_mapping = idx_mapping
        position = None
        single_decode = (
            num_reqs == 1 and num_tokens == 1 and not batch_req_state.has_prefill
        )
        if single_decode:
            if self._decode_cu_num_logits is None:
                self._decode_expanded_local_pos = torch.zeros(
                    1, dtype=torch.int32, device=self.device
                )
                self._decode_cu_num_logits = torch.arange(
                    2, dtype=torch.int32, device=self.device
                )
                self._decode_cu_num_logits_np = self._decode_cu_num_logits.numpy()
            expanded_local_pos = self._decode_expanded_local_pos
            cu_num_logits = self._decode_cu_num_logits
            cu_num_logits_np = self._decode_cu_num_logits_np
        else:
            expanded_local_pos = torch.zeros(
                num_reqs, dtype=torch.int32, device=self.device
            )
            cu_num_logits = torch.arange(
                num_reqs + 1, dtype=torch.int32, device=self.device
            )
            cu_num_logits_np = cu_num_logits.numpy()

        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        query_start_loc_np = query_start_loc.numpy()
        if single_decode:
            run_cache = getattr(self, "_single_decode_run_cache", None)
            if run_cache is None or run_cache[0] is not self.input_buffers:
                run_cache = (
                    self.input_buffers,
                    query_start_loc_np,
                    self.input_buffers.positions.numpy(),
                    self.input_buffers.seq_lens.numpy(),
                    self.input_buffers.input_ids.numpy(),
                    self.req_states.last_sampled_tokens.numpy(),
                    self.req_states.num_computed_tokens_np,
                    torch.zeros(1, dtype=torch.int64, device=self.device),
                )
                self._single_decode_run_cache = run_cache
                self._single_decode_prewrite_ready = True
            _, qsl_np, positions_np, seq_lens_np, input_ids_np, last_np,                 computed_np, logits_indices = run_cache
            qsl_np[0] = 0
            qsl_np[1] = 1
            req_state_idx = int(idx_mapping_np[0])
            position = int(computed_np[req_state_idx])
            positions_np[0] = position
            seq_lens_np[0] = position + 1
            input_ids_np[0] = int(last_np[req_state_idx, 0])
            logits_indices = run_cache[7]
            seq_lens = self.input_buffers.seq_lens[:1]
            fast_prefill = None
        else:
            query_start_loc_np[0] = 0
            np.cumsum(num_scheduled_tokens, out=query_start_loc_np[1:])

            if batch_req_state.has_prefill:
                prepare_prefill_inputs(
                    self.input_buffers.input_ids,
                    self.req_states.next_prefill_tokens,
                    idx_mapping,
                    query_start_loc,
                    self.req_states.all_token_ids,
                    self.req_states.prefill_len,
                    self.req_states.num_computed_tokens,
                )

            prepare_pos_seq_lens(
                idx_mapping,
                query_start_loc,
                self.req_states.num_computed_tokens,
                self.input_buffers.positions,
                self.input_buffers.seq_lens,
            )
            seq_lens = self.input_buffers.seq_lens[:num_reqs]
            logits_indices = combine_sampled_and_draft_tokens(
                self.input_buffers.input_ids,
                idx_mapping,
                self.req_states.last_sampled_tokens,
                query_start_loc,
                seq_lens,
                self.req_states.prefill_len,
                self.req_states.last_sampled_tokens[:, :0],
                cu_num_logits,
                num_reqs,
                self.model_state.num_new_sampled_tokens_per_step,
            )

            fast_prefill = None
            if self.fast_prefill is not None:
                fast_prefill = self.fast_prefill.prepare(
                    logits_indices,
                    cu_num_logits_np,
                    batch_req_state.has_prefill,
                )

        if (
            single_decode
            and position is not None
            and self.fast_prefill is None
            and self.model_config.rswa_window is None
        ):
            cached_batch = getattr(self, "_single_decode_input_batch", None)
            if cached_batch is not None and cached_batch[0] is batch_req_state:
                cached_input = cached_batch[1]
                cached_input.num_computed_tokens_np[0] = position
                cached_input.has_structured_output_reqs = (
                    scheduler_output.has_structured_output_requests
                )
                return cached_input

        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        prompt_lens = None
        if self.model_config.rswa_window is not None:
            prompt_lens = self.req_states.prompt_len[idx_mapping]

        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=(
                batch_req_state.num_computed_prefill_tokens_np
            ),
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens],
            positions=self.input_buffers.positions[:num_tokens],
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=(
                scheduler_output.has_structured_output_requests
            ),
            prompt_lens=prompt_lens,
            fast_prefill=fast_prefill,
        )
        if (
            single_decode
            and position is not None
            and self.fast_prefill is None
            and self.model_config.rswa_window is None
        ):
            self._single_decode_input_batch = (batch_req_state, input_batch)
            self._fast_sample_mode = False
            self._fast_greedy_sample_batch = None
            self._fast_execute_active = False
        return input_batch

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        cached_batch = getattr(self, "_single_decode_input_batch", None)
        if (
            cached_batch is not None
            and cached_batch[1] is input_batch
            and input_batch.num_tokens_after_padding == 1
            and not self.vllm_config.cache_config.enable_prefix_caching
        ):
            run_cache = getattr(self, "_single_decode_run_cache", None)
            req_state_idx = int(input_batch.idx_mapping_np[0])
            if run_cache is not None:
                position = int(run_cache[2][0])
                fast = self.block_tables.fast_decode_gather_slots(
                    req_state_idx=req_state_idx,
                    position=position,
                )
            else:
                fast = self.block_tables.fast_decode_gather_slots(
                    input_batch.idx_mapping,
                    input_batch.positions,
                )
            if fast is not None:
                return fast
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=self.req_states.num_computed_tokens,
        )
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch, valid_state_slots: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_tables = self.block_tables.get_dummy_block_tables(input_batch.num_reqs)
        if valid_state_slots:
            state_slots = torch.arange(
                1, input_batch.num_reqs + 1, dtype=torch.int32, device=self.device
            )
            for block_table in block_tables:
                block_table[:, 0].copy_(state_slots)
        slot_mappings = self.block_tables.get_dummy_slot_mappings(
            input_batch.num_tokens
        )
        return block_tables, slot_mappings

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        greedy = getattr(self, "_greedy_lm_head", None)
        if greedy is not None:
            fast = greedy.try_sample(self, hidden_states, input_batch, grammar_output)
            if fast is not None:
                return fast
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        logits = self.model.compute_logits(sample_hidden_states)

        if self.masked_token_ids is not None:
            logits.index_fill_(-1, self.masked_token_ids, float("-inf"))

        if grammar_output is not None and logits.shape[0] > 0:
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )

        assert self.sampler is not None
        sampler_output = self.sampler(logits, input_batch)
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        output_bin_counts = None
        if self.is_last_pp_rank:
            assert self.sampler is not None
            output_bin_counts = self.sampler.penalties_state.output_bin_counts

        post_update(
            idx_mapping,
            self.req_states.num_computed_tokens,
            self.req_states.last_sampled_tokens,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            self.req_states.all_token_ids,
            self.req_states.total_len,
        )

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens,
            input_batch.query_start_loc,
        )

    def _merge_ec_connector_no_forward(
        self, scheduler_output: SchedulerOutput, output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        return ModelRunnerOutput.with_ec_conn_output(
            output,
            self.ec_connector.no_forward(scheduler_output).ec_connector_output,
        )

    def _execute_single_decode_fast(self, scheduler_output):
        cached_batch = self._single_decode_input_batch
        input_batch = cached_batch[1]
        self._single_decode_prewritten = False
        input_batch.has_structured_output_reqs = False
        run_cache = self._single_decode_run_cache
        req_state_idx = int(input_batch.idx_mapping_np[0])
        position = int(run_cache[2][0])
        fast_blocks = self.block_tables.fast_decode_gather_slots(
            req_state_idx=req_state_idx,
            position=position,
        )
        if fast_blocks is None:
            return None
        block_tables, slot_mappings = fast_blocks
        model_state = self.model_state
        if getattr(model_state, "prefix_caching", False):
            model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens,
            )
        attn_metadata = model_state.prepare_attn(
            input_batch,
            block_tables,
            slot_mappings,
            self.attn_groups,
            self.kv_cache_config,
        )
        slot_mappings_by_layer = self._slot_maps_by_layer_cache[1]
        model_inputs = self._model_inputs_cache[1]
        batch_descriptor = self._batch_descriptor_cache[1]
        forward_plan = self._forward_plan_cache[1]
        pacc_step = (
            use_forward_plan(forward_plan) if envs.VLLM_PACC else nullcontext()
        )
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=input_batch.num_tokens_after_padding,
            num_tokens_across_dp=None,
            batch_descriptor=batch_descriptor,
            slot_mapping=slot_mappings_by_layer,
            skip_compiled=False,
            is_padding=input_batch.is_padding,
        ), pacc_step:
            self.kv_connector.pre_forward(scheduler_output, input_batch)
            model_output = self.model(**model_inputs)
        self.kv_connector.finish_forward()
        assert self.is_last_pp_rank
        assert isinstance(model_output, torch.Tensor)
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            hidden_states=model_output,
            finished_req_ids=scheduler_output.finished_req_ids,
            ec_connector_output=None,
        )
        return None

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if (
            not dummy_run
            and self.parallel_config.world_size == 1
            and not self.use_pp
            and not self.uses_inputs_embeds
            and not self.is_encoder_decoder
            and getattr(self, "_fast_execute_active", False)
            and getattr(scheduler_output, "_fast_decode", False)
            and scheduler_output.total_num_scheduled_tokens == 1
            and len(scheduler_output.num_scheduled_tokens) == 1
            and self.execute_model_state is None
            and not scheduler_output.scheduled_new_reqs
            and not scheduler_output.finished_req_ids
            and not scheduler_output.preempted_req_ids
            and getattr(self, "_model_inputs_cache", None) is not None
            and self._model_inputs_cache[0] is self._single_decode_input_batch[1]
            and getattr(self, "_slot_maps_by_layer_cache", None) is not None
            and getattr(self, "_batch_descriptor_cache", None) is not None
            and getattr(self, "_forward_plan_cache", None) is not None
            and self._forward_plan_cache[0] is self._single_decode_input_batch[1]
        ):
            fast_out = self._execute_single_decode_fast(scheduler_output)
            if fast_out is None and self.execute_model_state is not None:
                return None
        if not dummy_run:
            self._fast_execute_active = False
            if self.pp_handler is not None:
                self.update_pp_decode_requests()
            if scheduler_output.finished_req_ids or scheduler_output.preempted_req_ids:
                self.finish_requests(scheduler_output)
            if self.encoder_cache is not None:
                self.free_states(scheduler_output)
            if scheduler_output.scheduled_new_reqs:
                self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            if self.encoder_cache is not None:
                # add_requests initializes RoPE positions from CPU metadata first.
                for req_id, updates in scheduler_output.encoder_input_updates.items():
                    self.encoder_cache.update_encoder_inputs(req_id, updates)

            if scheduler_output.total_num_scheduled_tokens == 0:
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )

        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_tokens = scheduler_output.total_num_scheduled_tokens
        if self.parallel_config.world_size == 1:
            num_tokens_across_dp = None
        else:
            _, num_tokens_across_dp, _ = coordinate_batch_across_dp(
                num_tokens_unpadded=num_tokens,
                num_tokens_padded=num_tokens,
                allow_microbatching=False,
                parallel_config=self.parallel_config,
                cudagraph_mode=0,
            )
        num_active_loras = 0
        if dummy_run:
            input_batch = InputBatch.make_dummy(
                num_reqs,
                num_tokens,
                self.input_buffers,
                is_padding=not is_profile,
            )
            if randomize_inputs:
                input_batch.input_ids.random_(0, self.vocab_size)
            if skip_attn_for_dummy_run:
                block_tables = None
                slot_mappings = None
            else:
                block_tables, slot_mappings = self.prepare_dummy_attn(
                    input_batch, valid_dummy_state_slots
                )
            if self.lora_config is not None:
                num_active_loras = self.lora_config.max_loras
        else:
            batch_req_state, _ = self.gather_batch_req_state(
                scheduler_output, dummy_run=False
            )
            assert batch_req_state is not None
            input_batch = self.prepare_inputs(scheduler_output, batch_req_state)
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens,
            )

            if self.lora_config:
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                    np.diff(input_batch.cu_num_logits_np),
                )
                num_active_loras = len(lora_inputs[2])
                self._set_active_loras(*lora_inputs)

        attn_metadata = None
        slot_mappings_by_layer = None
        if not (dummy_run and skip_attn_for_dummy_run):
            assert block_tables is not None and slot_mappings is not None
            slot_cache = getattr(self, "_slot_maps_by_layer_cache", None)
            if slot_cache is not None and slot_cache[0] is slot_mappings:
                slot_mappings_by_layer = slot_cache[1]
            else:
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
                self._slot_maps_by_layer_cache = (
                    slot_mappings,
                    slot_mappings_by_layer,
                )
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                block_tables,
                slot_mappings,
                self.attn_groups,
                self.kv_cache_config,
            )

        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if self.uses_inputs_embeds and self.is_first_pp_rank:
            if dummy_run:
                inputs_embeds = self.model_state.dummy_inputs_embeds(
                    input_batch.num_tokens_after_padding
                )
            else:
                scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )
            if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
                input_ids = None

        rope_state = self.model_state.rope_state
        if (
            inputs_embeds is None
            and self.is_first_pp_rank
            and not self.uses_inputs_embeds
            and (
                rope_state is None
                or getattr(self, "_mrope_positions_prewritten", False)
            )
        ):
            model_inputs_cache = getattr(self, "_model_inputs_cache", None)
            if model_inputs_cache is not None and model_inputs_cache[0] is input_batch:
                model_inputs = model_inputs_cache[1]
            else:
                model_inputs = {
                    "input_ids": input_ids,
                    "positions": input_batch.positions,
                    "inputs_embeds": None,
                    "intermediate_tensors": None,
                    **self.model_state.prepare_inputs(input_batch, self.req_states),
                }
                self._model_inputs_cache = (input_batch, model_inputs)
        else:
            model_inputs = {
                "input_ids": input_ids,
                "positions": input_batch.positions,
                "inputs_embeds": inputs_embeds,
                "intermediate_tensors": None,
                **self.model_state.prepare_inputs(input_batch, self.req_states),
            }
        if not self.is_first_pp_rank:
            if not requires_raw_input_tokens(self.model):
                model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            assert intermediate_tensors is not None
            assert self.intermediate_tensors is not None
            n = input_batch.num_tokens_after_padding
            new_tensors = {
                k: v[:n]
                if dummy_run
                else v[:n].copy_(intermediate_tensors.tensors[k][:n])
                for k, v in self.intermediate_tensors.tensors.items()
            }
            model_inputs["intermediate_tensors"] = IntermediateTensors(new_tensors)
            del intermediate_tensors

        skip_compiled = bool(
            self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs
        )
        descriptor_key = (
            input_batch.num_tokens_after_padding,
            num_active_loras,
        )
        descriptor_cache = getattr(self, "_batch_descriptor_cache", None)
        if descriptor_cache is not None and descriptor_cache[0] == descriptor_key:
            batch_descriptor = descriptor_cache[1]
        else:
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                num_active_loras=num_active_loras,
            )
            self._batch_descriptor_cache = (descriptor_key, batch_descriptor)
        if envs.VLLM_PACC and not dummy_run:
            plan_cache = getattr(self, "_forward_plan_cache", None)
            if plan_cache is not None and plan_cache[0] is input_batch:
                forward_plan = plan_cache[1]
            else:
                forward_plan = ForwardPlan.from_batch(input_batch)
                self._forward_plan_cache = (input_batch, forward_plan)
            pacc_step = use_forward_plan(forward_plan)
        else:
            pacc_step = nullcontext()
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=input_batch.num_tokens_after_padding,
            num_tokens_across_dp=num_tokens_across_dp,
            batch_descriptor=batch_descriptor,
            slot_mapping=slot_mappings_by_layer,
            skip_compiled=skip_compiled,
            is_padding=input_batch.is_padding,
        ), pacc_step:
            self.kv_connector.pre_forward(scheduler_output, input_batch)
            model_output = self.model(**model_inputs)
        self.kv_connector.finish_forward()

        if self.is_last_pp_rank:
            assert isinstance(model_output, torch.Tensor)
            hidden_states = model_output
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            output_intermediate_tensors = model_output

        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            hidden_states=hidden_states,
            finished_req_ids=scheduler_output.finished_req_ids,
            ec_connector_output=ec_connector_output,
        )

        return output_intermediate_tensors

    def _sample_single_greedy_fast(self, model_state):
        self._mrope_positions_prewritten = False
        input_batch = model_state.input_batch
        winners = self._greedy_lm_head.try_winner(
            self, model_state.hidden_states, input_batch, None
        )
        if winners is None:
            self._fast_sample_mode = False
            self._mrope_positions_prewritten = False
            return None
        self.execute_model_state = None
        sampled_token_ids = winners.tolist()
        token_id = sampled_token_ids[0][0]
        kv_connector_output = self.kv_connector.post_forward(
            model_state.finished_req_ids
        )
        fast_cache = getattr(self, "_sample_fast_cache", None)
        if fast_cache is not None and fast_cache[0] is input_batch:
            fn = fast_cache[1]
            base_ptrs = fast_cache[2]
            mrope = fast_cache[3]
            cached_ptr = fast_cache[4]
            cached_req = fast_cache[5]
        else:
            state_cache = self._decode_state_c
            fn, base_ptrs, _, _, _, mrope, cached_ref, cached_ptr, cached_req = state_cache
            if cached_ref is not input_batch:
                cached_ref = input_batch
                cached_ptr = int(
                    self._single_decode_input_batch[1].num_computed_tokens_np.ctypes.data
                )
                cached_req = int(input_batch.idx_mapping_np[0])
                state_cache[6] = cached_ref
                state_cache[7] = cached_ptr
                state_cache[8] = cached_req
            self._sample_fast_cache = (
                input_batch,
                fn,
                base_ptrs,
                mrope,
                cached_ptr,
                cached_req,
            )
        fn(
            base_ptrs[0],
            base_ptrs[1],
            base_ptrs[2],
            base_ptrs[3],
            base_ptrs[4],
            base_ptrs[5],
            base_ptrs[6],
            base_ptrs[7],
            base_ptrs[8],
            base_ptrs[9],
            cached_ptr,
            mrope[0],
            mrope[1],
            mrope[2],
            mrope[3],
            mrope[4],
            cached_req,
            token_id,
        )
        self._single_decode_prewritten = True
        self._mrope_positions_prewritten = mrope[0] != 0
        self._fast_execute_active = True
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=sampled_token_ids,
            prompt_logprobs_dict={},
            prompt_token_id_logprobs_dict={},
        )
        model_runner_output.kv_connector_output = kv_connector_output
        model_runner_output.ec_connector_output = model_state.ec_connector_output
        return model_runner_output

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | None:
        if self.execute_model_state is None:
            return None
        self._fast_execute_active = False
        if getattr(self, "_fast_sample_mode", False):
            fast_output = self._sample_single_greedy_fast(self.execute_model_state)
            if fast_output is not None:
                return fast_output
        self._mrope_positions_prewritten = False
        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        if not self.is_last_pp_rank:
            assert self.pp_handler is not None
            self.pp_handler.receive(input_batch)
            self.postprocess_num_computed_tokens(input_batch)

            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        assert hidden_states is not None
        greedy = getattr(self, "_greedy_lm_head", None)
        fast_sample_batch = getattr(self, "_fast_greedy_sample_batch", None)
        if (
            greedy is not None
            and grammar_output is None
            and self.pp_handler is None
            and (
                fast_sample_batch is input_batch
                or (
                    input_batch.num_reqs == 1
                    and input_batch.num_tokens == 1
                    and not input_batch.has_prefill
                    and not self.prompt_logprobs_worker.in_progress_prompt_logprobs
                    and not self.prompt_logprobs_worker.token_id_scores
                )
            )
        ):
            winners = greedy.try_winner(
                self, hidden_states, input_batch, grammar_output
            )
            if winners is not None:
                self._fast_greedy_sample_batch = input_batch
                sampled_token_ids = winners.tolist()
                kv_connector_output = self.kv_connector.post_forward(
                    finished_req_ids
                )
                if self.sampler.penalties_state.output_bin_counts is None:
                    state = self.req_states
                    run_cache = getattr(self, "_single_decode_run_cache", None)
                    cached_batch = getattr(self, "_single_decode_input_batch", None)
                    lib = _fast_decode_lib()
                    if (
                        lib is not None
                        and hasattr(lib, "decode_state_step")
                        and run_cache is not None
                        and cached_batch is not None
                        and cached_batch[1] is input_batch
                        and getattr(self, "_single_decode_prewrite_ready", False)
                    ):
                        token_id = sampled_token_ids[0][0]
                        req_state_idx = int(input_batch.idx_mapping_np[0])
                        (
                            _,
                            qsl_np,
                            positions_np,
                            seq_lens_np,
                            input_ids_np,
                            _,
                            computed_np,
                            _,
                        ) = run_cache
                        state_cache = getattr(self, "_decode_state_c",
                                              None)
                        if state_cache is None:
                            import ctypes

                            total_np = state.total_len.numpy()
                            all_ids_np = state.all_token_ids.numpy()
                            last_np = state.last_sampled_tokens.numpy()
                            ptrs = (
                                int(total_np.ctypes.data),
                                int(all_ids_np.ctypes.data),
                                int(all_ids_np.strides[0] // 4),
                                int(last_np.ctypes.data),
                                int(last_np.strides[0] // 8),
                                int(computed_np.ctypes.data),
                                int(qsl_np.ctypes.data),
                                int(positions_np.ctypes.data),
                                int(seq_lens_np.ctypes.data),
                                int(input_ids_np.ctypes.data),
                            )
                            rope_state = getattr(self.model_state, "rope_state", None)
                            if rope_state is not None:
                                mrope = (
                                    int(rope_state.positions.data_ptr()),
                                    int(rope_state.prefill_delta.data_ptr()),
                                    int(rope_state.num_dims),
                                    int(rope_state.positions.stride(0)),
                                    int(rope_state.positions.stride(1)),
                                )
                            else:
                                mrope = (0, 0, 0, 0, 0)
                            state_cache = [
                                lib.decode_state_step,
                                ptrs,
                                total_np,
                                all_ids_np,
                                last_np,
                                mrope,
                                input_batch,
                                int(cached_batch[1].num_computed_tokens_np.ctypes.data),
                                req_state_idx,
                            ]
                            self._decode_state_c = state_cache
                            lib.decode_state_step.argtypes = [
                                ctypes.c_longlong
                            ] * 18
                        fn, base_ptrs, _, _, _, mrope, cached_ref, cached_ptr, cached_req = state_cache
                        if cached_ref is not input_batch:
                            cached_ref = input_batch
                            cached_ptr = int(
                                cached_batch[1].num_computed_tokens_np.ctypes.data
                            )
                            cached_req = req_state_idx
                            state_cache[6] = cached_ref
                            state_cache[7] = cached_ptr
                            state_cache[8] = cached_req
                        fn(
                            base_ptrs[0],
                            base_ptrs[1],
                            base_ptrs[2],
                            base_ptrs[3],
                            base_ptrs[4],
                            base_ptrs[5],
                            base_ptrs[6],
                            base_ptrs[7],
                            base_ptrs[8],
                            base_ptrs[9],
                            cached_ptr,
                            mrope[0],
                            mrope[1],
                            mrope[2],
                            mrope[3],
                            mrope[4],
                            cached_req,
                            token_id,
                        )
                        self._single_decode_prewritten = True
                        self._mrope_positions_prewritten = mrope[0] != 0
                        self._fast_execute_active = True
                        self._fast_sample_mode = True
                        self._fast_greedy_sample_batch = input_batch
                    else:
                        post_cache = getattr(self, "_single_post_cache", None)
                        if post_cache is None:
                            post_cache = (
                                state.total_len.numpy(),
                                state.all_token_ids.numpy(),
                                state.last_sampled_tokens.numpy(),
                                state.num_computed_tokens.numpy(),
                                run_cache,
                            )
                            self._single_post_cache = post_cache
                        total_np, all_ids_np, last_np, computed_np, run_cache = post_cache
                        req_state_idx = int(input_batch.idx_mapping_np[0])
                        if req_state_idx >= 0:
                            token_id = int(winners.numpy()[0, 0])
                            total_len = int(total_np[req_state_idx])
                            last_np[req_state_idx, 0] = token_id
                            total_np[req_state_idx] = total_len + 1
                            all_ids_np[req_state_idx, total_len] = token_id
                            computed_np[req_state_idx] += 1
                            if (
                                run_cache is not None
                                and cached_batch is not None
                                and cached_batch[1] is input_batch
                            ):
                                (
                                    _,
                                    qsl_np,
                                    positions_np,
                                    seq_lens_np,
                                    input_ids_np,
                                    _,
                                    computed_np2,
                                    _,
                                ) = run_cache
                                next_position = int(computed_np2[req_state_idx])
                                qsl_np[0] = 0
                                qsl_np[1] = 1
                                positions_np[0] = next_position
                                seq_lens_np[0] = next_position + 1
                                input_ids_np[0] = token_id
                                cached_input = cached_batch[1]
                                cached_input.num_computed_tokens_np[0] = next_position
                                self._single_decode_prewritten = True
                else:
                    counts = getattr(greedy, "_count_tensors", None)
                    if counts is None:
                        num_sampled = torch.ones(1, dtype=torch.int32)
                        num_rejected = torch.zeros(1, dtype=torch.int32)
                        counts = (num_sampled, num_rejected)
                        greedy._count_tensors = counts
                    else:
                        num_sampled, num_rejected = counts
                    self.postprocess_sampled(
                        input_batch.idx_mapping,
                        winners,
                        num_sampled,
                        num_rejected,
                        input_batch.query_start_loc,
                    )
                model_runner_output = ModelRunnerOutput(
                    req_ids=input_batch.req_ids,
                    sampled_token_ids=sampled_token_ids,
                    prompt_logprobs_dict={},
                    prompt_token_id_logprobs_dict={},
                )
                model_runner_output.kv_connector_output = kv_connector_output
                model_runner_output.ec_connector_output = ec_connector_output
                return model_runner_output
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )

        if self.pp_handler is not None:
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )

        assert self.prompt_logprobs_worker is not None
        if self.prompt_logprobs_worker.in_progress_prompt_logprobs:
            prompt_logprobs_dict = (
                self.prompt_logprobs_worker.compute_prompt_logprobs(
                    self.model.compute_logits,
                    hidden_states,
                    input_batch,
                    self.req_states.all_token_ids,
                    self.req_states.num_computed_tokens,
                    self.req_states.prompt_len_np,
                )
            )
        else:
            prompt_logprobs_dict = {}
        if self.prompt_logprobs_worker.token_id_scores:
            prompt_token_id_logprobs_dict = (
                self.prompt_logprobs_worker.compute_prompt_token_id_logprobs(
                    self.model.compute_logits,
                    hidden_states,
                    input_batch,
                    self.req_states.prompt_len_np,
                )
            )
        else:
            prompt_token_id_logprobs_dict = {}

        sampled_token_ids = sampler_output.sampled_token_ids.tolist()
        num_sampled_list = num_sampled.tolist()
        for token_ids, num_tokens in zip(
            sampled_token_ids, num_sampled_list, strict=True
        ):
            del token_ids[num_tokens:]

        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=sampled_token_ids,
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
        )
        if sampler_output.logprobs_tensors is not None:
            model_runner_output.logprobs = sampler_output.logprobs_tensors.tolists()
        if sampler_output.sampling_mask_tensors is not None:
            model_runner_output.sampling_masks = (
                sampler_output.sampling_mask_tensors.tolists(num_sampled.numpy())
            )
        if sampler_output.num_nans is not None:
            model_runner_output.num_nans_in_logits = dict(
                zip(
                    input_batch.req_ids,
                    sampler_output.num_nans.tolist(),
                    strict=True,
                )
            )

        model_runner_output.kv_connector_output = self.kv_connector.post_forward(
            finished_req_ids
        )

        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )

        model_runner_output.ec_connector_output = ec_connector_output
        if (
            envs.VLLM_RAISE_ON_LOGIT_NANS
            and model_runner_output.num_nans_in_logits is not None
        ):
            raise_if_nan_logits(model_runner_output.num_nans_in_logits)
        return model_runner_output

    @torch.inference_mode()
    def pool(self) -> ModelRunnerOutput | None:
        if self.execute_model_state is None:
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        assert hidden_states is not None
        assert self.pooling_runner is not None
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        outputs = (
            pooler_output.unbind()
            if isinstance(pooler_output, torch.Tensor)
            else pooler_output
        )
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            pooler_output=[
                None if output is None or not is_finished else output
                for output, is_finished in zip(outputs, finished_mask, strict=True)
            ],
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
        )
        self.postprocess_num_computed_tokens(input_batch)
        return model_runner_output

    def shutdown(self) -> None:
        """Release CPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        set_offloader(None)
        self.fast_prefill = None
        if self.pooling_runner is not None:
            self.pooling_runner.clear()
        self.pooling_runner = None
        self.kv_block_zeroer = None
        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        # Detach the layer-level KV/state cache tensors before dropping the
        # model; the model object can outlive this runner.
        if hasattr(self, "model"):
            clear_layer_kv_caches(self.model.modules())
            del self.model

        gc.collect()
        logger.debug("Cleaned up model weights, KV caches, and workspace")
