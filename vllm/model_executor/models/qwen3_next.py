# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3Next model."""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

import vllm.envs as envs
from vllm import ir
from transformers import Qwen3NextConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
)
from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter
from vllm.model_executor.layers.fused_moe.utils import (
    resolve_layer_fused_shared_expert,
)
from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import (
    GemmaRMSNorm as Qwen3NextRMSNorm,
)
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.config_utils import (
    get_quark_ocp_mx_group_size,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticTensorSym,
)
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP as Qwen3NextMLP
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.pacc.plan import get_forward_plan
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

from .interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
    spec_decode_needs_target_embed,
)

KVCache = tuple[torch.Tensor, torch.Tensor]


def _should_use_sequence_parallel(vllm_config: VllmConfig) -> bool:
    config = vllm_config.model_config.hf_text_config
    parallel_config = vllm_config.parallel_config
    return (
        parallel_config.use_sequence_parallel_moe
        and getattr(config, "num_experts", 0) > 0
        and not getattr(config, "mlp_only_layers", [])
        and getattr(config, "decoder_sparse_step", 1) == 1
    )


def _should_replicate_misaligned_shared_expert(
    intermediate_size: int,
    tp_size: int,
    group_size: int | None,
    enable_expert_parallel: bool,
    is_sequence_parallel: bool,
) -> bool:
    if intermediate_size <= 0 or group_size is None:
        return False

    partition_size, remainder = divmod(intermediate_size, tp_size)
    if remainder == 0 and partition_size % group_size == 0:
        return False

    if enable_expert_parallel or is_sequence_parallel:
        return True

    if remainder != 0:
        raise ValueError(
            f"Shared-expert intermediate size {intermediate_size} must be "
            f"divisible by tensor-parallel size {tp_size}."
        )

    raise ValueError(
        "The Quark OCP MX shared expert cannot be tensor-parallelized: "
        f"intermediate size {intermediate_size} with TP size {tp_size} "
        f"produces a partition of {partition_size}, which is not divisible by "
        f"the OCP MX group size {group_size}. Choose a compatible "
        "tensor-parallel size or enable expert parallelism."
    )


class Qwen3NextSparseMoeBlock(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config

        self.tp_size = get_tensor_model_parallel_world_size()

        self.ep_group = get_ep_group().device_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        self.num_experts_per_tok = config.num_experts_per_tok
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", True))

        # Resolve shared-expert fusion first (when enabled, TP alignment constraint no
        # longer applies)
        self.is_fused_shared_expert_enabled = False
        if config.shared_expert_intermediate_size > 0:
            self.is_fused_shared_expert_enabled = resolve_layer_fused_shared_expert(
                quant_config,
                prefix,
                shared_expert_name="shared_expert",
            )

        if self.is_fused_shared_expert_enabled:
            self.replicate_shared_expert = False
        else:
            shared_expert_group_size = get_quark_ocp_mx_group_size(
                quant_config,
                f"{prefix}.shared_expert.down_proj",
            )
            self.replicate_shared_expert = _should_replicate_misaligned_shared_expert(
                config.shared_expert_intermediate_size,
                self.tp_size,
                shared_expert_group_size,
                parallel_config.enable_expert_parallel,
                self.is_sequence_parallel,
            )
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        # Load balancing settings.
        eplb_config = vllm_config.parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        # INC/AutoRound decides per layer whether the routed gate is quantized
        # (Intel/Qwen3-Coder-Next-int4-AutoRound stores it as int4); other
        # formats keep the historical unquantized gate.
        gate_quant_config = (
            quant_config
            if quant_config is not None and quant_config.get_name() == "inc"
            else None
        )
        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            quant_config=gate_quant_config,
            prefix=f"{prefix}.gate",
        )

        self.shared_expert_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.shared_expert_gate",
        )

        if (
            self.is_fused_shared_expert_enabled
            or config.shared_expert_intermediate_size <= 0
        ):
            self.shared_expert = None
        else:
            self.shared_expert = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                is_sequence_parallel=self.is_sequence_parallel,
                disable_tp=self.replicate_shared_expert,
                prefix=f"{prefix}.shared_expert",
            )

        self.experts = FusedMoEFactory(
            shared_experts=(
                None if self.replicate_shared_expert else self.shared_expert
            ),
            gate=self.gate,
            num_experts=self.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            n_shared_experts=1 if self.shared_expert is None else None,
            reduce_results=reduce_results,
            fuse_shared_experts=self.is_fused_shared_expert_enabled,
            shared_expert_prefix=f"{prefix}.shared_expert",
            shared_expert_gate=self.shared_expert_gate
            if self.shared_expert is None
            else None,
        )

        self._cpu_ffn = current_platform.is_cpu()
        self._rvv_top8 = (
            getattr(torch.ops._C, "qwen_shared_routed_top8_single_token", None)
            if self._cpu_ffn
            else None
        )
        try_top8 = (
            getattr(torch.ops._C, "try_qwen_shared_routed_top8_single_token", None)
            if self._rvv_top8 is not None
            else None
        )
        self._rvv_top8_try = try_top8.default if try_top8 is not None else None

    def _try_ffn_single_token(self, hidden_states: torch.Tensor):
        if (
            not self._cpu_ffn
            or not envs.VLLM_CPU_FFN_SINGLE_TOKEN
            or hidden_states.shape[0] != 1
            or self.shared_expert is None
            or self.is_fused_shared_expert_enabled
            or self.tp_size != 1
            or self.ep_size != 1
        ):
            return None

        gate = self.gate
        shared = self.shared_expert
        layers = (gate, shared.gate_up_proj, shared.down_proj, self.shared_expert_gate)
        packed = tuple(getattr(layer, "_riscv_linear_weight", None) for layer in layers)
        gate_w, gu_w, down_w, sgate_w = packed
        routed_experts = getattr(self.experts, "routed_experts", None)
        router = getattr(self.experts, "router", None)
        w13 = getattr(routed_experts, "w13_weight", None)
        w2 = getattr(routed_experts, "w2_weight", None)
        if router is None or w13 is None or w2 is None:
            return None

        # CMA weights use the same CPU-readable format. Only allow them here
        # if the model step is Decode.
        plan = get_forward_plan()
        single_decode = (
            plan is not None and plan.prefill_tokens == 0 and plan.decode_tokens == 1
        )
        use_top8 = (
            self._rvv_top8 is not None
            and single_decode
            and type(router) is CPURouter
            and router.top_k == 8
            and router.renormalize
            and router.scoring_func == "softmax"
            and not router.use_grouped_topk
            and router.custom_routing_function is None
            and router.e_score_correction_bias is None
            and router.eplb_state is None
            and router.capture_fn is None
            and router._routing_replay_out is None
            and gate.out_dtype in (None, torch.bfloat16)
            and gate.bias is None
        )
        if (
            use_top8
            and self._rvv_top8_try is not None
            and gate_w is not None
            and gu_w is not None
            and down_w is not None
            and sgate_w is not None
            and torch.is_inference_mode_enabled()
            and not torch.compiler.is_compiling()
        ):
            out = self._rvv_top8_try(
                hidden_states, gate_w, gu_w, down_w, sgate_w, w13, w2
            )
            if out is not None:
                return out

        if (
            hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or any(
                w is None
                or w.device.type != "cpu"
                or w.dtype != torch.bfloat16
                or w.ndim not in (2, 3)
                or (w.ndim == 3 and w.size(-1) != 64)
                or not w.is_contiguous()
                for w in packed
            )
            or (
                not single_decode
                and any(
                    getattr(layer, "_riscv_linear_in_cma", False) for layer in layers
                )
            )
        ):
            return None
        if (
            use_top8
            and hidden_states.shape[1] == 2048
            and gate_w.shape == (4, 2048, 64)
            and w13.size(0) == 256
            and w2.size(0) == 256
        ):
            out = torch.empty_like(hidden_states)
            self._rvv_top8(hidden_states, gate_w, gu_w, down_w, sgate_w, w13, w2, out)
            return out

        logits, _ = self.gate(hidden_states)
        topk_weights, topk_ids = router.select_experts(
            hidden_states=hidden_states,
            router_logits=logits,
            topk_indices_dtype=torch.int32,
        )
        out = torch.empty((1, hidden_states.shape[1]),
                          dtype=hidden_states.dtype, device=hidden_states.device)
        torch.ops._C.qwen_shared_routed_single_token(
            hidden_states, gu_w, down_w, sgate_w, w13, w2,
            topk_weights, topk_ids, out)
        return out

    def _pacc_shared_state(self):
        cached = getattr(self, "_pacc_shared_cache", False)
        if cached is not False:
            return cached
        state = None
        shared = self.shared_expert
        router = getattr(self.experts, "router", None)
        if (
            shared is not None
            and not getattr(self, "replicate_shared_expert", False)
            and not getattr(self, "is_fused_shared_expert_enabled", False)
            and self.tp_size == 1
            and self.ep_size == 1
            and not self.is_sequence_parallel
            and type(router) is CPURouter
            and router.top_k == 8
            and router.renormalize
            and router.scoring_func == "softmax"
            and not router.use_grouped_topk
            and router.custom_routing_function is None
            and router.e_score_correction_bias is None
            and router.eplb_state is None
            and router.capture_fn is None
            and router._routing_replay_out is None
            and router.routed_scaling_factor == 1.0
        ):
            handle = None
            routed = getattr(self.experts, "routed_experts", None)
            if routed is not None:
                handle = getattr(routed, "_pacc_moe_handle", None)
            if handle is None:
                for module in self.experts.modules():
                    value = getattr(module, "_pacc_moe_handle", None)
                    if value is not None:
                        handle = value
                        break
            gu = getattr(shared.gate_up_proj, "_riscv_linear_weight", None)
            down = getattr(shared.down_proj, "_riscv_linear_weight", None)
            gate = getattr(
                self.shared_expert_gate, "_riscv_linear_orig_weight", None
            )
            if (
                handle is not None
                and int(handle) >= 0
                and gu is not None
                and down is not None
                and gate is not None
                and getattr(shared.gate_up_proj, "_riscv_linear_in_cma", False)
                and getattr(shared.down_proj, "_riscv_linear_in_cma", False)
                and getattr(shared, "expert_gate", None) is self.shared_expert_gate
                and gu.device.type == "cpu"
                and down.device.type == "cpu"
                and gate.device.type == "cpu"
                and gu.dtype == down.dtype == gate.dtype == torch.bfloat16
                and gu.is_contiguous()
                and down.is_contiguous()
                and gate.is_contiguous()
                and gu.numel() == 2 * 512 * 2048
                and down.numel() == 2048 * 512
                and gate.numel() == 2048
            ):
                state = (int(handle), gu, down, gate)
        self._pacc_shared_cache = state
        return state

    def _try_pacc_moe_shared(self, hidden_states: torch.Tensor):
        import os

        if os.getenv("VLLM_PACC_MOE_SHARED", "1") == "0":
            return None
        op = getattr(torch.ops._C, "pacc_moe_shared", None)
        if (
            not self._cpu_ffn
            or not envs.VLLM_PACC_MOE
            or op is None
            or torch.compiler.is_compiling()
            or not torch.is_inference_mode_enabled()
            or torch.is_grad_enabled()
            or hidden_states.dim() != 2
            or hidden_states.shape[1] != 2048
            or hidden_states.shape[0] < envs.VLLM_PACC_MOE_MIN_TOKENS
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
        ):
            return None
        plan = get_forward_plan()
        if plan is None or not plan.allow_device or plan.decode_tokens != 0:
            return None
        state = self._pacc_shared_state()
        if state is None:
            return None
        router = getattr(self.experts, "router", None)
        if router is None or self.gate.bias is not None:
            return None
        if getattr(self.gate, "out_dtype", None) not in (None, torch.bfloat16):
            return None
        logits, _ = self.gate(hidden_states)
        topk_weights, topk_ids = router.select_experts(
            hidden_states=hidden_states,
            router_logits=logits,
            topk_indices_dtype=torch.int32,
        )
        handle, gu, down, gate = state
        out = torch.empty_like(hidden_states)
        op(hidden_states, handle, topk_weights, topk_ids, gu, down, gate, out)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        # NOTE: hidden_states can have either 1D or 2D shape.
        orig_shape = hidden_states.shape
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if self.is_sequence_parallel and not already_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        ffn_out = self._try_ffn_single_token(hidden_states)
        if ffn_out is not None:
            return ffn_out.view(orig_shape)
        pacc_out = self._try_pacc_moe_shared(hidden_states)
        if pacc_out is not None:
            return pacc_out.view(orig_shape)

        replicated_shared_output = (
            self.shared_expert(hidden_states)
            if self.replicate_shared_expert and self.shared_expert is not None
            else None
        )
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=hidden_states
        )
        if replicated_shared_output is not None:
            final_hidden_states += replicated_shared_output

        if self.is_sequence_parallel and not already_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]

        return final_hidden_states.view(orig_shape)


class Qwen3NextAttention(nn.Module):
    def __init__(
        self,
        config: Qwen3NextConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        mrope_positions_factor: int = 4,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim or (self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.attn_output_gate = getattr(config, "attn_output_gate", True)

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=getattr(config, "qkv_bias", False),
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor,
        )

        # Late-interaction retrieval models (e.g. ColQwen3.5) run BIDIRECTIONAL
        # attention on the full_attention layers; they set config.is_causal=False
        # via a VerifyAndUpdateConfig handler. Generation models leave is_causal
        # unset (-> causal/DECODER), so this is a no-op for them. Mirrors qwen3.py.
        attn_type = (
            AttentionType.DECODER
            if getattr(config, "is_causal", True)
            else AttentionType.ENCODER_ONLY
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
        )

        self.q_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Fuse the gated split + QK-RMSNorm + (partial) NeoX RoPE + gate copy.
        mm_config = model_config.multimodal_config if model_config else None
        text_only = mm_config is None or mm_config.language_model_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.supports_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and supports_dtype
            and (text_only or supports_mrope)
        )
        self.use_fused_qk_norm_rope_gate = self.supports_fused_qk_norm_rope_gate and (
            current_platform.is_cuda() or current_platform.is_xpu()
        )

        self.use_rvv_decode_qkv = (
            current_platform.is_cpu()
            and hasattr(torch.ops._C, "riscv_qwen_decode_qkv_bf16")
            and self.attn_output_gate
            and type(self.rotary_emb) is MRotaryEmbedding
            and self.rotary_emb.is_neox_style
            and not self.rotary_emb.apply_rotary_emb.enable_fp32_compute
            and self.head_dim <= 512
            and self.head_dim % 8 == 0
        )
        rvv_project = (
            getattr(torch.ops._C, "try_riscv_qwen_project_decode_qkv_bf16", None)
            if self.use_rvv_decode_qkv
            and (self.num_heads, self.num_kv_heads, self.head_dim) == (16, 2, 256)
            else None
        )
        self._rvv_project_decode_qkv = (
            rvv_project.default if rvv_project is not None else None
        )
        # Qwen3.5 can enable the fused Triton gate after construction.
        self.use_fused_output_gate = False
        self.use_rvv_output_gate = current_platform.is_cpu() and hasattr(
            torch.ops._C, "riscv_sigmoid_gate_mul_bf16"
        )
        rvv_gate_project = (
            getattr(torch.ops._C, "try_riscv_sigmoid_gate_project_bf16", None)
            if self.use_rvv_output_gate
            and self.q_size == 4096
            and self.hidden_size == 2048
            else None
        )
        self._rvv_gate_project = (
            rvv_gate_project.default if rvv_gate_project is not None else None
        )

    def _can_use_rvv_decode_qkv(self, x: torch.Tensor, positions: torch.Tensor) -> bool:
        return (
            self.use_rvv_decode_qkv
            and x.shape[0] == 1
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and (plan := get_forward_plan()) is not None
            and plan.decode_tokens == 1
            and plan.prefill_tokens == 0
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and positions.dtype == torch.int64
            and positions.shape[-1] == 1
            and (
                positions.ndim == 1
                or (
                    positions.ndim == 2
                    and positions.size(0) == 3
                    and self.rotary_emb.mrope_section is not None
                )
            )
            and ir.ops.rms_norm.get_priority()[:1] == ["vllm_c"]
        )

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return post-norm, post-RoPE (q, k, v) and the pre-sigmoid gate.

        Dispatches between the fused Triton kernel and the eager
        split + QK-RMSNorm + RoPE path. `gate` is `None` when output
        gating is disabled.
        """
        if self._can_use_rvv_decode_qkv(qkv, positions):
            rope = self.rotary_emb
            return torch.ops._C.riscv_qwen_decode_qkv_bf16(
                qkv, positions, rope._match_cos_sin_cache_dtype(qkv),
                self.q_norm._gemma_weight(), self.k_norm._gemma_weight(),
                self.num_heads, self.num_kv_heads, self.q_norm.variance_epsilon,
                rope.mrope_section or [], rope.mrope_interleaved,
            )

        prefill_op = getattr(
            torch.ops._C, "riscv_qwen_prefill_qkv_bf16", None
        )
        if (
            prefill_op is not None
            and qkv.dim() == 2
            and qkv.size(0) > 1
            and qkv.dtype == torch.bfloat16
            and qkv.is_contiguous()
            and self.attn_output_gate
            and type(self.rotary_emb) is MRotaryEmbedding
            and self.rotary_emb.is_neox_style
            and not self.rotary_emb.apply_rotary_emb.enable_fp32_compute
            and (self.num_heads, self.num_kv_heads, self.head_dim) == (16, 2, 256)
            and getattr(self.rotary_emb, "mrope_section", None) is not None
            and torch.is_inference_mode_enabled()
            and not torch.compiler.is_compiling()
            and not self.use_fused_qk_norm_rope_gate
        ):
            rope = self.rotary_emb
            q, k, v, gate = prefill_op(
                qkv,
                positions,
                rope._match_cos_sin_cache_dtype(qkv),
                self.q_norm._gemma_weight(),
                self.k_norm._gemma_weight(),
                self.num_heads,
                self.num_kv_heads,
                self.q_norm.variance_epsilon,
                rope.mrope_section or [],
                rope.mrope_interleaved,
            )
            if q is not None:
                return q, k, v, gate

        if self.use_fused_qk_norm_rope_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            if positions.ndim == 2 and not getattr(
                self.rotary_emb, "mrope_section", None
            ):
                positions = positions[0]
            q, k, gate = fused_qk_rmsnorm_rope_gate(
                q_gate,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary_emb.cos_sin_cache,
                positions,
                self.q_norm.variance_epsilon,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rotary_emb.rotary_dim,
                norm_beta=1.0,
                mrope_section=(
                    getattr(self.rotary_emb, "mrope_section", None)
                    if positions.ndim == 2
                    else None
                ),
            )
            return q, k, v, gate

        if self.attn_output_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            orig_shape = q_gate.shape[:-1]
            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            gate = None

        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
            -1, self.num_heads * self.head_dim
        )
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
            -1, self.num_kv_heads * self.head_dim
        )
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, gate

    def _project_attention_inputs(
        self, hidden_states: torch.Tensor | QuantizedActivation, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        op = self._rvv_project_decode_qkv
        if (
            op is not None
            and isinstance(hidden_states, torch.Tensor)
            and self._can_use_rvv_decode_qkv(hidden_states, positions)
        ):
            linear = self.qkv_proj
            packed = getattr(linear, "_riscv_linear_weight", None)
            if (
                packed is not None
                and type(linear.quant_method) is UnquantizedLinearMethod
                and linear.tp_size == 1
                and linear.bias is None
            ):
                rope = self.rotary_emb
                q, k, v, gate = op(
                    hidden_states, packed, positions,
                    rope._match_cos_sin_cache_dtype(hidden_states),
                    self.q_norm._gemma_weight(), self.k_norm._gemma_weight(),
                    self.q_norm.variance_epsilon, rope.mrope_section or [],
                    rope.mrope_interleaved,
                )
                if q is not None:
                    return q, k, v, gate

        qkv, _ = self.qkv_proj(hidden_states)
        return self._project_qkv_gate(qkv, positions)

    def _project_attention_output(
        self, attn_output: torch.Tensor, gate: torch.Tensor | None
    ) -> torch.Tensor:
        fused_gate_op = getattr(torch.ops._C, "pacc_linear_gated_bf16", None)
        if (
            fused_gate_op is not None
            and gate is not None
            and attn_output.ndim == 2
            and gate.ndim == 3
            and attn_output.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and attn_output.is_contiguous()
            and gate.stride(2) == 1
            and attn_output.shape[0] >= 128
            and attn_output.shape[1] == gate.shape[1] * gate.shape[2]
            and torch.is_inference_mode_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
        ):
            linear = self.o_proj
            packed = getattr(linear, "_riscv_linear_weight", None)
            orig = getattr(linear, "_riscv_linear_orig_weight", None)
            if (
                packed is not None
                and packed.dim() == 3
                and orig is not None
                and orig.dim() == 2
                and orig.size(1) == attn_output.shape[1]
                and type(linear.quant_method) is UnquantizedLinearMethod
                and linear.bias is None
            ):
                n = int(orig.size(0))
                out = attn_output.new_empty((attn_output.shape[0], n))
                try:
                    if fused_gate_op(attn_output, gate, packed, n, out):
                        return out
                except Exception:
                    pass
        op = self._rvv_gate_project
        if (
            op is not None
            and gate is not None
            and not self.use_fused_output_gate
            and attn_output.ndim == 2
            and attn_output.shape[0] == 1
            and torch.is_inference_mode_enabled()
            and not torch.compiler.is_compiling()
            and (plan := get_forward_plan()) is not None
            and plan.decode_tokens == 1
            and plan.prefill_tokens == 0
        ):
            linear = self.o_proj
            packed = getattr(linear, "_riscv_linear_weight", None)
            if (
                packed is not None
                and type(linear.quant_method) is UnquantizedLinearMethod
                and linear.tp_size == 1
                and linear.bias is None
            ):
                output = op(attn_output, gate, packed)
                if output is not None:
                    return output

        if gate is not None:
            gate_3d_op = (
                getattr(torch.ops._C, "riscv_sigmoid_gate_mul_bf16_3d", None)
                if gate.ndim == 3
                else None
            )
            if not (self.use_fused_output_gate or self.use_rvv_output_gate):
                if gate.ndim == 3:
                    gate = gate.reshape(attn_output.shape)
                attn_output = attn_output * torch.sigmoid(gate)
            elif (
                self.use_fused_output_gate
                and get_input_quant_key(self.o_proj) == kFp8StaticTensorSym
            ):
                # Sigmoid gate, fused with o_proj's static FP8 input quant.
                if gate.ndim == 3:
                    gate = gate.reshape(attn_output.shape)
                scale = self.o_proj.input_scale
                attn_output = QuantizedActivation(
                    data=fused_sigmoid_gate_mul(attn_output, gate, scale),
                    scale=scale,
                    orig_dtype=attn_output.dtype,
                    orig_shape=attn_output.shape,
                    quant_key=kFp8StaticTensorSym,
                )
            elif (
                gate_3d_op is not None
                and attn_output.ndim == 2
                and attn_output.is_contiguous()
            ):
                attn_output = gate_3d_op(attn_output, gate)
            else:
                if gate.ndim == 3:
                    gate = gate.reshape(attn_output.shape)
                attn_output = fused_sigmoid_gate_mul(attn_output, gate)
        output, _ = self.o_proj(attn_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        q, k, v, gate = self._project_attention_inputs(hidden_states, positions)
        attn_output = self.attn(q, k, v)
        return self._project_attention_output(attn_output, gate)


class Qwen3NextDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()

        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)

        mlp_only_layers = (
            [] if not hasattr(config, "mlp_only_layers") else config.mlp_only_layers
        )
        is_moe_layer = (self.layer_idx not in mlp_only_layers) and (
            config.num_experts > 0
            and (self.layer_idx + 1) % config.decoder_sparse_step == 0
        )
        self.use_attn_reduce_scatter_for_moe = _should_use_sequence_parallel(
            vllm_config
        )

        if self.layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=True,
                reduce_results=not self.use_attn_reduce_scatter_for_moe,
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                reduce_results=not self.use_attn_reduce_scatter_for_moe,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        if is_moe_layer:
            self.mlp = Qwen3NextSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        self.input_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )
            self.ffn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: object,
    ):
        full_num_tokens = positions.shape[-1]

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.use_attn_reduce_scatter_for_moe:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
            hidden_states = hidden_states[:full_num_tokens]

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states=hidden_states)
        elif self.layer_type == "full_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype) + 1
                )

        if self.use_attn_reduce_scatter_for_moe:
            tp_world_size = get_tensor_model_parallel_world_size()
            # small trick using minus, eg. -17 % 8 = 7
            sp_pad = (-hidden_states.shape[0]) % tp_world_size
            # pad if not divisible by world size
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, sp_pad))
            hidden_states = tensor_model_parallel_reduce_scatter(hidden_states, 0)

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if self.use_attn_reduce_scatter_for_moe:
            hidden_states = self.mlp(
                hidden_states,
                already_sequence_parallel=True,
            )
        else:
            hidden_states = self.mlp(hidden_states)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, "
                    f"{len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype) + 1
                )

        return hidden_states, residual


@support_torch_compile
class Qwen3NextModel(nn.Module, EagleModelMixin):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            # weight_name: (param_name, shard_id)
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
            ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config: Qwen3NextConfig = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config

        eplb_config = parallel_config.eplb_config
        self.num_redundant_experts = eplb_config.num_redundant_experts

        self.config = config

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str):
            return Qwen3NextDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen3NextSparseMoeBlock,
            enable_eplb=parallel_config.enable_eplb,
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        if get_pp_group().is_last_rank:
            self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @property
    def use_sequence_parallel(self) -> bool:
        return self.layers[self.start_layer].use_attn_reduce_scatter_for_moe

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        full_num_tokens = positions.shape[-1]
        if self.use_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)
            if residual is not None:
                residual = sequence_parallel_chunk(residual)

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            if self.use_sequence_parallel:
                # PP transport expects full-token tensors replicated across TP ranks.
                packed = torch.cat([hidden_states, residual], dim=-1)
                packed = tensor_model_parallel_all_gather(packed, 0)[:full_num_tokens]
                hidden_states, residual = packed.chunk(2, dim=-1)
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if self.use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                hidden_states = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = hidden_states.split(
                    hidden_size, dim=-1
                )
            else:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0),
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class QwenNextMixtureOfExperts(MixtureOfExperts):
    model: Qwen3NextModel
    num_local_physical_experts: int

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3NextSparseMoeBlock):
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def set_moe_parameters(self):
        self.moe_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, Qwen3NextDecoderLayer) and isinstance(
                layer.mlp, Qwen3NextSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        if example_moe is None:
            raise RuntimeError("No Qwen3Next layer found in the model.layers.")

        # Set MoE hyperparameters
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts


class Qwen3NextForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsLoRA,
    SupportsPP,
    QwenNextMixtureOfExperts,
    IsHybrid,
    SupportsEagle3,
):
    # MTP weights are loaded by the draft model, not this one.
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"mtp.": None})

    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkvz"],
        "in_proj_ba": ["in_proj_ba"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        scheduler_config = vllm_config.scheduler_config
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = Qwen3NextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Set MoE hyperparameters
        self.set_moe_parameters()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
