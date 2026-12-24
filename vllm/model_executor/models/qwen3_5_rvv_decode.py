# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-token BF16 dispatch for Qwen3.5 MoE on RISC-V CPUs."""

from typing import TYPE_CHECKING

import torch

from vllm import envs, ir
from vllm.distributed.kv_transfer.kv_transfer_state import has_kv_transfer_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
    _rvv_gdn_decode_state,
    _rvv_gdn_output_weight,
)
from vllm.pacc.plan import get_forward_plan
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackendImpl,
    CPUAttentionMetadata,
)

if TYPE_CHECKING:
    from .qwen3_5 import Qwen3_5DecoderLayer


def bind_rvv_full_attention(layer):
    op = getattr(torch.ops._C, "try_rvv_qwen_decode_paged_attention", None)
    attention = layer.attn
    impl = attention.impl
    linear = layer.qkv_proj
    packed = getattr(linear, "_riscv_linear_weight", None)
    if (
        op is None
        or type(impl) is not CPUAttentionBackendImpl
        or impl.kv_cache_dtype != "auto"
        or impl.alibi_slopes is not None
        or impl.sinks is not None
        or impl.logits_soft_cap != 0.0
        or attention.kv_sharing_target_layer_name is not None
        or attention.kv_cache_update_bypass
        or attention.query_quant is not None
        or layer._rvv_project_decode_qkv is None
        or type(linear.quant_method) is not UnquantizedLinearMethod
        or linear.tp_size != 1
        or linear.bias is not None
        or packed is None
    ):
        return None

    def forward(hidden_states, positions):
        if (
            getattr(attention, "isa", None) != "rvv"
            or attention._forward_hooks
            or attention._forward_pre_hooks
            or attention.kv_cache_update_bypass
            or has_kv_transfer_group()
            or not layer._can_use_rvv_decode_qkv(hidden_states, positions)
        ):
            return None
        context = get_forward_context()
        metadata, slots = context.attn_metadata, context.slot_mapping
        if not isinstance(metadata, dict) or not isinstance(slots, dict):
            return None
        state = metadata.get(attention.layer_name)
        slot = slots.get(attention.layer_name)
        if (
            type(state) is not CPUAttentionMetadata
            or state.num_actual_tokens != 1
            or state.dynamic_causal is not None
            or state.scheduler_metadata is None
            or not state.causal
            or slot is None
        ):
            return None
        rope = layer.rotary_emb
        output, gate = op(
            hidden_states,
            packed,
            positions,
            rope._match_cos_sin_cache_dtype(hidden_states),
            layer.q_norm._gemma_weight(),
            layer.k_norm._gemma_weight(),
            layer.q_norm.variance_epsilon,
            rope.mrope_section or [],
            rope.mrope_interleaved,
            attention.kv_cache,
            slot,
            state.query_start_loc,
            state.seq_lens,
            state.block_table,
            state.scheduler_metadata,
            impl.scale,
            impl.sliding_window,
        )
        if output is None:
            return None
        return layer._project_attention_output(output, gate)

    return forward


def bind_rvv_layer_decode(layer: "Qwen3_5DecoderLayer", fuse_full_attention=True):
    input_norm, post_norm = layer.input_layernorm, layer.post_attention_layernorm
    if type(input_norm) is not GemmaRMSNorm or type(post_norm) is not GemmaRMSNorm:
        return None
    norm_op = input_norm._riscv_residual_norm
    if norm_op is None or post_norm._riscv_residual_norm is None:
        return None

    mlp = layer.mlp
    shared = mlp.shared_expert
    router = mlp.experts.router
    if (
        not mlp._cpu_ffn
        or mlp.tp_size != 1
        or mlp.ep_size != 1
        or mlp.is_sequence_parallel
        or mlp.is_fused_shared_expert_enabled
        or shared is None
        or mlp._rvv_top8_try is None
        or type(router) is not CPURouter
        or router.top_k != 8
        or not router.renormalize
        or router.scoring_func != "softmax"
        or router.use_grouped_topk
        or router.custom_routing_function is not None
        or router.e_score_correction_bias is not None
        or router.eplb_state is not None
        or mlp.gate.out_dtype not in (None, torch.bfloat16)
        or mlp.gate.bias is not None
    ):
        return None

    projections = (
        mlp.gate,
        shared.gate_up_proj,
        shared.down_proj,
        mlp.shared_expert_gate,
    )
    routed = mlp.experts.routed_experts
    weights = tuple(getattr(mod, "_riscv_linear_weight", None) for mod in projections)
    weights += (getattr(routed, "w13_weight", None), getattr(routed, "w2_weight", None))
    if any(weight is None for weight in weights):
        return None
    ffn_op = mlp._rvv_top8_try

    if layer.layer_type == "linear_attention":
        attention = layer.linear_attn
        gdn_op = attention._rvv_gdn_layer_try_op
        norm = attention.norm
        qkvz, ba = attention.in_proj_qkvz, attention.in_proj_ba
        qkvz_weight = getattr(qkvz, "_riscv_linear_weight", None)
        ba_weight = getattr(ba, "_riscv_linear_weight", None)
        out_weight = _rvv_gdn_output_weight(attention.out_proj)
        if (
            gdn_op is None
            or attention.gqa_interleaved_layout
            or attention.tp_size != 1
            or norm._forward_method != norm.forward_cpu
            or not norm.norm_before_gate
            or norm.group_size not in (None, attention.head_v_dim)
            or type(qkvz.quant_method) is not UnquantizedLinearMethod
            or type(ba.quant_method) is not UnquantizedLinearMethod
            or qkvz.bias is not None
            or ba.bias is not None
            or qkvz_weight is None
            or ba_weight is None
            or out_weight is None
        ):
            return None
        conv_dim_first = is_conv_state_dim_first()

        def attend(hidden_states, positions):
            state = _rvv_gdn_decode_state(attention, raw_conv_cache=True)
            if state is not None:
                output = gdn_op(
                    hidden_states, qkvz_weight, ba_weight, *state, norm.weight,
                    norm.eps, int(norm.activation == "sigmoid"), out_weight,
                    conv_dim_first,
                )
                if output is not None:
                    return output
            return attention(hidden_states=hidden_states)

    else:
        attention = layer.self_attn
        fused_attention = (
            bind_rvv_full_attention(attention) if fuse_full_attention else None
        )

        def attend(hidden_states, positions):
            if fused_attention is not None:
                output = fused_attention(hidden_states, positions)
                if output is not None:
                    return output
            return attention(hidden_states=hidden_states, positions=positions)

    modules = (input_norm, post_norm, mlp, attention)

    def decode(hidden_states, residual, positions):
        plan = get_forward_plan()
        if (
            plan is None
            or plan.prefill_tokens
            or plan.decode_tokens != 1
            or not torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling()
            or not envs.VLLM_CPU_FFN_SINGLE_TOKEN
            or router.capture_fn is not None
            or router._routing_replay_out is not None
            or not ir.ops.fused_add_rms_norm.is_preferred_eager_provider("vllm_c")
            or any(mod._forward_hooks or mod._forward_pre_hooks for mod in modules)
        ):
            return None

        if residual is None:
            residual = hidden_states
            hidden_states = input_norm(hidden_states)
        else:
            normalized, updated = norm_op(
                hidden_states, residual, input_norm._gemma_weight(),
                input_norm.variance_epsilon,
            )
            if normalized is None:
                return None
            hidden_states, residual = normalized, updated

        hidden_states = attend(hidden_states, positions)
        normalized, updated = norm_op(
            hidden_states,
            residual,
            post_norm._gemma_weight(),
            post_norm.variance_epsilon,
        )
        if normalized is None:
            normalized, updated = post_norm(hidden_states, residual)
        output = ffn_op(normalized, *weights)
        if output is None:
            output = mlp(normalized)
        return output, updated

    return decode
