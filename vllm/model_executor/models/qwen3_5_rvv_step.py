# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind a native single-token BF16 step for the Qwen3.5 35B MoE layout."""

import os
from typing import TYPE_CHECKING

import torch

from vllm import envs, ir
from vllm.distributed.kv_transfer.kv_transfer_state import has_kv_transfer_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import _rvv_gdn_decode_state
from vllm.pacc.plan import get_forward_plan
from vllm.v1.attention.backends.cpu_attn import CPUAttentionMetadata

from .qwen3_5_rvv_decode import bind_rvv_full_attention

if TYPE_CHECKING:
    from .qwen3_5 import Qwen3_5Model

logger = init_logger(__name__)


def get_decode_context():
    plan = get_forward_plan()
    if (
        plan is None
        or plan.prefill_tokens != 0
        or plan.decode_tokens != 1
        or not torch.is_inference_mode_enabled()
        or torch.compiler.is_compiling()
        or not ir.ops.fused_add_rms_norm.is_preferred_eager_provider("vllm_c")
        or not envs.VLLM_CPU_FFN_SINGLE_TOKEN
        or has_kv_transfer_group()
        or torch.get_num_threads() != 32
    ):
        return None
    context = get_forward_context()
    if isinstance(context.attn_metadata, dict) and isinstance(
        context.slot_mapping, dict
    ):
        return context
    return None


def build_native_decode(model: "Qwen3_5Model"):
    if (
        not envs.VLLM_RVV_FFN_SHARED_TEAM
        or not envs.VLLM_RVV_GDN_DECODE
        or os.getenv("VLLM_RVV_FFN_TOP8") != "1"
        or os.getenv("VLLM_RVV_FFN_SOFTMAX") != "1"
        or model.use_sequence_parallel
    ):
        return None
    try:
        native_type = torch.classes._C.Qwen35Bf16DecodeStep
    except RuntimeError:
        return None

    layers = list(model.layers)
    weights, options, scalars, rope_options = [], [], [], []
    gdn_layers, full_layers, routers = [], [], []
    for layer in layers:
        if layer._rvv_layer_decode is None:
            return None
        mlp = layer.mlp
        shared = mlp.shared_expert
        routed = mlp.experts.routed_experts
        routers.append(mlp.experts.router)
        projections = (
            mlp.gate,
            shared.gate_up_proj,
            shared.down_proj,
            mlp.shared_expert_gate,
        )
        row = [
            layer.input_layernorm._gemma_weight(),
            layer.post_attention_layernorm._gemma_weight(),
        ]
        row.extend(mod._riscv_linear_weight for mod in projections)
        row.extend((routed.w13_weight, routed.w2_weight))
        params = [
            layer.input_layernorm.variance_epsilon,
            layer.post_attention_layernorm.variance_epsilon,
        ]
        if layer.layer_type == "linear_attention":
            attention = layer.linear_attn
            gdn_layers.append(attention)
            conv_weight = getattr(attention.conv1d, "_rvv_conv_weight", None)
            if conv_weight is None:
                return None
            row.extend((
                attention.in_proj_qkvz._riscv_linear_weight,
                attention.in_proj_ba._riscv_linear_weight,
                conv_weight,
                attention.A_log,
                attention.dt_bias,
                attention.norm.weight,
                attention.out_proj._riscv_linear_weight,
            ))
            options.append([1, int(attention.norm.activation == "sigmoid")])
            params.extend((attention.norm.eps, 0.0))
        else:
            attention = layer.self_attn
            if bind_rvv_full_attention(attention) is None:
                return None
            full_layers.append(attention.attn)
            impl = attention.attn.impl
            rope = attention.rotary_emb
            cache = rope._match_cos_sin_cache_dtype(
                torch.empty(0, dtype=torch.bfloat16)
            )
            row.extend((
                attention.qkv_proj._riscv_linear_weight,
                attention.q_norm._gemma_weight(),
                attention.k_norm._gemma_weight(),
                cache,
                attention.o_proj._riscv_linear_weight,
            ))
            options.append([0, impl.sliding_window])
            params.extend((attention.q_norm.variance_epsilon, impl.scale))
            rope_options.append((tuple(rope.mrope_section or []), rope.mrope_interleaved))
        weights.append(row)
        scalars.append(params)
    if len(gdn_layers) != 30 or len(full_layers) != 10 or len(set(rope_options)) != 1:
        return None
    sections, interleaved = rope_options[0]
    step = native_type(
        weights, options, scalars, list(sections), interleaved,
        is_conv_state_dim_first(),
    )
    first_norm = layers[0].input_layernorm
    used = False

    def decode(input_ids, inputs_embeds, positions, context):
        nonlocal used
        if inputs_embeds is None:
            if input_ids is None or input_ids.numel() != 1:
                return None
            residual = model.embed_input_ids(input_ids)
        else:
            residual = inputs_embeds
        if residual.shape != (1, 2048) or residual.dtype != torch.bfloat16:
            return None
        if any(
            router.capture_fn is not None or router._routing_replay_out is not None
            for router in routers
        ):
            return None
        dynamic = []
        for layer in layers:
            if layer.layer_type == "linear_attention":
                state = _rvv_gdn_decode_state(layer.linear_attn, raw_conv_cache=True)
                if state is None:
                    return None
                dynamic.append(list(state[1:5]))
            else:
                attention = layer.self_attn.attn
                state = context.attn_metadata.get(attention.layer_name)
                slot = context.slot_mapping.get(attention.layer_name)
                if (
                    type(state) is not CPUAttentionMetadata
                    or state.num_actual_tokens != 1
                    or state.dynamic_causal is not None
                    or not state.causal
                    or state.scheduler_metadata is None
                    or slot is None
                    or getattr(attention, "isa", None) != "rvv"
                ):
                    return None
                dynamic.append([
                    attention.kv_cache,
                    slot,
                    state.query_start_loc,
                    state.seq_lens,
                    state.block_table,
                    state.scheduler_metadata,
                ])
        hidden, residual = step.run(first_norm(residual), residual, positions, dynamic)
        result, _ = model.norm(hidden, residual)
        if not used:
            logger.info("Using native BF16 Qwen3.5 single-token Decode")
            used = True
        return result

    return decode
