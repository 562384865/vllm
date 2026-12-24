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
        or plan.decode_tokens < 1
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
    gdn_layers, full_layers, routers, lossless_handles = [], [], [], []
    layer_specs = []
    full_impl_info = None
    for layer in layers:
        if layer._rvv_layer_decode is None:
            return None
        mlp = layer.mlp
        shared = mlp.shared_expert
        routed = mlp.experts.routed_experts
        routers.append(mlp.experts.router)
        lossless_handles.append(
            int(getattr(routed, "_rvv_lossless_moe_handle", 0) or 0)
        )
        router_weight = mlp.gate._riscv_linear_weight
        if router_weight.shape == (4, 2048, 64):
            router_weight = (
                router_weight.unflatten(-1, (8, 8))
                .transpose(1, 2)
                .contiguous()
                .view(32, 2048, 8)
            )
        projections = (
            shared.gate_up_proj,
            shared.down_proj,
            mlp.shared_expert_gate,
        )
        row = [
            layer.input_layernorm._gemma_weight(),
            layer.post_attention_layernorm._gemma_weight(),
        ]
        row.append(router_weight)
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
            if (conv_weight is None or attention.conv1d.bias is not None
                    or attention.activation not in ("silu", "swish")):
                return None
            layer_specs.append((0, attention, attention.prefix))
            ba_weight = attention.in_proj_ba._riscv_linear_weight
            if ba_weight.shape == (1, 2048, 64):
                ba_weight = (
                    ba_weight.reshape(1, 2048, 8, 8)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(8, 2048, 8)
                )
            row.extend((
                attention.in_proj_qkvz._riscv_linear_weight,
                ba_weight,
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
            layer_specs.append((1, attention.attn, attention.attn.layer_name))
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
            info = (
                impl.num_heads,
                impl.num_kv_heads,
                impl.head_size,
                -1 if impl.sliding_window is None else int(impl.sliding_window),
                impl.kv_cache_dtype,
            )
            if full_impl_info is None:
                full_impl_info = info
            elif full_impl_info != info:
                return None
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
    if any(lossless_handles):
        step.set_moe_lossless_handles(lossless_handles)
    first_norm = layers[0].input_layernorm
    used = False
    native_dyn_cache = None
    embed_fn = None
    embed_weight_ptr = 0
    embed_vocab = 0
    embed_out = None
    embed_out_ptr = 0
    embed_weight = None
    try:
        import ctypes
        from vllm.v1.worker.cpu.block_table import _fast_decode_lib
        lib = _fast_decode_lib()
        fn = getattr(lib, "decode_embed_row", None) if lib is not None else None
        weight = getattr(getattr(model, "embed_tokens", None), "weight", None)
        if (
            fn is not None
            and weight is not None
            and weight.dtype == torch.bfloat16
            and weight.device.type == "cpu"
            and weight.is_contiguous()
            and weight.dim() == 2
            and weight.shape[1] == 2048
        ):
            fn.argtypes = [ctypes.c_longlong] * 5
            fn.restype = ctypes.c_int
            embed_fn = fn
            embed_weight = weight
            embed_weight_ptr = int(weight.data_ptr())
            embed_vocab = int(weight.shape[0])
            embed_out = torch.empty((1, 2048), dtype=torch.bfloat16)
            embed_out_ptr = int(embed_out.data_ptr())
    except Exception:
        embed_fn = None
    fast_first_norm = False
    fast_post_norm = False
    first_norm_weight = None
    first_norm_eps = 0.0
    first_norm_out = None
    post_norm_weight = None
    post_norm_eps = 0.0
    try:
        if hasattr(torch.ops._C, "rms_norm_mixed") and hasattr(
            first_norm, "_gemma_weight"
        ):
            first_norm_weight = first_norm._gemma_weight()
            first_norm_eps = first_norm.variance_epsilon
            first_norm_out = torch.empty((1, 2048), dtype=torch.bfloat16)
            fast_first_norm = True
    except Exception:
        fast_first_norm = False
    try:
        if hasattr(torch.ops._C, "fused_add_rms_norm_mixed") and hasattr(
            model.norm, "_gemma_weight"
        ):
            post_norm_weight = model.norm._gemma_weight()
            post_norm_eps = model.norm.variance_epsilon
            fast_post_norm = True
    except Exception:
        fast_post_norm = False

    routers_plain = all(
        router.capture_fn is None and router._routing_replay_out is None
        for router in routers
    )

    def decode(input_ids, inputs_embeds, positions, context):
        nonlocal used, native_dyn_cache
        if inputs_embeds is None:
            if input_ids is None or input_ids.numel() < 1:
                return None
            num_tokens = int(input_ids.numel())
            if (
                embed_fn is not None
                and num_tokens == 1
                and input_ids.dtype == torch.int32
                and input_ids.device.type == "cpu"
                and embed_fn(
                    int(input_ids.data_ptr()),
                    embed_weight_ptr,
                    embed_out_ptr,
                    embed_vocab,
                    2048,
                )
            ):
                residual_all = embed_out
            else:
                residual_all = model.embed_input_ids(input_ids)
        else:
            num_tokens = int(inputs_embeds.shape[0])
            residual_all = inputs_embeds
        if (
            residual_all.shape != (num_tokens, 2048)
            or residual_all.dtype != torch.bfloat16
        ):
            return None
        if not routers_plain and any(
            router.capture_fn is not None or router._routing_replay_out is not None
            for router in routers
        ):
            return None
        metadata = context.attn_metadata
        slot_mapping = context.slot_mapping
        if num_tokens == 1:
            dynamic = None
            if native_dyn_cache is not None and native_dyn_cache[0] is metadata:
                dynamic = native_dyn_cache[1]
                full_entries = native_dyn_cache[2]
                for idx, state, key in full_entries:
                    slot = slot_mapping.get(key)
                    if slot is None or state.scheduler_metadata is None:
                        dynamic = None
                        break
                    entry = dynamic[idx]
                    entry[1] = slot
                    entry[5] = state.scheduler_metadata
            if dynamic is None:
                dynamic = []
                full_entries = []
                append = dynamic.append
                for kind, attention, key in layer_specs:
                    state = metadata.get(key)
                    if state is None:
                        return None
                    if kind == 0:
                        if (
                            state.num_actual_tokens != 1
                            or state.num_decode_tokens != 1
                            or state.num_decodes != 1
                            or state.num_prefills
                            or state.spec_sequence_masks is not None
                            or state.num_accepted_tokens is not None
                            or state.non_spec_state_indices_tensor is None
                            or state.non_spec_query_start_loc is None
                        ):
                            return None
                        kv = attention.kv_cache
                        append([
                            kv[0],
                            kv[1],
                            state.non_spec_state_indices_tensor,
                            state.non_spec_query_start_loc,
                        ])
                    else:
                        slot = slot_mapping.get(key)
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
                        full_entries.append((len(dynamic), state, key))
                        append([
                            attention.kv_cache,
                            slot,
                            state.query_start_loc,
                            state.seq_lens,
                            state.block_table,
                            state.scheduler_metadata,
                        ])
                native_dyn_cache = (metadata, dynamic, full_entries)
            if fast_first_norm and residual_all.shape == (1, 2048) and residual_all.dtype == torch.bfloat16:
                torch.ops._C.rms_norm_mixed(
                    first_norm_out,
                    residual_all,
                    first_norm_weight,
                    first_norm_eps,
                )
                hidden, residual = step.run(
                    first_norm_out, residual_all, positions, dynamic
                )
            else:
                hidden, residual = step.run(
                    first_norm(residual_all), residual_all, positions, dynamic
                )
            if fast_post_norm and hidden.shape == (1, 2048) and residual.shape == (1, 2048):
                torch.ops._C.fused_add_rms_norm_mixed(
                    hidden, residual, post_norm_weight, post_norm_eps
                )
                result = hidden
            else:
                result, _ = model.norm(hidden, residual)
            if not used:
                logger.info("Using native BF16 Qwen3.5 single-token Decode")
                used = True
            return result

        if (
            num_tokens > 8
            or full_impl_info is None
            or os.getenv("VLLM_RVV_BATCH_NATIVE_DECODE", "1") == "0"
        ):
            return None
        import vllm._cpu_ops as cpu_ops

        single_starts = torch.tensor([0, 1], dtype=torch.int32)
        token_dynamic = [[] for _ in range(num_tokens)]
        scheduler_meta = None
        for kind, attention, key in layer_specs:
            state = metadata.get(key)
            if state is None:
                return None
            if kind == 0:
                if (
                    state.num_actual_tokens != num_tokens
                    or state.num_decode_tokens != num_tokens
                    or state.num_decodes != num_tokens
                    or state.num_prefills
                    or state.spec_sequence_masks is not None
                    or state.num_accepted_tokens is not None
                    or state.non_spec_state_indices_tensor is None
                    or state.non_spec_query_start_loc is None
                    or state.non_spec_state_indices_tensor.numel() != num_tokens
                ):
                    return None
                kv = attention.kv_cache
                slots = state.non_spec_state_indices_tensor
                for i in range(num_tokens):
                    token_dynamic[i].append([
                        kv[0],
                        kv[1],
                        slots[i:i + 1],
                        single_starts,
                    ])
            else:
                slot = slot_mapping.get(key)
                if (
                    type(state) is not CPUAttentionMetadata
                    or state.num_actual_tokens != num_tokens
                    or state.dynamic_causal is not None
                    or not state.causal
                    or state.scheduler_metadata is None
                    or slot is None
                    or slot.numel() != num_tokens
                    or state.seq_lens.numel() != num_tokens
                    or state.block_table.shape[0] != num_tokens
                    or getattr(attention, "isa", None) != "rvv"
                ):
                    return None
                if scheduler_meta is None:
                    num_heads, num_kv_heads, head_size, window, kv_dtype = (
                        full_impl_info
                    )
                    seq_lens = state.seq_lens
                    scheduler_meta = []
                    for i in range(num_tokens):
                        seq_i = seq_lens[i:i + 1].contiguous()
                        scheduler_meta.append(
                            cpu_ops.cpu_attn_get_scheduler_metadata(
                                num_reqs=1,
                                num_heads=num_heads,
                                num_kv_heads=num_kv_heads,
                                head_dim=head_size,
                                seq_lens=seq_i,
                                dtype=torch.bfloat16,
                                query_start_loc=single_starts,
                                causal=True,
                                sliding_window_size=window,
                                isa="rvv",
                                enable_kv_split=bool(envs.VLLM_CPU_ATTN_SPLIT_KV),
                                dynamic_causal=None,
                                kv_cache_dtype=kv_dtype,
                            )
                        )
                for i in range(num_tokens):
                    token_dynamic[i].append([
                        attention.kv_cache,
                        slot[i:i + 1].contiguous(),
                        single_starts,
                        state.seq_lens[i:i + 1].contiguous(),
                        state.block_table[i:i + 1].contiguous(),
                        scheduler_meta[i],
                    ])

        results = []
        for i in range(num_tokens):
            residual = residual_all[i:i + 1].contiguous()
            pos = positions[:, i:i + 1].contiguous()
            hidden, residual = step.run(
                first_norm(residual), residual, pos, token_dynamic[i]
            )
            result, _ = model.norm(hidden, residual)
            results.append(result)
        if not used:
            logger.info("Using native BF16 Qwen3.5 batched Decode")
            used = True
        return torch.cat(results, dim=0)

    return decode
