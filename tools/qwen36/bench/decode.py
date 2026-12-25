#!/usr/bin/env python3
"""Measure single-stream steady decode latency."""
import os
import statistics
import time
from pathlib import Path

for key, val in {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_PACC": "1",
    "VLLM_PACC_FA": "1",
    "VLLM_PACC_MOE": "1",
    "VLLM_PACC_MOE_MIN_TOKENS": "512",
    "VLLM_PACC_MOE_DEVICE_ROWS": "24",
    "VLLM_PACC_MOE_OVERLAP": "1",
    "VLLM_PACC_MOE_DIRECT_W2": "1",
    "VLLM_PACC_STATS": "1",
    "VLLM_PACC_DEVICE_BIND": "1",
    "VLLM_CPU_FFN_SINGLE_TOKEN": "1",
    "VLLM_RVV_FFN_TOP8": "1",
    "VLLM_RVV_FFN_SOFTMAX": "1",
    "VLLM_RVV_FFN_SHARED_TEAM": "1",
    "VLLM_RVV_QWEN35_LAYER_DECODE": "1",
    "VLLM_RVV_QWEN35_NATIVE_DECODE": "1",
    "VLLM_RVV_GDN_DECODE": "1",
    "VLLM_USE_LAYERNAME": "0",
    "VLLM_TARGET_DEVICE": "cpu",
    "VLLM_EXPERIMENT_RVV_MOE_PRIMARY": "1",
    "VLLM_EXPERIMENT_RVV_GDN_LOSSLESS": "1",
    "VLLM_EXPERIMENT_RVV_ATTENTION_LOSSLESS": "1",
    "VLLM_EXPERIMENT_RVV_NORM_WORKSPACE": "1",
    "VLLM_EXPERIMENT_RVV_W2_LOSSLESS": "0",
    "VLLM_EXPERIMENT_RVV_W13_LAYERS": "0",
    "VLLM_EXPERIMENT_RVV_LM_HEAD_LOSSLESS": "0",
}.items():
    os.environ.setdefault(key, val)

from vllm import EngineArgs, LLMEngine, SamplingParams, TokensPrompt
from vllm.sampling_params import RequestOutputKind
from vllm.usage.usage_lib import UsageContext


def make_prompt(tokenizer, n):
    seed = tokenizer.encode(
        "Explain how to merge two sorted arrays in linear time. "
        "Give an example and discuss edge cases.\n",
        add_special_tokens=False,
    )
    state = 0x9E3779B97F4A7C15
    ids = []
    for _ in range(n):
        state = (state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        v = state
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        v ^= v >> 31
        ids.append(seed[v % len(seed)])
    return ids


model = os.environ.get("EVB2_MODEL_DIR", str(Path.home() / "models/Qwen3.6-35B-A3B-BF16"))
engine = LLMEngine.from_engine_args(
    EngineArgs(
        model=model,
        language_model_only=True,
        max_model_len=8192,
        max_num_seqs=1,
        max_num_batched_tokens=8192,
        kv_cache_memory_bytes=16 * 1024**3,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        disable_log_stats=True,
        dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        enforce_eager=True,
        async_scheduling=False,
        generation_config="vllm",
        limit_mm_per_prompt={"image": 0, "video": 0},
    ),
    usage_context=UsageContext.LLM_CLASS,
)
tok = engine.get_tokenizer()
prompt = TokensPrompt(prompt_token_ids=make_prompt(tok, 512))
params = SamplingParams(
    temperature=0, max_tokens=33, ignore_eos=True, detokenize=False,
    output_kind=RequestOutputKind.FINAL_ONLY,
)


def run():
    engine.reset_prefix_cache()
    engine.add_request("r", prompt, params)
    steps = []
    tokens = None
    while engine.has_unfinished_requests():
        t0 = time.perf_counter()
        outs = engine.step()
        steps.append((time.perf_counter() - t0) * 1000.0)
        for out in outs or ():
            if out.outputs:
                tokens = list(out.outputs[0].token_ids)
    return steps, tokens


run()
all_steps = []
for trial in range(6):
    steps, tokens = run()
    decode = steps[1:]
    all_steps.extend(decode)
    med = statistics.median(decode)
    print(f"trial {trial} n={len(decode)} median={med:.2f}ms tok/s={1000/med:.2f} tokens={tokens[:4]}", flush=True)
med = statistics.median(all_steps)
mean = statistics.fmean(all_steps)
print(f"DECODE median={med:.2f}ms mean={mean:.2f}ms tok/s_med={1000/med:.2f} tok/s_mean={1000/mean:.2f} n={len(all_steps)}", flush=True)
print("DECODE_DONE", flush=True)
