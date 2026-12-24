# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A/B test the single-token RVV GDN recurrence on Qwen3.6-35B shapes."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

FLAG = "VLLM_RVV_GDN_DECODE"


def summarize(samples: list[float]) -> dict:
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
        "samples_ms": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--layers", type=int, default=30)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.layers, args.pairs) < 1 or args.warmup < 0:
        parser.error("threads, layers and pairs must be positive, and warmup >= 0")
    if platform.machine() != "riscv64":
        parser.error("this benchmark requires a RISC-V RVV vLLM CPU build")

    import torch

    from vllm import _C
    from vllm._cpu_ops import fused_sigmoid_gating_delta_rule_update_cpu as decode

    if not hasattr(torch.ops._C, "riscv_causal_conv1d"):
        parser.error("the loaded vLLM CPU extension has no RVV support")

    torch.set_num_threads(args.threads)
    rng = torch.Generator().manual_seed(19)
    dtype = torch.bfloat16
    dim, q_heads, v_heads = 128, 16, 32

    def rand(*shape: int, dtype: torch.dtype = dtype) -> torch.Tensor:
        return torch.randn(shape, generator=rng, dtype=dtype)

    original_flag = os.environ.get(FLAG)
    try:
        with torch.inference_mode():
            initial = 0.05 * rand(args.layers, v_heads, dim, dim, dtype=torch.float32)
            state = [initial.clone(), initial.clone()]
            mix = rand(args.layers, 1, 1, 96, dim)
            q, k, v, _ = mix.split([q_heads, q_heads, v_heads, v_heads], dim=3)
            a, b = rand(2, args.layers, 1, v_heads).unbind(0)
            a_log = rand(args.layers, v_heads, dtype=torch.float32)
            dt_bias = rand(args.layers, v_heads)
            slots = torch.tensor([0], dtype=torch.int32)
            offsets = torch.tensor([0, 1], dtype=torch.int32)
            inputs = [
                (a_log[i], dt_bias[i], q[i], k[i], v[i], a[i], b[i])
                for i in range(args.layers)
            ]
            states = [list(s.unsqueeze(1).unbind(0)) for s in state]

            def run(enabled: int) -> list[torch.Tensor]:
                return [
                    decode(*layer, cache, slots, offsets, True)
                    for layer, cache in zip(inputs, states[enabled])
                ]

            os.environ[FLAG] = "0"
            baseline = run(0)
            os.environ[FLAG] = "1"
            candidate = run(1)
            torch.testing.assert_close(candidate, baseline, atol=1e-5, rtol=8e-3)
            torch.testing.assert_close(state[1], state[0], atol=2e-7, rtol=2e-6)
            exact = {
                "output_equal": all(
                    torch.equal(x, y) for x, y in zip(candidate, baseline)
                ),
                "state_equal": torch.equal(state[1], state[0]),
            }

            samples: list[list[float]] = [[], []]
            for pair in range(-args.warmup, args.pairs):
                for enabled in (pair % 2, 1 - pair % 2):
                    state[enabled].copy_(initial)
                    os.environ[FLAG] = str(enabled)
                    start = time.perf_counter_ns()
                    output = run(enabled)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    del output
                    if pair >= 0:
                        samples[enabled].append(elapsed)
    finally:
        if original_flag is None:
            os.environ.pop(FLAG, None)
        else:
            os.environ[FLAG] = original_flag

    with Path(_C.__file__).open("rb") as binary:
        sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    report = {
        "host": platform.node(),
        "torch": str(torch.__version__),
        "extension_sha256": sha256,
        "layers": args.layers,
        "threads": torch.get_num_threads(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "correctness": exact,
        "generic": summarize(samples[0]),
        "rvv": summarize(samples[1]),
        "median_pair_speedup": statistics.median(
            generic / rvv for generic, rvv in zip(*samples)
        ),
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
