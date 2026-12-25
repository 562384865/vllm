# Qwen3.6 BF16 RISC-V benchmarks

These scripts run the offline and single-stream benchmarks used for the B2P02
and EVB2A validation work.

## Offline matrix / phase benchmark

```bash
EVB2_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-BF16 \
bash benchmarks/qwen36/bench-qwen36-evb2-offline.sh \
  --llama-batched-bench --greedy \
  -npp 512,1024,2048,4096 -ntg 128 -npl 1,2,4
```

The wrapper uses the current repository on `PYTHONPATH` when no offline
runtime bundle is configured. To test a deployed bundle, set
`VLLM_RUNTIME_DIR` and/or `VLLM_RUNTIME_ENV`. The model can also be selected
with `EVB2_MODEL_DIR`.

For the long-context cases used in validation:

```bash
EVB2_MODEL_DIR=... bash benchmarks/qwen36/bench-qwen36-evb2-offline.sh \
  --llama-batched-bench --greedy \
  --case 1,8192,128 --case 1,16384,128 --case 1,32768,128
```

Use `--context-matrix` to use the script's built-in context matrix. The
embedded `evb2_bench_scheduler.py` implements the phase-isolated scheduler.

## Single-stream decode latency

```bash
EVB2_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-BF16 \
bash benchmarks/qwen36/bench_decode.sh
```

This measures 512-token prefill followed by 32 timed decode tokens over six
trials and reports median decode latency/throughput.

## Correctness and HTTP validation

The HTTP-based PPL, CLI, concurrency and smoke tests live in
`external_validation/`:

```bash
external_validation/run_smoke.sh
PPL_CHUNKS=4 external_validation/run_ppl.sh
external_validation/run_cli.sh short --max-tokens 32
```

`run_smoke.sh`, `run_ppl.sh` and `run_cli.sh` start the service when needed.
For a source checkout, activate the built environment or set `PYTHON`; for an
offline deployment, set `RUNTIME_ENV`/`START_SCRIPT` or `MODEL` as needed.
