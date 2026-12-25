# Qwen3.6 RISC-V / PACC scripts

Minimal scripts for environment deployment, building, performance and
accuracy validation of Qwen3.6 BF16 on the RISC-V + PACC board.

```text
tools/qwen36/
├── build_pacc_library.sh       # build unified PACC PIC library as PACC_ROOT
├── deploy.sh                   # environment setup + vLLM/helper build
├── bench/
│   ├── offline.sh / offline.py # multi-context/prefill/decode benchmark
│   ├── phase_scheduler.py      # phase isolation for --llama-bench modes
│   └── decode.sh / decode.py   # single-stream decode latency benchmark
└── validate/
    ├── run.sh                  # one-click smoke / PPL / CLI / concurrency validation
    ├── precision_gate.sh       # PACC FA=1 vs CPU attention=0 long-context gate
    ├── cli.sh                  # CLI validation wrapper -> run.sh cli
    ├── concurrency.sh          # concurrency validation wrapper -> run.sh concurrency
    ├── serve.sh                # foreground OpenAI-compatible server
    ├── validate.py             # HTTP validation implementation
    └── data/long_prompt.txt    # long-context CLI test input
```

## 1. Prerequisites

- RISC-V board (b2p02 / EVB2A), Ubuntu, 32 cores, passwordless sudo for
  deployment, SSH access from the workstation or local execution on the board.
- Model directory, e.g. `~/models/Qwen3.6-35B-A3B-BF16`.
- Qwen3.6 source code: this repository at `qianwen3.6_35B`.
- **Unified address-space PACC library** (`PACC_ROOT`):
  - `llama-library` branch `unified-addr-async`, commit
    `adc63da5ee86b65c1338bb64f654feb7b490f66b`
  - `runtime/pacc` from commit
    `f78a64300c5093042800b27a75d0b0f93590f5c4`
  - Build and package it with `build_pacc_library.sh`:

```bash
LLAMA_LIBRARY_DIR=/path/to/llama-library \
PACC_RUNTIME_DIR=/path/to/runtime/pacc \
OUT=/path/to/pacc-unified \
CLANG=/path/to/riscv-clang \
AR=/path/to/riscv-ar \
bash tools/qwen36/build_pacc_library.sh
```

The output directory is a ready-to-use `PACC_ROOT` with `include/` and
`lib/libpacc_library.a`. Copy it to the board (default expected location:
`~/pacc/unified`), or pass `PACC_ROOT=/path/on/board/pacc-unified`.

- **Board kernel driver**: the unified library uses `/dev/pacc0..3` and the
  `PACC_IOC_INIT_SCHEDULE` / `PACC_IOC_CREATE_BO_NEW` / `PACC_IOC_GET_SIGNAL`
  ioctls. The matching `pacc` SVA kernel driver (e.g. `pacc-sva-ubuntu2604.ko`)
  must be loaded for the board kernel. The legacy `pacc_runnerd` /
  `send_pacc_runnerd.sh` workflow is **not** used.

## 2. Deploy and compile

Run on the workstation (SSH to the board), or copy the script to the board and
run with `--on-target`:

```bash
# One-click: deps -> fetch -> compatibility patch -> build -> smoke
bash tools/qwen36/deploy.sh all

# Individual stages
bash tools/qwen36/deploy.sh setup
bash tools/qwen36/deploy.sh fetch
bash tools/qwen36/deploy.sh patch
bash tools/qwen36/deploy.sh build
bash tools/qwen36/deploy.sh rebuild
bash tools/qwen36/deploy.sh smoke
```

Common environment overrides:

```bash
TARGET=b2p02
VLLM_REPO=https://github.com/562384865/vllm.git
VLLM_REF=qianwen3.6_35B     # use a commit hash for reproducible deployment
VLLM_DIR=~/vllm
ONEDNN_DIR=~/onednn
VENV=~/venv
MODEL=~/models/Qwen3.6-35B-A3B-BF16
PACC_ROOT=~/pacc/unified
VLLM_PACC=1
PROXY_URL=http://127.0.0.1:18080
RUN_SMOKE=1
```

EVB2A example:

```bash
TARGET=evb2a-m1 \
MODEL=/home/ubuntu/.../Qwen/Qwen3___6-35B-A3B \
PACC_ROOT=~/pacc/unified \
VLLM_CPU_KVCACHE_SPACE=16 \
VLLM_CPU_OMP_THREADS_BIND=0-31 \
OMP_NUM_THREADS=32 \
bash tools/qwen36/deploy.sh all
```

`build`/`rebuild` build `_C.abi3.so` plus the optional helpers
`liblmheadgreedy.so` and `libdecodeblocks.so`. The build includes the
lossless MoE registry (`moe_lossless_primary.cpp`), which registers
`torch.ops._C.riscv_pack_moe_lossless` and the unpack ops used by the
single-token decode fast path.

Mixed prefill+decode batches (e.g. a second long prompt arriving while the
first request is decoding) keep PACC dense/MoE offload enabled for the
prefill rows. `ForwardPlan.allow_device` is true whenever the batch contains
prefill tokens, so the mixed step no longer falls back to CPU MoE/linear.

## 3. Performance benchmarks

Offline phase/matrix benchmark (runs against the current checkout by default;
set `VLLM_RUNTIME_DIR` / `VLLM_RUNTIME_ENV` for a deployed runtime):

```bash
EVB2_MODEL_DIR=/path/to/model \
bash tools/qwen36/bench/offline.sh \
  --llama-batched-bench --greedy \
  -npp 512,1024,2048,4096 -ntg 128 -npl 1,2,4

EVB2_MODEL_DIR=/path/to/model \
bash tools/qwen36/bench/offline.sh \
  --llama-batched-bench --greedy \
  --case 1,8192,128 --case 1,16384,128 --case 1,32768,128
```

Single-stream decode latency (512 prefill + 32 decode tokens):

```bash
EVB2_MODEL_DIR=/path/to/model bash tools/qwen36/bench/decode.sh
```

## 4. Accuracy and dialogue validation

`run.sh` starts the service through `serve.sh` if it is not already running,
runs the requested validation, and stops a service it started (unless
`KEEP_SERVER=1`).

```bash
# basic HTTP PP512/TG8 smoke
bash tools/qwen36/validate/run.sh smoke

# PPL (default 4 chunks, 0 = full corpus)
PPL_CHUNKS=4 CORPUS=/path/to/wiki.test.raw \
  bash tools/qwen36/validate/run.sh ppl

# CLI short / long / interactive validation
bash tools/qwen36/validate/run.sh cli short
bash tools/qwen36/validate/run.sh cli long
bash tools/qwen36/validate/run.sh cli
# or: bash tools/qwen36/validate/cli.sh short

# concurrent streaming throughput/latency (4 clients x 4 requests by default)
bash tools/qwen36/validate/run.sh concurrency
bash tools/qwen36/validate/concurrency.sh --clients 8 --requests 2 \
  --input-len 1024 --output-len 64
```

Environment:

```bash
MODEL=~/models/Qwen3.6-35B-A3B-BF16
PYTHON=~/venv/bin/python
PORT=8000
BASE_URL=http://127.0.0.1:8000
VLLM_RUNTIME_ENV=/path/to/runtime.env   # optional deployed runtime
KEEP_SERVER=0
```

Run the server in the foreground when needed:

```bash
MODEL=/path/to/model PORT=8000 bash tools/qwen36/validate/serve.sh
```

`serve.sh` enables the tuned RVV/PACC/THP/MoE/PACC-FA configuration by
default, so no extra switches are required:

```text
VLLM_PACC=1, VLLM_PACC_DEVICE_COUNT=4, VLLM_PACC_DEVICE_BIND=1
VLLM_PACC_FA=1, VLLM_PACC_MOE=1, VLLM_PACC_MOE_MIN_TOKENS=512
VLLM_PACC_MOE_DEVICE_ROWS=24, VLLM_PACC_MOE_OVERLAP=1
VLLM_PACC_MOE_DIRECT_W2=1, VLLM_PACC_MOE_HOST_HELPER=1
VLLM_CPU_FFN_SINGLE_TOKEN=1, VLLM_RVV_* decode/native flags
VLLM_EXPERIMENT_RVV_MOE_PRIMARY=1, GDN_LOSSLESS=1,
ATTENTION_LOSSLESS=1, NORM_WORKSPACE=1,
W2_LOSSLESS=0, W13_LAYERS=0, LM_HEAD_LOSSLESS=0
VLLM_CPU_KVCACHE_SPACE=16 GiB
MAX_MODEL_LEN=132096, MAX_NUM_SEQS=4
GLIBC_TUNABLES=...:glibc.malloc.hugetlb=1
MALLOC_MMAP_THRESHOLD_=1073741824, MALLOC_TRIM_THRESHOLD_=-1
OPENBLAS_NUM_THREADS=1
```

For long-context dual-concurrency tests (e.g. 32K input + 1K output per lane),
keep `MAX_MODEL_LEN >= 33792`, `MAX_NUM_BATCHED_TOKENS >= MAX_MODEL_LEN`,
`MAX_NUM_SEQS >= 2` and enough KV cache (`VLLM_CPU_KVCACHE_SPACE=16` is the
default). On EVB2A also verify `/dev/pacc0..3` and PACC self-tests before A/B
comparisons; a failed PACC lane can force PACC-FA/MoE fallback and produce
misleading mixed prefill/decode numbers.

### Long-context precision gate

Compare PACC FlashAttention (`VLLM_PACC_FA=1`) with CPU attention
(`VLLM_PACC_FA=0`) using greedy token IDs, PPL and long-context CLI:

```bash
# exact greedy token parity at 16K input, 32 output tokens
bash tools/qwen36/validate/precision_gate.sh greedy

# PPL parity (requires CORPUS; default ~/models/wikitext-2-raw/wiki.test.raw)
CORPUS=/path/to/wiki.test.raw bash tools/qwen36/validate/precision_gate.sh ppl

# long-context CLI token parity
bash tools/qwen36/validate/precision_gate.sh cli

# run all three checks
bash tools/qwen36/validate/precision_gate.sh all
```

Configurable overrides: `LONG_LEN` (default `16384`), `LONG_TOKENS`
(default `32`), `KV_CACHE_MIB` (default `16384`), `LONG_PROMPT`,
`PPL_CHUNKS` (default `4`), `PPL_TOL` (default `0.05`), `CLI_TOKENS`
(default `64`), `PORT` and `RESULTS_DIR`. The gate writes FA-on/FA-off logs
and JSON results under `RESULTS_DIR` and exits non-zero on any mismatch or
PPL difference above `PPL_TOL`.

Results are written under `results/` by default and are not tracked in git.
