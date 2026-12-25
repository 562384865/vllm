#!/usr/bin/env bash
# Offline performance wrapper for the b2p02 Qwen3.6 BF16 deployment.
# Adapted from build-system/third_party/vllm-dev/bench-qwen36-evb2-offline.sh
# (branch qwen36-evb2-m1-opt-20261218) with b2p02 runtime/PACC settings.
#
# Modes:
#   --llama-bench          single-stream PP/TG: -p, -n, -pg, -d
#   --llama-batched-bench  batched PP/TG: -npp, -ntg, -npl or --case PL,PP,TG
#   --context-matrix       TTFT / prefill / TPOT / decode matrix
#
# Examples:
#   ./bench-qwen36-evb2-offline.sh --llama-batched-bench -npp 512 -ntg 128 -npl 1,2,4
#   ./bench-qwen36-evb2-offline.sh --llama-bench -p 512 -n 128 -d 0
#   ./bench-qwen36-evb2-offline.sh --case 4,512,1 --case 4,512,128
#   ./bench-qwen36-evb2-offline.sh --context-matrix --repeats 1 \
#       --output-jsonl results/matrix.jsonl
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
runtime_env=${VLLM_RUNTIME_ENV:-/home/ubuntu/.vllm-riscv/runtime.4TTQ1sh8/runtime.env}
if [[ -z "${VLLM_RUNTIME_DIR:-}" ]]; then
    if [[ -d /home/ubuntu/vllm-decode-tail.D7QLASXC/bf16-lossless-bandwidth/primary-shared-opt/runtime ]]; then
        runtime_dir=/home/ubuntu/vllm-decode-tail.D7QLASXC/bf16-lossless-bandwidth/primary-shared-opt/runtime
    else
        runtime_dir=$repo_root
    fi
else
    runtime_dir=$VLLM_RUNTIME_DIR
fi
if [[ -f "$runtime_env" ]]; then
    # shellcheck disable=SC1090
    source "$runtime_env"
fi
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$HOME/venv/bin/python" ]]; then PYTHON="$HOME/venv/bin/python"; else PYTHON=python3; fi
fi

export PYTHONPATH="$runtime_dir:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export VLLM_TARGET_DEVICE=cpu VLLM_USE_LAYERNAME=0
export VLLM_CPU_OMP_THREADS_BIND=${VLLM_CPU_OMP_THREADS_BIND:-0-31}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-32}
export OPENBLAS_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_:-1073741824}
if [[ -z "${MALLOC_TRIM_THRESHOLD_:-}" ]]; then export MALLOC_TRIM_THRESHOLD_=-1; fi
export GLIBC_TUNABLES=${GLIBC_TUNABLES:-glibc.rtld.optional_static_tls=2097152:glibc.malloc.hugetlb=1}
unset LD_PRELOAD RVV_CPU_LIBRARY RVV_MOE_ROUTER_LIBRARY
unset KMP_AFFINITY KMP_BLOCKTIME GOMP_CPU_AFFINITY GOMP_SPINCOUNT
unset OMP_PROC_BIND OMP_PLACES OMP_WAIT_POLICY
export VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

export VLLM_PACC=${VLLM_PACC:-1}
export VLLM_PACC_FA=${VLLM_PACC_FA:-1}
export VLLM_PACC_DEVICE_COUNT=${VLLM_PACC_DEVICE_COUNT:-4}
export VLLM_PACC_DEVICE_BIND=${VLLM_PACC_DEVICE_BIND:-1}
export VLLM_PACC_MOE=${VLLM_PACC_MOE:-1}
export VLLM_PACC_MOE_MIN_TOKENS=${VLLM_PACC_MOE_MIN_TOKENS:-512}
export VLLM_PACC_MOE_DEVICE_ROWS=${VLLM_PACC_MOE_DEVICE_ROWS:-24}
export VLLM_PACC_MOE_OVERLAP=${VLLM_PACC_MOE_OVERLAP:-1}
export VLLM_PACC_MOE_DIRECT_W2=${VLLM_PACC_MOE_DIRECT_W2:-1}
export VLLM_PACC_MOE_HOST_HELPER=${VLLM_PACC_MOE_HOST_HELPER:-1}
export VLLM_PACC_MOE_HELPER_MIN_TOKENS=${VLLM_PACC_MOE_HELPER_MIN_TOKENS:-1024}
export VLLM_PACC_STATS=${VLLM_PACC_STATS:-1}
export VLLM_CPU_FFN_SINGLE_TOKEN=${VLLM_CPU_FFN_SINGLE_TOKEN:-1}
export VLLM_RVV_FFN_TOP8=${VLLM_RVV_FFN_TOP8:-1}
export VLLM_RVV_FFN_SOFTMAX=${VLLM_RVV_FFN_SOFTMAX:-1}
export VLLM_RVV_FFN_SHARED_TEAM=${VLLM_RVV_FFN_SHARED_TEAM:-1}
export VLLM_RVV_QWEN35_LAYER_DECODE=${VLLM_RVV_QWEN35_LAYER_DECODE:-1}
export VLLM_RVV_QWEN35_NATIVE_DECODE=${VLLM_RVV_QWEN35_NATIVE_DECODE:-1}
export VLLM_RVV_GDN_DECODE=${VLLM_RVV_GDN_DECODE:-1}
export VLLM_EXPERIMENT_RVV_MOE_PRIMARY=${VLLM_EXPERIMENT_RVV_MOE_PRIMARY:-1}
export VLLM_EXPERIMENT_RVV_GDN_LOSSLESS=${VLLM_EXPERIMENT_RVV_GDN_LOSSLESS:-1}
export VLLM_EXPERIMENT_RVV_ATTENTION_LOSSLESS=${VLLM_EXPERIMENT_RVV_ATTENTION_LOSSLESS:-1}
export VLLM_EXPERIMENT_RVV_NORM_WORKSPACE=${VLLM_EXPERIMENT_RVV_NORM_WORKSPACE:-1}
export VLLM_EXPERIMENT_RVV_W2_LOSSLESS=${VLLM_EXPERIMENT_RVV_W2_LOSSLESS:-0}
export VLLM_EXPERIMENT_RVV_W13_LAYERS=${VLLM_EXPERIMENT_RVV_W13_LAYERS:-0}
export VLLM_EXPERIMENT_RVV_LM_HEAD_LOSSLESS=${VLLM_EXPERIMENT_RVV_LM_HEAD_LOSSLESS:-1}
export VLLM_ENABLE_V1_MULTIPROCESSING=${VLLM_ENABLE_V1_MULTIPROCESSING:-0}
export VLLM_LOGGING_STREAM=${VLLM_LOGGING_STREAM:-ext://sys.stderr}
export VLLM_NO_USAGE_STATS=1
export EVB2_MODEL_DIR=${EVB2_MODEL_DIR:-"$HOME/models/Qwen3.6-35B-A3B-BF16"}

if [[ -n "${TASKSET_CPUS:-}" ]]; then
    exec taskset -c "$TASKSET_CPUS" "$PYTHON" -P -B -u \
        "$script_dir/bench-qwen36-evb2-offline.py" "$@"
fi
exec "$PYTHON" -P -B -u "$script_dir/bench-qwen36-evb2-offline.py" "$@"
