#!/usr/bin/env bash
# One-click accuracy/validation runner.
# Starts the OpenAI-compatible service when needed, then runs smoke/cli/ppl/concurrency.
#
# Usage:
#   run.sh smoke [validate.py args...]
#   run.sh cli [validate.py args...]
#   run.sh ppl [validate.py args...]
#   run.sh concurrency [validate.py args...]
#
# Environment:
#   MODEL, PYTHON, PORT, BASE_URL, VLLM_RUNTIME_ENV, PPL_CHUNKS, CORPUS
set -euo pipefail

if [[ ${1:-} == --help || $# -eq 0 ]]; then
    cat <<'HELP'
Usage: run.sh {smoke|cli|ppl|concurrency} [args...]

  smoke        run PP512/TG8 smoke benchmark through the HTTP API
  cli          run short, long, or interactive CLI validation
  ppl          compute perplexity (PPL_CHUNKS=4 default, 0=full corpus)
  concurrency  run concurrent streaming throughput/latency clients

Environment:
  MODEL             model directory (default ~/models/Qwen3.6-35B-A3B-BF16)
  PYTHON            Python with vLLM/Transformers installed
  PORT / BASE_URL   service port/address (default 8000)
  PPL_CHUNKS        PPL chunks (default 4; 0=full)
  CORPUS            PPL corpus path
  KEEP_SERVER=1     leave a service started by this script running
HELP
    exit 0
fi

cmd=$1
shift
case "$cmd" in
    smoke|cli|ppl|concurrency|concurrent) ;;
    *) echo "unknown command: $cmd (expected smoke, cli, ppl, or concurrency)" >&2; exit 2 ;;
esac

DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -n "${VLLM_RUNTIME_ENV:-}" ]]; then
    [[ -f "$VLLM_RUNTIME_ENV" ]] || { echo "runtime env not found: $VLLM_RUNTIME_ENV" >&2; exit 1; }
    # shellcheck disable=SC1090
    source "$VLLM_RUNTIME_ENV"
fi
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$HOME/venv/bin/python" ]]; then PYTHON="$HOME/venv/bin/python"; else PYTHON=python3; fi
fi
MODEL=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-BF16}
export PYTHON MODEL

PORT=${PORT:-8000}
BASE_URL=${BASE_URL:-http://127.0.0.1:${PORT}}
SESSION=${SESSION:-qwen36-validation}
HEALTH_TRIES=${HEALTH_TRIES:-120}
KEEP_SERVER=${KEEP_SERVER:-0}
STARTED=0
log() { printf '[validate] %s\n' "$*"; }
health() { curl --noproxy 127.0.0.1 -fsS -m 2 "$BASE_URL/health" >/dev/null 2>&1; }
stop_service() {
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    pkill -f 'vllm[.]entrypoints' 2>/dev/null || true
    for _ in $(seq 1 20); do
        pgrep -f 'vllm[.]entrypoints' >/dev/null 2>&1 || break
        sleep 1
    done
    rm -f "${TMPDIR:-/tmp}/vllm-external-validation-$(id -u).lock" 2>/dev/null || true
}
cleanup() {
    local status=$?
    if [[ "$STARTED" == "1" && "$KEEP_SERVER" != "1" ]]; then
        stop_service
        log "service stopped"
    fi
    exit "$status"
}
trap cleanup EXIT

start_service() {
    if health; then
        log "service already healthy: $BASE_URL"
        return 0
    fi
    command -v tmux >/dev/null || { echo "tmux is required to auto-start the service" >&2; return 1; }
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    local cmd="cd $(printf %q "$DIR") && "
    local name
    for name in PYTHON MODEL PORT BASE_URL HOST SERVED_MODEL CPU_CORES \
        MAX_MODEL_LEN MAX_NUM_BATCHED_TOKENS MAX_NUM_SEQS \
        VLLM_CPU_KVCACHE_SPACE VLLM_CPU_OMP_THREADS_BIND OMP_NUM_THREADS \
        VLLM_PACC VLLM_PACC_DEVICE_COUNT VLLM_PACC_DEVICE_BIND VLLM_PACC_FA \
        VLLM_PACC_MOE VLLM_PACC_MOE_MIN_TOKENS VLLM_PACC_MOE_DEVICE_ROWS \
        VLLM_PACC_MOE_OVERLAP VLLM_PACC_MOE_DIRECT_W2 \
        VLLM_PACC_MOE_HOST_HELPER VLLM_PACC_MOE_HELPER_MIN_TOKENS \
        VLLM_PACC_STATS VLLM_CPU_FFN_SINGLE_TOKEN VLLM_RVV_FFN_TOP8 \
        VLLM_RVV_FFN_SOFTMAX VLLM_RVV_FFN_SHARED_TEAM \
        VLLM_RVV_QWEN35_LAYER_DECODE VLLM_RVV_QWEN35_NATIVE_DECODE \
        VLLM_RVV_GDN_DECODE VLLM_RVV_BATCH_NATIVE_DECODE VLLM_RVV_OUTER_M1 \
        VLLM_CPU_ATTN_SPLIT_KV VLLM_EXPERIMENT_RVV_MOE_PRIMARY \
        VLLM_EXPERIMENT_RVV_GDN_LOSSLESS \
        VLLM_EXPERIMENT_RVV_ATTENTION_LOSSLESS \
        VLLM_EXPERIMENT_RVV_NORM_WORKSPACE \
        VLLM_EXPERIMENT_RVV_W2_LOSSLESS VLLM_EXPERIMENT_RVV_W13_LAYERS \
        VLLM_EXPERIMENT_RVV_LM_HEAD_LOSSLESS \
        GLIBC_TUNABLES MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_ \
        OPENBLAS_NUM_THREADS VLLM_VALIDATION_LOCK \
        PYTHONPATH LD_LIBRARY_PATH PATH PYTHONNOUSERSITE PYTHONDONTWRITEBYTECODE; do
        if [[ -v $name ]]; then
            cmd+="$(printf '%q ' "${name}=${!name}")"
        fi
    done
    cmd+="bash ./serve.sh > server.log 2>&1"
    tmux new-session -d -s "$SESSION" "$cmd"
    STARTED=1
    log "starting service in tmux session '$SESSION'; waiting for $BASE_URL/health"
    for i in $(seq 1 "$HEALTH_TRIES"); do
        if health; then
            log "server healthy after $((i * 2))s"
            return 0
        fi
        sleep 2
    done
    log "server failed to become healthy; see $DIR/server.log"
    return 1
}

start_service
export BASE_URL
rc=0
case "$cmd" in
    smoke)
        "$PYTHON" "$DIR/validate.py" bench smoke "$@" || rc=$?
        ;;
    cli)
        "$PYTHON" "$DIR/validate.py" cli "$@" || rc=$?
        ;;
    concurrency|concurrent)
        "$PYTHON" "$DIR/validate.py" concurrent "$@" || rc=$?
        ;;
    ppl)
        ppl_args=()
        [[ -n "${PPL_CHUNKS:-}" ]] && ppl_args+=("$PPL_CHUNKS")
        [[ -n "${CORPUS:-}" ]] && ppl_args+=(--corpus "$CORPUS")
        "$PYTHON" "$DIR/validate.py" ppl "${ppl_args[@]}" "$@" || rc=$?
        ;;
esac
exit "$rc"
