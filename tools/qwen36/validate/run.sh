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
    tmux new-session -d -s "$SESSION" \
        "cd '$DIR' && PORT='$PORT' PYTHON='$PYTHON' MODEL='$MODEL' VLLM_CPU_KVCACHE_SPACE='${VLLM_CPU_KVCACHE_SPACE:-16}' VLLM_CPU_OMP_THREADS_BIND='${VLLM_CPU_OMP_THREADS_BIND:-0-31}' OMP_NUM_THREADS='${OMP_NUM_THREADS:-32}' bash ./serve.sh > server.log 2>&1"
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
