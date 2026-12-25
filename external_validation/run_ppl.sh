#!/usr/bin/env bash
# One-click PPL validation: starts the service if needed, then runs ppl.sh.
# Env: PPL_CHUNKS=4 (0=full corpus), CORPUS=..., DEPLOY=1, RESTART_SERVER=0
set -euo pipefail
NAME=ppl
PPL_CHUNKS=${PPL_CHUNKS:-4}
DIR=${DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
if [[ -z "${CORPUS:-}" ]]; then
    if [[ -f "$DIR/wiki.test.raw" ]]; then
        CORPUS="$DIR/wiki.test.raw"
    elif [[ -f "$DIR/data/wiki.test.raw" ]]; then
        CORPUS="$DIR/data/wiki.test.raw"
    fi
fi
RUNTIME_ENV=${RUNTIME_ENV:-$HOME/.vllm-riscv/runtime.4TTQ1sh8/runtime.env}
RUNTIME_DIR=${RUNTIME_DIR:-/home/ubuntu/vllm-decode-tail.D7QLASXC/bf16-lossless-bandwidth/primary-shared-opt/runtime}
RUNTIME_SO=${RUNTIME_SO:-/home/ubuntu/pacc-upgrade-45/r48-final.so}
START_SCRIPT=${START_SCRIPT:-$HOME/start-shared-validation.sh}
PORT=${PORT:-18085}
BASE_URL=${BASE_URL:-http://127.0.0.1:${PORT}}
SESSION=${SESSION:-val}
DEPLOY=${DEPLOY:-1}
RESTART_SERVER=${RESTART_SERVER:-0}
STOP_AFTER=${STOP_AFTER:-0}
HEALTH_TRIES=${HEALTH_TRIES:-120}
AUTO_STOP=${AUTO_STOP:-1}
PACC_ROWS=${VLLM_PACC_MOE_DEVICE_ROWS:-24}
KV_GB=${VLLM_CPU_KVCACHE_SPACE:-16}
STARTED_SERVER=0
log() { printf '[%s] %s\n' "$NAME" "$*"; }
health() { curl --noproxy 127.0.0.1 -fsS -m 2 "$BASE_URL/health" >/dev/null 2>&1; }
stop_service() {
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    pkill -f 'vllm[.]entrypoints' 2>/dev/null || true
    for _ in $(seq 1 20); do
        pgrep -f 'vllm[.]entrypoints' >/dev/null 2>&1 || break
        sleep 1
    done
    rm -f "/tmp/vllm-external-validation-$(id -u).lock" 2>/dev/null || true
}
cleanup() {
    local status=$?
    if [[ "$STOP_AFTER" == "1" || ( "$AUTO_STOP" == "1" && "$STARTED_SERVER" == "1" ) ]]; then
        stop_service
        log "service stopped on exit"
    elif [[ "$STARTED_SERVER" == "1" ]]; then
        log "service left running (AUTO_STOP=$AUTO_STOP)"
    fi
    exit "$status"
}
trap cleanup EXIT
start_service() {
    if health && [[ "$RESTART_SERVER" != "1" ]]; then
        log "service already healthy: $BASE_URL"
        return 0
    fi
    stop_service
    if [[ "$DEPLOY" == "1" && -f "$RUNTIME_SO" && -d "$RUNTIME_DIR/vllm" ]]; then
        cp "$RUNTIME_SO" "$RUNTIME_DIR/vllm/_C.abi3.so"
        log "deployed $(sha256sum "$RUNTIME_DIR/vllm/_C.abi3.so" | awk '{print $1}') <- $RUNTIME_SO"
    fi
    if [[ -f "$START_SCRIPT" ]]; then
        tmux new-session -d -s "$SESSION" \
            "VLLM_PACC_MOE_DEVICE_ROWS=$PACC_ROWS VLLM_CPU_KVCACHE_SPACE=$KV_GB $START_SCRIPT"
    else
        [[ -f "$DIR/serve.sh" ]] || { log "missing $DIR/serve.sh"; return 1; }
        tmux new-session -d -s "$SESSION" \
            "cd '$DIR' && PORT=$PORT PYTHON='$PYTHON' MODEL='${MODEL:-}' VLLM_PACC_MOE_DEVICE_ROWS=$PACC_ROWS VLLM_CPU_KVCACHE_SPACE=$KV_GB bash ./serve.sh > server.log 2>&1"
    fi
    STARTED_SERVER=1
    log "started server tmux session '$SESSION'; waiting for $BASE_URL/health"
    for i in $(seq 1 "$HEALTH_TRIES"); do
        if health; then
            log "server health OK after $((i * 2))s"
            return 0
        fi
        sleep 2
    done
    log "server failed to become healthy; see $DIR/server.log"
    return 1
}

if [[ -f "$RUNTIME_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$RUNTIME_ENV"
fi
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$HOME/venv/bin/python" ]]; then PYTHON="$HOME/venv/bin/python"; else PYTHON=python3; fi
fi
export PYTHON
[[ -z "${MODEL:-}" ]] || export MODEL
export BASE_URL
start_service
rc=0
PPL_ARGS=("$PPL_CHUNKS")
[[ -n "${CORPUS:-}" ]] && PPL_ARGS+=(--corpus "$CORPUS")
( cd "$DIR" && bash ./ppl.sh "${PPL_ARGS[@]}" "$@" ) || rc=$?
exit "$rc"
