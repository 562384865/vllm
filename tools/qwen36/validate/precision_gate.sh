#!/usr/bin/env bash
# Precision gate: compare VLLM_PACC_FA=1 (PACC FlashAttention) with
# VLLM_PACC_FA=0 (CPU attention) using greedy tokens, PPL, and long CLI.
#
# Usage:
#   precision_gate.sh [all|greedy|ppl|cli]
#
# Environment:
#   MODEL, PYTHON, VLLM_RUNTIME_ENV, VLLM_RUNTIME_DIR
#   LONG_LEN=16384, LONG_TOKENS=32, KV_CACHE_MIB=16384
#   LONG_PROMPT=tools/qwen36/validate/data/long_prompt.txt
#   CORPUS=$HOME/models/wikitext-2-raw/wiki.test.raw
#   PPL_CHUNKS=4, PPL_TOL=0.05
#   CLI_TOKENS=64, PORT=18085, RESULTS_DIR=...
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    sed -n '2,17p' "$0"
    exit 0
fi

MODE=${1:-all}
if (( $# )); then shift; fi
case "$MODE" in
    all|greedy|ppl|cli) ;;
    *) echo "unknown mode: $MODE (expected all|greedy|ppl|cli)" >&2; exit 2 ;;
esac

DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$DIR/../.." && pwd)
REPO_ROOT=$(cd -- "$ROOT/../.." && pwd)
BENCH="$DIR/../bench/offline.sh"
RUN="$DIR/run.sh"
RESULTS_DIR=${RESULTS_DIR:-$DIR/results/precision-gate-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$RESULTS_DIR"

MODEL=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-BF16}
EVB2_MODEL_DIR=${EVB2_MODEL_DIR:-$MODEL}
export MODEL EVB2_MODEL_DIR
LONG_LEN=${LONG_LEN:-16384}
LONG_TOKENS=${LONG_TOKENS:-32}
KV_CACHE_MIB=${KV_CACHE_MIB:-16384}
LONG_PROMPT=${LONG_PROMPT:-$DIR/data/long_prompt.txt}
CORPUS=${CORPUS:-$HOME/models/wikitext-2-raw/wiki.test.raw}
PPL_CHUNKS=${PPL_CHUNKS:-4}
PPL_TOL=${PPL_TOL:-0.05}
CLI_TOKENS=${CLI_TOKENS:-64}
PORT=${PORT:-18085}

if [[ -n "${VLLM_RUNTIME_ENV:-}" ]]; then
    [[ -f "$VLLM_RUNTIME_ENV" ]] || { echo "runtime env not found: $VLLM_RUNTIME_ENV" >&2; exit 1; }
    # shellcheck disable=SC1090
    source "$VLLM_RUNTIME_ENV"
fi
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$HOME/venv/bin/python" ]]; then PYTHON="$HOME/venv/bin/python"; else PYTHON=python3; fi
fi
export PYTHON

log() { printf '[precision-gate] %s\n' "$*"; }
fail() { log "FAIL: $*"; exit 1; }

run_greedy() {
    log "greedy: PACC-FA on/off, input=$LONG_LEN output=$LONG_TOKENS"
    local max_len=$((LONG_LEN + LONG_TOKENS + 2))
    local common=(--greedy --max-model-len "$max_len" \
        --max-num-batched-tokens "$max_len" --max-num-scheduled-tokens "$max_len" \
        --kv-cache-mib "$KV_CACHE_MIB" \
        --case "1,$LONG_LEN,$LONG_TOKENS")
    local fa out
    for fa in 1 0; do
        out="$RESULTS_DIR/greedy-fa${fa}.jsonl"
        rm -f "$out"
        VLLM_PACC_FA="$fa" bash "$BENCH" "${common[@]}" --output-jsonl "$out" \
            >"$RESULTS_DIR/greedy-fa${fa}.log" 2>&1 || {
                tail -40 "$RESULTS_DIR/greedy-fa${fa}.log" >&2
                fail "greedy run failed for VLLM_PACC_FA=$fa"
            }
    done
    "$PYTHON" - "$RESULTS_DIR/greedy-fa1.jsonl" "$RESULTS_DIR/greedy-fa0.jsonl" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

def load(path):
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines:
        raise SystemExit(f"empty result: {path}")
    return json.loads(lines[-1])

on, off = load(sys.argv[1]), load(sys.argv[2])
a, b = on.get("token_ids"), off.get("token_ids")
if not a or not b:
    raise SystemExit("missing token_ids in greedy result")
ha = hashlib.sha256(json.dumps(a).encode()).hexdigest()
hb = hashlib.sha256(json.dumps(b).encode()).hexdigest()
print(f"greedy token hash FA=1: {ha}")
print(f"greedy token hash FA=0: {hb}")
if a != b:
    raise SystemExit("greedy token mismatch between PACC FA and CPU attention")
print("PASS greedy exact token IDs match")
PY
}

run_ppl() {
    [[ -f "$CORPUS" ]] || fail "PPL corpus not found: $CORPUS (set CORPUS=...)"
    log "PPL: chunks=$PPL_CHUNKS corpus=$CORPUS"
    local fa out
    for fa in 1 0; do
        out="$RESULTS_DIR/ppl-fa${fa}.json"
        rm -f "$out"
        VLLM_PACC_FA="$fa" PORT="$PORT" SESSION="precision-ppl-${fa}" \
            PPL_CHUNKS="$PPL_CHUNKS" CORPUS="$CORPUS" \
            bash "$RUN" ppl --output "$out" \
            >"$RESULTS_DIR/ppl-fa${fa}.log" 2>&1 || {
                tail -40 "$RESULTS_DIR/ppl-fa${fa}.log" >&2
                fail "PPL run failed for VLLM_PACC_FA=$fa"
            }
    done
    "$PYTHON" - "$RESULTS_DIR/ppl-fa1.json" "$RESULTS_DIR/ppl-fa0.json" "${PPL_TOL}" <<'PY'
import json
import sys
from pathlib import Path

on = json.loads(Path(sys.argv[1]).read_text())
off = json.loads(Path(sys.argv[2]).read_text())
tol = float(sys.argv[3])
a, b = float(on["ppl"]), float(off["ppl"])
diff = abs(a - b)
print(f"PPL FA=1: {a:.9f}")
print(f"PPL FA=0: {b:.9f}")
print(f"PPL abs diff: {diff:.9f} (tol {tol})")
if diff > tol:
    raise SystemExit("PPL difference exceeds tolerance")
print("PASS PPL within tolerance")
PY
}

run_cli() {
    [[ -f "$LONG_PROMPT" ]] || fail "long prompt not found: $LONG_PROMPT"
    log "CLI long: prompt=$LONG_PROMPT tokens=$CLI_TOKENS"
    local fa out
    for fa in 1 0; do
        out="$RESULTS_DIR/cli-fa${fa}.json"
        rm -f "$out"
        VLLM_PACC_FA="$fa" PORT="$PORT" SESSION="precision-cli-${fa}" \
            bash "$RUN" cli long --long-prompt "$LONG_PROMPT" \
            --max-tokens "$CLI_TOKENS" --output "$out" \
            >"$RESULTS_DIR/cli-fa${fa}.log" 2>&1 || {
                tail -40 "$RESULTS_DIR/cli-fa${fa}.log" >&2
                fail "CLI run failed for VLLM_PACC_FA=$fa"
            }
    done
    "$PYTHON" - "$RESULTS_DIR/cli-fa1.json" "$RESULTS_DIR/cli-fa0.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

def tokens(path):
    data = json.loads(Path(path).read_text())
    messages = data.get("messages") or []
    return [m.get("token_ids") for m in messages]

a, b = tokens(sys.argv[1]), tokens(sys.argv[2])
if not a or any(x is None for x in a) or not b or any(x is None for x in b):
    raise SystemExit("missing CLI token_ids in result JSON")
ha = hashlib.sha256(json.dumps(a).encode()).hexdigest()
hb = hashlib.sha256(json.dumps(b).encode()).hexdigest()
print(f"CLI token hash FA=1: {ha}")
print(f"CLI token hash FA=0: {hb}")
if a != b:
    raise SystemExit("long CLI token mismatch between PACC FA and CPU attention")
print("PASS long CLI token IDs match")
PY
}

log "results: $RESULTS_DIR"
case "$MODE" in
    all)
        run_greedy
        run_ppl
        run_cli
        ;;
    greedy) run_greedy ;;
    ppl) run_ppl ;;
    cli) run_cli ;;
esac
log "PASS precision gate ($MODE)"
