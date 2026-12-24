#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Clean-environment EVB2A deployment wrapper around deploy-b2p02.sh.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export TARGET=${TARGET:-evb2a-m1}
export MODEL=${MODEL:-/home/ubuntu/wuhuadi/bw-qwen36-single-20261224T023204Z-l5H0LJ/backup/Qwen/Qwen3___6-35B-A3B}
export VLLM_PACC=${VLLM_PACC:-1}
export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-16}
export VLLM_CPU_OMP_THREADS_BIND=${VLLM_CPU_OMP_THREADS_BIND:-0-31}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-32}
exec "$root/tools/deploy-b2p02.sh" "$@"
