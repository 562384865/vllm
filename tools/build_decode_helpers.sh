#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Build the optional RISC-V decode helper libraries next to their Python loaders.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/vllm/v1/worker/cpu"}
cc=${CC:-gcc}
mkdir -p "$out"

"$cc" -O3 -DRVV_TARGET_EVB2 -march=rv64gcv_zvbb_zvfbfwma -mabi=lp64d -fopenmp -fPIC -shared \
    -I "$root/csrc/cpu/riscv" \
    "$root/csrc/cpu/riscv/rvv_lm_head_greedy.c" -lm \
    -o "$out/liblmheadgreedy.so"
"$cc" -O3 -fPIC -shared \
    "$root/vllm/v1/worker/cpu/libdecodeblocks.c" \
    -o "$out/libdecodeblocks.so"
