#!/usr/bin/env bash
# Build the PIC unified-address-space PACC static library used by vLLM RISC-V.
#
# Requires:
#   LLAMA_LIBRARY_DIR  llama-library checkout at 1905175 with
#                      patches/llama-library-unified-async.patch applied
#   PACC_RUNTIME_DIR   unified_addr_space/runtime/pacc checkout at f78a643
#   OUT                output directory (default: current directory)
#   CLANG / AR         RISC-V-capable clang and archiver
#
# Output: libpacc_library_pic.a and pacc_matmul.h
set -euo pipefail

LLAMA=${LLAMA:-${LLAMA_LIBRARY_DIR:-}}
RT=${RT:-${PACC_RUNTIME_DIR:-}}
OUT=${OUT:-$PWD}
CLANG=${CLANG:-${CC:-clang}}
if [[ -z "${AR:-}" ]]; then
    if command -v llvm-ar >/dev/null 2>&1; then
        AR=$(command -v llvm-ar)
    elif command -v riscv64-unknown-linux-gnu-ar >/dev/null 2>&1; then
        AR=$(command -v riscv64-unknown-linux-gnu-ar)
    else
        AR=ar
    fi
fi

: "${LLAMA:?set LLAMA_LIBRARY_DIR to the llama-library checkout}"
: "${RT:?set PACC_RUNTIME_DIR to unified_addr_space/runtime/pacc}"
[[ -f "$LLAMA/src/pacc_library.c" ]] || { echo "missing $LLAMA/src/pacc_library.c" >&2; exit 1; }
[[ -f "$RT/src/pacc_control.c" ]] || { echo "missing $RT/src/pacc_control.c" >&2; exit 1; }

mkdir -p "$OUT"
cd "$OUT"
BASE="-fPIC -O3 -g0 -menable-experimental-extensions -march=rv64imafdcv_zicbom_zicboz_zicntr_zicond_zic64b_zicbop_ziccamoa_ziccif_ziccrse_zicsr_zifencei_zihintntl_zihintpause_zihpm_zimop_za64rs_za128rs_zawrs_zfa_zfbfmin_zfh_zca_zcb_zcd_zcmop_zba_zbb_zbs_zkr_zkt_zvbb_zvfbfmin_zvfbfwma_zvfh_zvkb_zvkt -mabi=lp64d"
XSF="-march=rv64imafdcv_zicbom_zicboz_zicntr_zicond_zic64b_zicbop_ziccamoa_ziccif_ziccrse_zicsr_zifencei_zihintntl_zihintpause_zihpm_zimop_za64rs_za128rs_zawrs_zfa_zfbfmin_zfh_zca_zcb_zcd_zcmop_zba_zbb_zbs_zkr_zkt_zvbb_zvfbfmin_zvfbfwma_zvfh_zvkb_zvkt_xsfvfexpa_xsfvfexp16e_xsfvfexp32e_xsfvfbfexp16e_xsfmmbase_xsfmm32a16f_xsfmm64t"
WARN="-std=gnu11 -Wall -Wextra -Werror -Wno-cast-function-type-mismatch -Wno-missing-field-initializers"

"$CLANG" $BASE $WARN -I"$LLAMA/include" -c "$LLAMA/src/pacc_library.c" -o pacc_library.o
for f in pacc_gemm pacc_ops pacc_run; do
    "$CLANG" $BASE $WARN -Wno-sign-compare $XSF -I"$LLAMA/include" -c "$LLAMA/src/$f.c" -o "$f.o"
done
"$CLANG" $BASE $WARN -fvisibility=hidden -I"$RT/include" -c "$RT/src/pacc_control.c" -o pacc_control.o
for f in pacc_console pacc_asio; do
    "$CLANG" $BASE $WARN -fvisibility=hidden $XSF -I"$RT/include" -c "$RT/src/$f.c" -o "$f.o"
done
for f in memcpy memmove memset; do
    "$CLANG" $BASE $XSF -I"$RT/include" -c "$RT/src/$f.S" -o "mem_$f.o"
done
"$AR" rcs libpacc_library_pic.a pacc_library.o pacc_gemm.o pacc_ops.o pacc_run.o \
    pacc_control.o pacc_console.o pacc_asio.o mem_memcpy.o mem_memmove.o mem_memset.o
cp -f "$LLAMA/include/pacc_matmul.h" pacc_matmul.h
sha256sum libpacc_library_pic.a pacc_matmul.h
