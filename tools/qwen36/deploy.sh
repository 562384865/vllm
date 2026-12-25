#!/usr/bin/env bash
# =============================================================================
# Qwen3.6 vLLM RISC-V / PACC environment deployment and build script
# =============================================================================
#
# Runs on the local workstation and drives the target board over SSH; stages
# can also run directly on the board with --on-target.
#
# Stages:
#   all      setup -> fetch -> patch -> build (default), then smoke if RUN_SMOKE=1
#   setup    install apt packages, Python venv and pip dependencies on target
#   fetch    clone/fetch VLLM_REPO at VLLM_REF and oneDNN v3.13 on target
#   patch    apply RISC-V/torch compatibility fixes and create torchvision stub
#   build    build vLLM CPU extension and decode helper .so files
#   rebuild  incremental C++/helper rebuild using build-riscv/
#   smoke    load model and generate 16 tokens
#
# Common overrides:
#   TARGET=b2p02                 SSH target (default b2p02)
#   VLLM_REPO=...                vLLM fork URL
#   VLLM_REF=qianwen3.6_35B      branch/tag/commit to deploy
#   VLLM_DIR=~/vllm              target source directory
#   ONEDNN_DIR=~/onednn          target oneDNN v3.13 directory
#   VENV=~/venv                  target Python venv
#   MODEL=~/models/Qwen3.6-35B-A3B-BF16
#   PACC_ROOT=~/pacc/unified     unified PACC library root with
#                                include/ and lib/libpacc_library.a
#                                (built by build_pacc_library.sh)
#   VLLM_PACC=1                  enable PACC (0 for RVV-only)
#   PROXY_URL=http://127.0.0.1:18080  target proxy; empty disables tunnel
#   RUN_SMOKE=0                  skip smoke test in all
#
# Notes:
#   - Target: Ubuntu riscv64 with passwordless sudo, 32 cores (b2p02/EVB2A).
#   - Torch comes from Ubuntu's python3-torch (no torch 2.14 riscv64 wheel).
#   - The unified address-space PACC library is linked statically into _C;
#     the board must have the matching PACC kernel driver loaded (no runnerd).
#   - Helper libraries liblmheadgreedy.so and libdecodeblocks.so are built
#     together with the vLLM extension.
# =============================================================================
set -euo pipefail

SELF=$(readlink -f "$0")
TARGET=${TARGET:-b2p02}
LOCAL_PROXY=${LOCAL_PROXY:-127.0.0.1:52345}
PROXY_URL=${PROXY_URL-http://127.0.0.1:18080}
VLLM_REPO=${VLLM_REPO:-https://github.com/562384865/vllm.git}
VLLM_REF=${VLLM_REF:-qianwen3.6_35B}
REMOTE_DIR='$HOME/.vllm-riscv'

# 在目标机上执行某个阶段，透传用户显式设置的环境变量。
remote_run() {
    local stage=$1
    local parts=("LANG=C.UTF-8")
    local name
    for name in PROXY_URL VLLM_REPO VLLM_REF VLLM_DIR VENV ONEDNN_DIR MODEL \
        VLLM_CPU_KVCACHE_SPACE VLLM_CPU_OMP_THREADS_BIND \
        VLLM_PACC PACC_ROOT CC; do
        if [ "${!name+x}" = x ]; then
            parts+=("$name=$(printf %q "${!name}")")
        fi
    done
    ssh "$TARGET" "env ${parts[*]} bash \"${REMOTE_DIR}/deploy.sh\" --on-target $stage"
}

# 把本脚本自身同步到目标机的固定路径，供远程阶段复用。
sync_self() {
    ssh "$TARGET" "mkdir -p \"${REMOTE_DIR}\""
    ssh "$TARGET" "cat > \"${REMOTE_DIR}/deploy.sh\"" <"$SELF"
}

# 在本地建立 SSH 反向隧道，把 LOCAL_PROXY 暴露给目标机。
start_tunnel() {
    [ -z "$PROXY_URL" ] && return 0
    if ssh -o BatchMode=yes -o ConnectTimeout=15 "$TARGET" \
        "ss -ltn 2>/dev/null | grep -q ':${PROXY_URL##*:} '"; then
        echo "proxy tunnel already up"
        return 0
    fi
    setsid nohup ssh -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
        -o BatchMode=yes -N -R "${PROXY_URL##*:}:${LOCAL_PROXY}" "$TARGET" \
        </dev/null >/tmp/vllm-riscv-tunnel.log 2>&1 &
    disown
    sleep 2
    echo "proxy tunnel: ${TARGET}:${PROXY_URL##*:} -> ${LOCAL_PROXY}"
}

# --------------------------------------------------------------------------
# Target stages
# --------------------------------------------------------------------------
# 安装系统包、创建 venv 并安装 Python 依赖（幂等，可重复执行）。
t_setup() {
    : "${VENV:=$HOME/venv}"
    command -v sudo >/dev/null || {
        echo "sudo is required on the target" >&2
        exit 1
    }
    sudo -n true 2>/dev/null || {
        echo "passwordless sudo is required on the target" >&2
        exit 1
    }

    local apt_proxy=()
    if [ -n "${PROXY_URL:-}" ]; then
        export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL"
        export HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
        apt_proxy=(-o Acquire::http::Proxy="$PROXY_URL" -o Acquire::https::Proxy="$PROXY_URL")
    fi

    # A wrong clock breaks apt signatures and TLS. Plain HTTP still returns a
    # Date header through the proxy.
    if [ -n "${PROXY_URL:-}" ] && command -v curl >/dev/null; then
        local http_date="" url
        for url in http://pypi.org/simple/ https://pypi.org/simple/; do
            http_date=$(curl -sI -x "$PROXY_URL" --max-time 15 "$url" \
                | tr -d '\r' | awk -F': ' 'tolower($1)=="date"{print $2; exit}')
            [ -n "$http_date" ] && break
        done
        if [ -n "$http_date" ]; then
            local epoch now skew
            epoch=$(date -d "$http_date" +%s 2>/dev/null || true)
            now=$(date +%s)
            if [ -n "$epoch" ]; then
                skew=$((epoch - now))
                [ "$skew" -lt 0 ] && skew=$((-skew))
                if [ "$skew" -gt 300 ]; then
                    echo "clock skew ${skew}s, setting system time"
                    sudo date -u -s "$(date -u -d "@$epoch" '+%Y-%m-%d %H:%M:%S')"
                fi
            fi
        fi
    fi

    # Some riscv64 images have a stale ubuntu-keyring and cannot verify the
    # -security repo; the other suites still update and are enough here.
    sudo apt-get "${apt_proxy[@]}" update || \
        echo "warning: apt update reported errors; continuing" >&2

    local required=(
        build-essential cmake ninja-build pkg-config
        python3 python3-pip python3-venv python3-dev
        numactl libnuma-dev libopenblas-dev
        librdmacm1 libibverbs1 libnl-3-200 libnl-route-3-200
        libjpeg-dev libpng-dev libwebp-dev
        python3-torch python3-numpy python3-pil python3-opencv
        python3-regex python3-uvloop python3-zmq python3-psutil
        python3-requests python3-tqdm python3-yaml python3-jsonschema
        python3-fastapi python3-uvicorn python3-pydantic python3-aiohttp
        python3-orjson python3-protobuf python3-cloudpickle python3-cachetools
        python3-einops python3-msgspec python3-cbor2 python3-ijson
        python3-tiktoken python3-safetensors python3-sentencepiece
        python3-huggingface-hub python3-wheel python3-packaging
        python3-typing-extensions python3-filelock python3-prometheus-client
        python3-watchfiles python3-setproctitle
    )
    sudo apt-get "${apt_proxy[@]}" install -y "${required[@]}"

    local optional=(
        python3-openai python3-anthropic python3-httpx python3-blake3
        python3-prometheus-fastapi-instrumentator
        python3-opentelemetry-sdk python3-opentelemetry-api
        python3-opentelemetry-exporter-otlp python3-requests-toolbelt
    )
    local available=() pkg
    for pkg in "${optional[@]}"; do
        apt-cache show "$pkg" >/dev/null 2>&1 && available+=("$pkg")
    done
    [ "${#available[@]}" -gt 0 ] && \
        sudo apt-get "${apt_proxy[@]}" install -y "${available[@]}"

    [ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"

    local pip="$VENV/bin/pip"
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    "$pip" install -q --upgrade pip
    "$pip" install -q "setuptools==78.1.1" wheel "setuptools-scm>=8" \
        "setuptools-rust>=1.9" semantic_version jinja2 typer

    "$pip" install -q "tokenizers==0.23.3" "safetensors==0.8.0"
    "$pip" install -q --no-deps "transformers==5.24.1"
    "$pip" install -q "huggingface_hub==2.6.0"
    "$pip" install -q --upgrade --no-deps regex
    "$pip" install -q pybase64 python-json-logger partial-json-parser \
        py-cpuinfo loguru astor pydantic-extra-types pycountry
    "$pip" install -q mcp
    "$pip" install -q "oss-harmony==0.0.12"
    "$pip" install -q --no-deps "openai==3.66.0"
    "$pip" install -q --no-deps "compressed-tensors==0.20.1" \
        "mistral_common==1.13.1" "depyf==0.20.0"

    "$VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__)
for mod in ("transformers", "tokenizers", "safetensors", "huggingface_hub"):
    m = __import__(mod)
    print(mod, getattr(m, "__version__", "?"))
PY
}

# 构建单 token decode 的可选 C helper（liblmheadgreedy.so / libdecodeblocks.so）。
build_decode_helpers() {
    : "${VLLM_DIR:=$HOME/vllm}"
    local out="$VLLM_DIR/vllm/v1/worker/cpu"
    local cc=${CC:-gcc}
    mkdir -p "$out"
    "$cc" -O3 -DRVV_TARGET_EVB2 -march=rv64gcv_zvbb_zvfbfwma -mabi=lp64d \
        -fopenmp -fPIC -shared -I "$VLLM_DIR/csrc/cpu/riscv" \
        "$VLLM_DIR/csrc/cpu/riscv/rvv_lm_head_greedy.c" -lm \
        -o "$out/liblmheadgreedy.so"
    "$cc" -O3 -fPIC -shared "$VLLM_DIR/vllm/v1/worker/cpu/libdecodeblocks.c" \
        -o "$out/libdecodeblocks.so"
}

# 拉取指定 commit 的 vLLM 和 oneDNN v3.13；已有源码时直接复用。
t_fetch() {
    : "${VLLM_DIR:=$HOME/vllm}"
    : "${ONEDNN_DIR:=$HOME/onednn}"
    if [ -n "${PROXY_URL:-}" ]; then
        export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL"
        export HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
    fi

    if [ -d "$VLLM_DIR/.git" ]; then
        if [ "$(git -C "$VLLM_DIR" rev-parse HEAD 2>/dev/null || true)" != "$VLLM_REF" ]; then
            git -C "$VLLM_DIR" fetch --depth 1 "$VLLM_REPO" "$VLLM_REF"
            git -C "$VLLM_DIR" checkout -q FETCH_HEAD
        fi
    elif [ -d "$VLLM_DIR" ] && [ -n "$(ls -A "$VLLM_DIR" 2>/dev/null)" ]; then
        echo "warning: $VLLM_DIR is not a git checkout; using it as-is" >&2
    else
        git clone "$VLLM_REPO" "$VLLM_DIR"
        git -C "$VLLM_DIR" checkout -q "$VLLM_REF"
    fi

    if [ ! -d "$ONEDNN_DIR/.git" ]; then
        git clone --depth 1 --branch v3.13 \
            https://github.com/oneapi-src/oneDNN.git "$ONEDNN_DIR"
    fi
    echo "vLLM:  $VLLM_DIR"
    echo "oneDNN: $ONEDNN_DIR"
}

# 应用 RISC-V / torch 2.9 兼容补丁（幂等），并生成 torchvision stub。
t_patch() {
    : "${VLLM_DIR:=$HOME/vllm}"
    : "${ONEDNN_DIR:=$HOME/onednn}"
    : "${VENV:=$HOME/venv}"

    VLLM_DIR="$VLLM_DIR" ONEDNN_DIR="$ONEDNN_DIR" python3 - <<'PY'
import os

vllm = os.environ["VLLM_DIR"]
onednn = os.environ["ONEDNN_DIR"]


def patch(path, old, new, marker):
    with open(path) as f:
        text = f.read()
    if marker in text:
        print("already patched:", path)
        return
    if old not in text:
        raise SystemExit(f"patch context not found in {path}")
    with open(path, "w") as f:
        f.write(text.replace(old, new, 1))
    print("patched:", path)


utils = os.path.join(vllm, "csrc/cpu/utils.hpp")
patch(
    utils,
    """inline int64_t get_available_l2_size() {
#if defined(__s390x__) || defined(__powerpc__)""",
    """inline int64_t get_available_l2_size() {
#if defined(__riscv)
  static int64_t size = []() {
    long sys_l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
    uint32_t l2_cache_size =
        sys_l2 > 0 ? static_cast<uint32_t>(sys_l2) : 256 * 1024;
    return static_cast<int64_t>(l2_cache_size) >> 1;
  }();
  return size;
#elif defined(__s390x__) || defined(__powerpc__)""",
    "#if defined(__riscv)\n  static int64_t size",
)

torch_utils = os.path.join(vllm, "vllm/utils/torch_utils.py")
patch(
    torch_utils,
    """if HAS_CUSTOM_CLASS:
    from torch._custom_class_base import CustomClassBase
else:
    from torch._opaque_base import OpaqueBase as CustomClassBase""",
    """if HAS_CUSTOM_CLASS:
    from torch._custom_class_base import CustomClassBase
else:
    try:
        from torch._opaque_base import OpaqueBase as CustomClassBase
    except ImportError:

        class CustomClassBase:  # type: ignore[no-redef]
            pass""",
    "class CustomClassBase:  # type: ignore[no-redef]",
)
patch(
    torch_utils,
    """else:
    from torch._library.opaque_object import register_opaque_type

    register_opaque_type(LayerName, typ="value", hoist=True)""",
    """else:
    try:
        from torch._library.opaque_object import register_opaque_type

        register_opaque_type(LayerName, typ="value", hoist=True)
    except ImportError:
        pass""",
    "register_opaque_type(LayerName, typ=\"value\", hoist=True)",
)

env_override = os.path.join(vllm, "vllm/env_override.py")
with open(env_override) as f:
    text = f.read()
if "_identity_compile" not in text:
    marker = "import torch\n"
    idx = text.rfind(marker)
    if idx == -1:
        raise SystemExit(f"patch context not found in {env_override}")
    shim = """

# torch < 2.14 (e.g. distro builds on RISC-V) cannot torch.compile on
# Python 3.14; replace the decorator with an eager no-op.
import sys as _sys
from packaging.version import Version as _Version

if _sys.version_info >= (3, 14) and _Version(torch.__version__.split("+")[0]) < _Version("2.14.0"):

    def _identity_compile(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    torch.compile = _identity_compile
"""
    text = text[: idx + len(marker)] + shim + text[idx + len(marker) :]
    with open(env_override, "w") as f:
        f.write(text)
    print("patched:", env_override)
else:
    print("already patched:", env_override)

onednn_cmake = os.path.join(onednn, "src/cpu/rv64/CMakeLists.txt")
patch(
    onednn_cmake,
    "add_library(${OBJ_LIB} OBJECT ${SOURCES})",
    """add_library(${OBJ_LIB} OBJECT ${SOURCES})

# GCC 15 ICEs (segfault) compiling rvv_brgemm_matmul.cpp at -O3; use -O1.
set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/rvv_brgemm_matmul.cpp
    PROPERTIES COMPILE_OPTIONS "-O1")""",
    "GCC 15 ICEs",
)
PY

    # Qwen3.5's multimodal path imports torchvision at module load. There is
    # no riscv64 torchvision for torch 2.9, so provide a text-only stub.
    if ! "$VENV/bin/python" -c "import torchvision" >/dev/null 2>&1; then
        local site_packages
        site_packages=$("$VENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
        "$VENV/bin/python" - "$site_packages" <<'PY'
import os
import sys

base = os.path.join(sys.argv[1], "torchvision")
os.makedirs(base + "/transforms/v2", exist_ok=True)
os.makedirs(base + "/io", exist_ok=True)

open(base + "/__init__.py", "w").write(
    '__version__ = "0.24.1"\nfrom . import io, transforms\n'
)
open(base + "/transforms/__init__.py", "w").write(
    '''from enum import IntEnum


class InterpolationMode(IntEnum):
    NEAREST = 0
    NEAREST_EXACT = 1
    BILINEAR = 2
    BICUBIC = 3
    BOX = 4
    HAMMING = 5
    LANCZOS = 6


from . import functional, v2  # noqa: E402,F401
'''
)
open(base + "/transforms/functional.py", "w").write(
    '''from . import InterpolationMode  # noqa: F401


def pil_to_tensor(image):
    raise NotImplementedError("torchvision stub: PIL backend only")


def resize(*args, **kwargs):
    raise NotImplementedError("torchvision stub")
'''
)
open(base + "/transforms/v2/__init__.py", "w").write(
    "from . import functional  # noqa: F401\n"
)
open(base + "/transforms/v2/functional.py", "w").write(
    '''from enum import IntEnum


class InterpolationMode(IntEnum):
    NEAREST = 0
    NEAREST_EXACT = 1
    BILINEAR = 2
    BICUBIC = 3
    BOX = 4
    HAMMING = 5
    LANCZOS = 6


def _stub(*args, **kwargs):
    raise NotImplementedError("torchvision stub: image transforms unavailable")


grayscale_to_rgb = _stub
to_dtype = _stub
pil_to_tensor = _stub
resize = _stub
normalize = _stub
pad = _stub
crop = _stub
center_crop = _stub
rgb_to_grayscale = _stub
get_dimensions = _stub
get_image_size = _stub
'''
)
open(base + "/io/__init__.py", "w").write(
    '''from enum import IntEnum


class ImageReadMode(IntEnum):
    UNCHANGED = 0
    GRAY = 1
    GRAY_ALPHA = 2
    RGB = 3
    RGB_ALPHA = 4


def decode_image(*args, **kwargs):
    raise NotImplementedError("torchvision stub")
'''
)
print("created torchvision stub in", base)
PY
    fi
}

# 探测硬件 RVV VLEN（vLLM 的 RVV kernel 仅支持 128/256）。
detect_vlen() {
    local tmp_c vlen
    tmp_c=$(mktemp /tmp/vlenb.XXXXXX.c)
    cat >"$tmp_c" <<'EOF'
#include <stdio.h>
int main(void) {
    unsigned long v;
    __asm__ volatile("csrr %0, vlenb" : "=r"(v));
    printf("%lu\n", v);
    return 0;
}
EOF
    gcc -march=rv64gcv "$tmp_c" -o "${tmp_c%.c}"
    vlen=$(( $("${tmp_c%.c}") * 8 ))
    rm -f "$tmp_c" "${tmp_c%.c}"
    [ "$vlen" -gt 256 ] && vlen=256
    echo "$vlen"
}

# 定位 GCC 的 libgomp.so 目录（CMake 在 RISC-V 上找不到 gomp）。
gomp_dir() {
    dirname "$(gcc -print-file-name=libgomp.so)"
}

# 增量重编 C++ 扩展：复用持久化 build-riscv 目录，只重编改动文件并拷贝 .so。
# 只改 Python 代码时不需要执行本阶段（editable 安装直接读取源码）。
t_rebuild() {
    : "${VLLM_DIR:=$HOME/vllm}"
    : "${ONEDNN_DIR:=$HOME/onednn}"
    : "${VENV:=$HOME/venv}"
    local build_dir="$VLLM_DIR/build-riscv"
    local vlen libgomp_dir
    vlen=$(detect_vlen)
    libgomp_dir=$(gomp_dir)
    if [ ! -f "$build_dir/build.ninja" ]; then
        local py_path
        py_path=$("$VENV/bin/python" -c 'import sys; print(":".join(p for p in sys.path if p))')
        pacc_args=()
        if [ "${VLLM_PACC:-1}" = "1" ]; then
            : "${PACC_ROOT:=$HOME/pacc/unified}"
            [ -f "$PACC_ROOT/lib/libpacc_library.a" ] || {
                echo "unified PACC library not found: $PACC_ROOT/lib/libpacc_library.a" >&2
                echo "build it with tools/qwen36/build_pacc_library.sh and install headers + lib/libpacc_library.a" >&2
                exit 1
            }
            pacc_args=(-DVLLM_PACC=ON -DPACC_ROOT="$PACC_ROOT")
        fi
        cmake -S "$VLLM_DIR" -B "$build_dir" -G Ninja \
            -DCMAKE_BUILD_TYPE=RelWithDebInfo \
            -DVLLM_TARGET_DEVICE=cpu \
            -DVLLM_PYTHON_EXECUTABLE="$VENV/bin/python3" \
            -DVLLM_PYTHON_PATH="$py_path" \
            -DFETCHCONTENT_BASE_DIR="$VLLM_DIR/.deps" \
            -DFETCHCONTENT_SOURCE_DIR_ONEDNN="$ONEDNN_DIR" \
            -DCMAKE_JOB_POOL_COMPILE:STRING=compile \
            -DCMAKE_JOB_POOLS:STRING=compile="$(nproc)" \
            -DVLLM_RVV_VLEN="$vlen" \
            -DCMAKE_LIBRARY_PATH="$libgomp_dir" \
            "${pacc_args[@]}"
    fi
    cmake --build "$build_dir" -j"$(nproc)" --target _C fs_io_C spinloop
    cp -f "$build_dir/_C.abi3.so" "$build_dir/fs_io_C.abi3.so" \
        "$build_dir/spinloop.abi3.so" "$VLLM_DIR/vllm/"
    build_decode_helpers
    echo "rebuilt: $VLLM_DIR/vllm/_C.abi3.so"
}

# 探测 VLEN，配置 oneDNN/RVV 并编译 vLLM CPU 扩展。
t_build() {
    : "${VLLM_DIR:=$HOME/vllm}"
    : "${ONEDNN_DIR:=$HOME/onednn}"
    : "${VENV:=$HOME/venv}"
    if [ -n "${PROXY_URL:-}" ]; then
        export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL"
        export HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
    fi

    local vlen libgomp_dir
    vlen=$(detect_vlen)
    libgomp_dir=$(gomp_dir)
    echo "RVV VLEN=$vlen"

    export VLLM_TARGET_DEVICE=cpu
    export VLLM_VERSION_OVERRIDE="0.0.0.dev0+cpu"
    export FETCHCONTENT_SOURCE_DIR_ONEDNN="$ONEDNN_DIR"
    export CMAKE_ARGS="-DVLLM_RVV_VLEN=${vlen} -DCMAKE_LIBRARY_PATH=${libgomp_dir}"
    if [ "${VLLM_PACC:-1}" = "1" ]; then
        : "${PACC_ROOT:=$HOME/pacc/unified}"
        [ -f "$PACC_ROOT/lib/libpacc_library.a" ] || {
            echo "unified PACC library not found: $PACC_ROOT/lib/libpacc_library.a" >&2
            echo "build it with tools/qwen36/build_pacc_library.sh and install headers + lib/libpacc_library.a" >&2
            exit 1
        }
        [ -f "$PACC_ROOT/include/pacc_matmul.h" ] || {
            echo "unified PACC headers not found under $PACC_ROOT/include" >&2
            exit 1
        }
        export CMAKE_ARGS="$CMAKE_ARGS -DVLLM_PACC=ON -DPACC_ROOT=$PACC_ROOT"
    fi
    # The optional Rust frontend is unused by the Python API and fails on
    # riscv64 with vendored native-tls; make it fail fast.
    export CARGO=/bin/false

    cd "$VLLM_DIR"
    "$VENV/bin/pip" install -e . --no-build-isolation --no-deps -v
    build_decode_helpers
}

# 冒烟测试：加载模型并生成 16 token；模型不存在时自动跳过。
t_smoke() {
    : "${VENV:=$HOME/venv}"
    : "${MODEL:=$HOME/models/Qwen3.6-35B-A3B-BF16}"
    [ -e "$MODEL" ] || {
        echo "model not found at $MODEL; skipping smoke test" >&2
        return 0
    }
    export MODEL VLLM_USE_LAYERNAME=0 VLLM_TARGET_DEVICE=cpu
    export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-8}"
    export VLLM_CPU_OMP_THREADS_BIND="${VLLM_CPU_OMP_THREADS_BIND:-0-$(( $(nproc) - 1 ))}"
    local py
    py=$(mktemp /tmp/vllm-smoke.XXXXXX.py)
    cat >"$py" <<'PY'
import os

from vllm import LLM, SamplingParams


def main():
    llm = LLM(
        model=os.environ["MODEL"],
        max_model_len=4096,
        dtype="bfloat16",
        enforce_eager=True,
        trust_remote_code=True,
        disable_log_stats=False,
    )
    out = llm.generate(
        ["The quick brown fox"], SamplingParams(max_tokens=16, temperature=0)
    )
    print("OUTPUT:", out[0].outputs[0].text)


if __name__ == "__main__":
    main()
PY
    cd /tmp
    "$VENV/bin/python" "$py"
    rm -f "$py"
}

# 目标机上的完整部署流水线：安装→拉源码→补丁→编译。
t_all() {
    t_setup
    t_fetch
    t_patch
    t_build
}

# --------------------------------------------------------------------------
# 分发：目标机分支（--on-target）与本地分支
# --------------------------------------------------------------------------
if [ "${1:-}" = "--on-target" ]; then
    stage=${2:-all}
    case "$stage" in
        setup) t_setup ;;
        fetch) t_fetch ;;
        patch) t_patch ;;
        build) t_build ;;
        rebuild) t_rebuild ;;
        smoke) t_smoke ;;
        all) t_all ;;
        *) echo "unknown target stage: $stage" >&2; exit 2 ;;
    esac
    exit 0
fi

# 本地分支：建隧道、同步自身、远程执行流水线。
stage=${1:-all}
case "$stage" in
    all)
        start_tunnel
        sync_self
        remote_run all
        if [ "${RUN_SMOKE:-1}" = "1" ]; then
            remote_run smoke
        fi
        ;;
    setup|fetch|patch|build|rebuild|smoke)
        start_tunnel
        sync_self
        remote_run "$stage"
        ;;
    *)
        echo "usage: $0 [all|setup|fetch|patch|build|rebuild|smoke]" >&2
        exit 2
        ;;
esac
