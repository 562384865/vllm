#!/usr/bin/env bash
# =============================================================================
# vLLM CPU 后端 RISC-V / b2p02 一键部署脚本（单文件，无其他依赖文件）
# =============================================================================
#
# 功能
#   本脚本在本地工作站执行，依次完成：
#     1. 建反向代理隧道（让目标机能访问 PyPI/GitHub/apt）
#     2. 把本脚本自身同步到目标机 ~/.vllm-riscv/deploy.sh
#     3. 目标机安装工具链 / apt 依赖 / Python venv / pip 依赖
#     4. clone 指定 commit 的 vLLM 和 oneDNN v3.13
#     5. 打 RISC-V / torch 2.9 兼容补丁（脚本内联，可重复执行）
#     6. 探测 VLEN 并编译 vLLM CPU 扩展
#     7. 可选：加载 Qwen3.6-35B-A3B-BF16 做冒烟测试 / 基准测试
#
# 用法（在本地工作站执行）
#   ./deploy-b2p02.sh               # 一键：隧道→同步→安装→拉源码→补丁→编译→冒烟
#   RUN_SMOKE=0 ./deploy-b2p02.sh   # 只部署，不加载模型
#   RUN_BENCH=1 ./deploy-b2p02.sh   # 部署 + 冒烟 + 基准
#   ./deploy-b2p02.sh build         # 单独重跑某阶段
#   ./deploy-b2p02.sh rebuild       # 改完 C++ 内核后增量重编
#   ./deploy-b2p02.sh smoke
#   ./deploy-b2p02.sh bench
#   TARGET=b2p01 PROXY_URL= RUNTIME_ARCHIVE=/path/on/board/runtime.tar.zst \
#       RUNTIME_SOURCE=home/ubuntu/checkout RUNTIME_OVERLAY=home/ubuntu/stage \
#       ./deploy-b2p02.sh runtime
#   可用阶段：setup | fetch | patch | patches | build | rebuild | runtime | smoke | bench | all（默认）
#   PATCH_DIR=/path/to/patches ./deploy-b2p02.sh patches  # 应用功能补丁
#
# 修改代码后如何重编
#   - 只改 Python（vllm/**.py）：不需要编译；editable 安装直接读取源码，
#     重启进程即可。
#   - 改 C++ 内核（csrc/**）：./deploy-b2p02.sh rebuild
#     使用持久化 build-riscv 目录，只重编改动文件并拷贝 .so，首次会慢一些。
#   - 改了 CMake/依赖配置：删除目标机 ~/vllm/build-riscv 后重跑 rebuild，
#     或直接跑 ./deploy-b2p02.sh build。
#
# 可覆盖的环境变量
#   TARGET                  目标 SSH 主机，默认 b2p02
#   LOCAL_PROXY             本地代理 host:port，默认 127.0.0.1:52345
#   PROXY_URL               目标机看到的代理地址，默认 http://127.0.0.1:18080
#                           目标机可直连外网时用 PROXY_URL= 关闭隧道和代理
#   VLLM_REF                部署的 vLLM commit，默认 f8269cf4d0...
#   VLLM_DIR / ONEDNN_DIR   目标机源码目录，默认 ~/vllm、~/onednn
#   VENV                    目标机 venv，默认 ~/venv
#   MODEL                   模型目录，默认 ~/models/Qwen3.6-35B-A3B-BF16
#   VLLM_CPU_KVCACHE_SPACE  冒烟/基准的 KV cache GiB，默认 8
#   VLLM_CPU_OMP_THREADS_BIND  OMP 绑核，默认 0-(nproc-1)
#   RUN_SMOKE               默认 1；RUN_BENCH 默认 0
#   RUNTIME_ARCHIVE         板端已传输的离线运行包，同目录含 bundle.sha256
#   RUNTIME_SOURCE         包内含 vllm/ 的源码路径
#   RUNTIME_OVERLAY        包内的已验证扩展及 Python 覆盖文件路径
#   RUNTIME_VENV           包内 venv 路径，默认 home/ubuntu/venv
#   RUNTIME_WHEELS         可选，板端离线 wheel 目录
#
# 前提与说明
#   - 目标机：Ubuntu 26.04 riscv64，32 核（已验证 b2p02 / SiFive FU900）。
#   - 目标机需免密 sudo；默认经本地代理上网。
#   - 官方没有 torch 2.14 的 riscv64 wheel，因此使用 Ubuntu 的 torch 2.9.1。
#   - 兼容补丁（t_patch 内联）：
#       csrc/cpu/utils.hpp          RISC-V 用 sysconf 获取 L2，规避 torch 2.14 API
#       vllm/utils/torch_utils.py   torch._opaque_base / register_opaque_type 降级
#       vllm/env_override.py        torch<2.14 + Py3.14 时 torch.compile 降级为 no-op
#       oneDNN rv64 CMakeLists      rvv_brgemm_matmul.cpp 加 -O1，规避 GCC 15 ICE
#   - transformers 的 Qwen2-VL processor 会 import torchvision；riscv 无对应
#     wheel，脚本会生成一个仅支持文本推理的最小 torchvision stub。
#   - 编译时设置 CARGO=/bin/false，跳过可选的 Rust 前端（riscv64 上会失败）。
#   - 模型不存在时 smoke/bench 自动跳过。
#   - 已在 b2p02 验证：编译成功（0.0.0.dev0+cpu），冒烟输出
#     "The quick brown fox jumps over the lazy dog"。
#
# 脚本本身会被复制到目标机并以 --on-target 参数执行；本地和目标机共用同一份
# 代码，不需要其他脚本或补丁文件。
# =============================================================================
set -euo pipefail

SELF=$(readlink -f "$0")
TARGET=${TARGET:-b2p02}
LOCAL_PROXY=${LOCAL_PROXY:-127.0.0.1:52345}
PROXY_URL=${PROXY_URL-http://127.0.0.1:18080}
VLLM_REF=${VLLM_REF:-f8269cf4d07166645b5459355a57c35d53543fac}
REMOTE_DIR='$HOME/.vllm-riscv'
PATCH_DIR=${PATCH_DIR:-}

# 在目标机上执行某个阶段，透传用户显式设置的环境变量。
remote_run() {
    local stage=$1
    local parts=("LANG=C.UTF-8")
    local name
    for name in PROXY_URL VLLM_REF VLLM_DIR VENV ONEDNN_DIR MODEL \
        VLLM_CPU_KVCACHE_SPACE VLLM_CPU_OMP_THREADS_BIND \
        VLLM_PACC PACC_ROOT RUNTIME_ARCHIVE RUNTIME_SOURCE RUNTIME_OVERLAY \
        RUNTIME_VENV RUNTIME_WHEELS; do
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

# 把本地功能补丁目录同步到目标机，供 patches/all 阶段应用。
sync_patches() {
    [ -n "${PATCH_DIR:-}" ] || return 0
    [ -d "$PATCH_DIR" ] || {
        echo "patch directory not found: $PATCH_DIR" >&2
        return 1
    }
    ssh "$TARGET" "rm -rf \"${REMOTE_DIR}/patches\" && mkdir -p \"${REMOTE_DIR}/patches\""
    tar -C "$PATCH_DIR" -cf - . | ssh "$TARGET" "tar -C \"${REMOTE_DIR}/patches\" -xf -"
    echo "patches uploaded to ${TARGET}:${REMOTE_DIR}/patches"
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
        rustc cargo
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

# 在私有目录部署经过校验的板端快照，供外部验证和同构板复测。
t_runtime() {
    : "${RUNTIME_ARCHIVE:?Set RUNTIME_ARCHIVE to the archive on the board}"
    : "${RUNTIME_SOURCE:?Set RUNTIME_SOURCE to the source path within the archive}"
    : "${RUNTIME_OVERLAY:?Set RUNTIME_OVERLAY to the overlay path within the archive}"
    : "${RUNTIME_VENV:=home/ubuntu/venv}"

    local checksum expected actual runtime source_dir overlay python site_packages target file
    checksum="$(dirname "$RUNTIME_ARCHIVE")/bundle.sha256"
    read -r expected _ < "$checksum"
    actual=$(sha256sum "$RUNTIME_ARCHIVE")
    if [[ ${actual%% *} != "$expected" ]]; then
        echo "Runtime archive checksum mismatch: $RUNTIME_ARCHIVE" >&2
        return 1
    fi
    mkdir -p "$HOME/.vllm-riscv"
    runtime=$(mktemp -d "$HOME/.vllm-riscv/runtime.XXXXXXXX")
    tar -m -xf "$RUNTIME_ARCHIVE" -C "$runtime"
    source_dir="$runtime/$RUNTIME_SOURCE"
    overlay="$runtime/$RUNTIME_OVERLAY"
    python="$runtime/$RUNTIME_VENV/bin/python"
    test -x "$python"
    test -d "$source_dir/vllm"
    site_packages=$("$python" -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    cp "$overlay/lib/_C.abi3.so" "$source_dir/vllm/_C.abi3.so"
    for target in kernels/vllm_c.py ir/op.py model_executor/layers/layernorm.py \
        model_executor/models/qwen3_next.py \
        model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py \
        model_executor/layers/mamba/ops/cpu/gdn_attention.py; do
        file=${target##*/}
        cp "$overlay/$file" "$source_dir/vllm/$target"
    done
    {
        printf 'export PYTHON=%q\n' "$python"
        printf 'export PYTHONPATH=%q\n' "$source_dir:$site_packages:$runtime/usr/lib/python3/dist-packages"
        printf 'export LD_LIBRARY_PATH=%q\n' "$runtime/usr/lib/riscv64-linux-gnu"
    } > "$runtime/runtime.env"
    source "$runtime/runtime.env"
    if [[ -n ${RUNTIME_WHEELS:-} ]]; then
        "$python" -B -m pip install --no-index --no-deps "$RUNTIME_WHEELS"/*.whl
    fi
    VLLM_TARGET_DEVICE=cpu "$python" -B -c \
        'import torch, transformers, uvicorn, vllm; from vllm import _C; print("torch", torch.__version__); print("transformers", transformers.__version__); print("vllm", vllm.__file__); print("extension", _C.__file__)'
    sha256sum "$source_dir/vllm/_C.abi3.so"
    printf 'runtime.env %s\n' "$runtime/runtime.env"
}

# 应用功能补丁集；按顺序执行 git apply，已应用的补丁会跳过。
t_patches() {
    : "${VLLM_DIR:=$HOME/vllm}"
    local patch_dir=${PATCH_DIR:-$HOME/.vllm-riscv/patches}
    local patch_file
    compgen -G "$patch_dir/*.patch" >/dev/null || {
        echo "No .patch files in $patch_dir" >&2
        return 1
    }
    for patch_file in "$patch_dir"/*.patch; do
        if git -C "$VLLM_DIR" apply --reverse --check "$patch_file" >/dev/null 2>&1; then
            echo "already applied: $patch_file"
        else
            git -C "$VLLM_DIR" apply "$patch_file"
            echo "applied: $patch_file"
        fi
    done
}

# 构建单 token decode 的可选 C helper（liblmheadgreedy.so / libdecodeblocks.so）。
build_decode_helpers() {
    local helpers="$VLLM_DIR/tools/build_decode_helpers.sh"
    if [ -f "$helpers" ]; then
        CC="${CC:-gcc}" bash "$helpers" "$VLLM_DIR/vllm/v1/worker/cpu"
    fi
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
        if [ "$(git -C "$VLLM_DIR" rev-parse HEAD)" != "$VLLM_REF" ]; then
            git -C "$VLLM_DIR" fetch --depth 1 origin "$VLLM_REF"
            git -C "$VLLM_DIR" checkout -q "$VLLM_REF"
        fi
    elif [ -d "$VLLM_DIR" ] && [ -n "$(ls -A "$VLLM_DIR" 2>/dev/null)" ]; then
        echo "warning: $VLLM_DIR is not a git checkout; using it as-is" >&2
    else
        git clone https://github.com/vllm-project/vllm.git "$VLLM_DIR"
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
            : "${PACC_ROOT:=$HOME/pacc/library_v426}"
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
        : "${PACC_ROOT:=$HOME/pacc/library_v426}"
        [ -f "$PACC_ROOT/lib/libpacc_library.a" ] || [ -f "$PACC_ROOT/lib/libpacc_actual.a" ] || {
            echo "PACC library not found under $PACC_ROOT" >&2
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

# 基准测试：latency / batch throughput / prefill；模型不存在时跳过。
t_bench() {
    : "${VENV:=$HOME/venv}"
    : "${MODEL:=$HOME/models/Qwen3.6-35B-A3B-BF16}"
    [ -e "$MODEL" ] || {
        echo "model not found at $MODEL; skipping benchmark" >&2
        return 0
    }
    export MODEL VLLM_USE_LAYERNAME=0 VLLM_TARGET_DEVICE=cpu
    export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-8}"
    export VLLM_CPU_OMP_THREADS_BIND="${VLLM_CPU_OMP_THREADS_BIND:-0-$(( $(nproc) - 1 ))}"
    local py
    py=$(mktemp /tmp/vllm-bench.XXXXXX.py)
    cat >"$py" <<'PY'
import os
import time

from vllm import LLM, SamplingParams


def run(llm, n_in, n_out, batch, tag):
    ids = [(i * 37 + 11) % 200000 + 1000 for i in range(n_in)]
    prompts = [{"prompt_token_ids": ids} for _ in range(batch)]
    params = SamplingParams(max_tokens=n_out, temperature=0.0, ignore_eos=True)
    t0 = time.monotonic()
    outs = llm.generate(prompts, params, use_tqdm=False)
    dt = time.monotonic() - t0
    out_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    print(
        f"[{tag}] batch={batch} in={n_in} out={n_out} time={dt:.2f}s "
        f"out_tok/s={out_tokens / dt:.3f} in_tok/s={n_in * batch / dt:.2f}",
        flush=True,
    )


def main():
    llm = LLM(
        model=os.environ["MODEL"],
        max_model_len=4096,
        dtype="bfloat16",
        enforce_eager=True,
        trust_remote_code=True,
        disable_log_stats=True,
    )
    print("loaded", flush=True)
    run(llm, 8, 8, 1, "warmup")
    run(llm, 32, 32, 1, "latency")
    run(llm, 128, 32, 4, "throughput")
    run(llm, 512, 1, 1, "prefill")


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
    if compgen -G "${PATCH_DIR:-$HOME/.vllm-riscv/patches}/*.patch" >/dev/null; then
        t_patches
    fi
    t_build
}

# --------------------------------------------------------------------------
# 分发：目标机分支（--on-target）与本地分支
# --------------------------------------------------------------------------
# 目标机分支：本地脚本通过 ssh 以 --on-target <stage> 调用同一份文件。
if [ "${1:-}" = "--on-target" ]; then
    stage=${2:-all}
    case "$stage" in
        setup) t_setup ;;
        fetch) t_fetch ;;
        patch) t_patch ;;
        patches) t_patches ;;
        build) t_build ;;
        rebuild) t_rebuild ;;
        runtime) t_runtime ;;
        smoke) t_smoke ;;
        bench) t_bench ;;
        all) t_all ;;
        *) echo "unknown target stage: $stage" >&2; exit 2 ;;
    esac
    exit 0
fi

# 本地分支：建隧道、同步自身、远程执行流水线。
# all 阶段结束后，RUN_SMOKE=1 跑冒烟，RUN_BENCH=1 跑基准（默认分别为 1/0）。
stage=${1:-all}
case "$stage" in
    all)
        start_tunnel
        sync_self
        sync_patches
        remote_run all
        if [ "${RUN_SMOKE:-1}" = "1" ]; then
            remote_run smoke
        fi
        if [ "${RUN_BENCH:-0}" = "1" ]; then
            remote_run bench
        fi
        ;;
    setup|fetch|patch|build|rebuild|smoke|bench)
        start_tunnel
        sync_self
        remote_run "$stage"
        ;;
    patches)
        start_tunnel
        sync_self
        sync_patches
        remote_run "$stage"
        ;;
    runtime)
        sync_self
        remote_run "$stage"
        ;;
    *)
        echo "usage: $0 [all|setup|fetch|patch|patches|build|rebuild|runtime|smoke|bench]" >&2
        exit 2
        ;;
esac
