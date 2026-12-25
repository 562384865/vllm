#!/usr/bin/env bash
# 在单板启动千问 35B 的 OpenAI 兼容服务，供同目录的性能、PPL 和对话脚本连接。
# 先激活部署脚本生成的 runtime.env，再运行 PORT=18085 ./serve.sh。
# 服务在前台运行，按 Ctrl-C 停止。附加参数传给 vLLM 的 serve 子命令。

# 命令出错、变量未定义或管道失败时退出。
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
用法
  [环境变量=值 ...] ./serve.sh [vLLM serve 参数 ...]

示例
  source /path/to/runtime.env
  PORT=18085 ./serve.sh
  PORT=18085 MAX_NUM_SEQS=4 ./serve.sh

常用环境变量
  PYTHON                  运行 vLLM 的 Python，默认 ~/venv/bin/python
  MODEL                   模型目录，默认 ~/models/Qwen3.6-35B-A3B-BF16
  HOST / PORT             监听地址和端口，默认 127.0.0.1 / 8000
  SERVED_MODEL            HTTP 请求里的模型名，默认 qwen35b
  CPU_CORES               taskset 使用的核列表，默认 0-31
  MAX_MODEL_LEN           每个请求的输入和输出总长度上限，默认 132096 token
  MAX_NUM_BATCHED_TOKENS  调度的批次 token 上限，默认同 MAX_MODEL_LEN
  MAX_NUM_SEQS            同时调度的序列上限，默认 4
  VLLM_CPU_KVCACHE_SPACE  CPU KV Cache 容量，默认 16 GiB

脚本默认启用已调优的 RVV/PACC/THP/MoE/PACC-FA 配置；可用同名环境变量覆盖。
HELP
    exit 0
fi

# runtime.env 可覆盖解释器并提供对应的 PYTHONPATH 和动态库路径。
model=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-BF16}
python=${PYTHON:-$HOME/venv/bin/python}
cores=${CPU_CORES:-0-31}
context=${MAX_MODEL_LEN:-132096}
# 同一用户的服务默认共用锁，避免误启两份单板验证服务。
lock=${VLLM_VALIDATION_LOCK:-${TMPDIR:-/tmp}/vllm-external-validation-$UID.lock}

# 本脚本使用本地模型目录，启动前先检查路径。
if [[ ! -d $model ]]; then
    echo "Model directory does not exist: $model" >&2
    exit 1
fi

# 选择 CPU 后端，自定义算子的层名使用字符串以兼容板端 PyTorch。
export VLLM_TARGET_DEVICE=cpu VLLM_USE_LAYERNAME=0
export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-16}
export VLLM_CPU_OMP_THREADS_BIND=${VLLM_CPU_OMP_THREADS_BIND:-$cores}
# 父进程先继承 taskset 的完整核集合，后续由 vLLM 设置 worker 亲和性。
# 提前设置 OpenMP 绑核可能让子进程继承父进程缩窄后的单核掩码。
unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
# 为后续动态加载的 CPU 运行库预留 2 MiB 静态线程局部存储，并启用 THP。
export GLIBC_TUNABLES=${GLIBC_TUNABLES:-glibc.rtld.optional_static_tls=2097152}
case ":${GLIBC_TUNABLES}:" in
    *:glibc.malloc.hugetlb=*) ;;
    *) export GLIBC_TUNABLES="${GLIBC_TUNABLES}:glibc.malloc.hugetlb=1" ;;
esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-32}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_:-1073741824}
export MALLOC_TRIM_THRESHOLD_=${MALLOC_TRIM_THRESHOLD_:--1}
export VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1
unset LD_PRELOAD RVV_CPU_LIBRARY RVV_MOE_ROUTER_LIBRARY KMP_AFFINITY KMP_BLOCKTIME GOMP_SPINCOUNT OMP_WAIT_POLICY

# 开启 PACC、指定设备数，并允许设备线程按可用的 OpenMP place 绑核。
export VLLM_PACC=${VLLM_PACC:-1} VLLM_PACC_DEVICE_COUNT=${VLLM_PACC_DEVICE_COUNT:-4}
export VLLM_PACC_DEVICE_BIND=${VLLM_PACC_DEVICE_BIND:-1}
export VLLM_PACC_FA=${VLLM_PACC_FA:-1}
# 配置 MoE 下发的全批 token 门槛、单专家行数门槛、host helper 和重叠执行。
export VLLM_PACC_MOE=${VLLM_PACC_MOE:-1} VLLM_PACC_MOE_MIN_TOKENS=${VLLM_PACC_MOE_MIN_TOKENS:-512}
export VLLM_PACC_MOE_DEVICE_ROWS=${VLLM_PACC_MOE_DEVICE_ROWS:-24}
export VLLM_PACC_MOE_OVERLAP=${VLLM_PACC_MOE_OVERLAP:-1}
export VLLM_PACC_MOE_DIRECT_W2=${VLLM_PACC_MOE_DIRECT_W2:-1}
export VLLM_PACC_MOE_HOST_HELPER=${VLLM_PACC_MOE_HOST_HELPER:-1}
export VLLM_PACC_MOE_HELPER_MIN_TOKENS=${VLLM_PACC_MOE_HELPER_MIN_TOKENS:-1024}
export VLLM_PACC_STATS=${VLLM_PACC_STATS:-0}
# 单 token FFN 快速路径及其 RVV Top-8、Softmax 和共享线程团队。
export VLLM_CPU_FFN_SINGLE_TOKEN=${VLLM_CPU_FFN_SINGLE_TOKEN:-1}
export VLLM_RVV_FFN_TOP8=${VLLM_RVV_FFN_TOP8:-1}
export VLLM_RVV_FFN_SOFTMAX=${VLLM_RVV_FFN_SOFTMAX:-1}
export VLLM_RVV_FFN_SHARED_TEAM=${VLLM_RVV_FFN_SHARED_TEAM:-1}
# 最新纯 BF16 入口：原生 C++ 单 token/batch Decode、GDN 和无损实验路径。
export VLLM_RVV_QWEN35_LAYER_DECODE=${VLLM_RVV_QWEN35_LAYER_DECODE:-1}
export VLLM_RVV_QWEN35_NATIVE_DECODE=${VLLM_RVV_QWEN35_NATIVE_DECODE:-1}
export VLLM_RVV_GDN_DECODE=${VLLM_RVV_GDN_DECODE:-1}
export VLLM_RVV_BATCH_NATIVE_DECODE=${VLLM_RVV_BATCH_NATIVE_DECODE:-1}
export VLLM_RVV_OUTER_M1=${VLLM_RVV_OUTER_M1:-1}
export VLLM_CPU_ATTN_SPLIT_KV=${VLLM_CPU_ATTN_SPLIT_KV:-1}
export VLLM_EXPERIMENT_RVV_MOE_PRIMARY=${VLLM_EXPERIMENT_RVV_MOE_PRIMARY:-1}
export VLLM_EXPERIMENT_RVV_GDN_LOSSLESS=${VLLM_EXPERIMENT_RVV_GDN_LOSSLESS:-1}
export VLLM_EXPERIMENT_RVV_ATTENTION_LOSSLESS=${VLLM_EXPERIMENT_RVV_ATTENTION_LOSSLESS:-1}
export VLLM_EXPERIMENT_RVV_NORM_WORKSPACE=${VLLM_EXPERIMENT_RVV_NORM_WORKSPACE:-1}
export VLLM_EXPERIMENT_RVV_W2_LOSSLESS=${VLLM_EXPERIMENT_RVV_W2_LOSSLESS:-0}
export VLLM_EXPERIMENT_RVV_W13_LAYERS=${VLLM_EXPERIMENT_RVV_W13_LAYERS:-0}
export VLLM_EXPERIMENT_RVV_LM_HEAD_LOSSLESS=${VLLM_EXPERIMENT_RVV_LM_HEAD_LOSSLESS:-0}

# flock -n 在锁被占用时立即退出，-F 让前台服务进程持锁。taskset 限定 CPU 范围。
# 固定单板 BF16、FP32 GDN 状态、eager 和文本模式，关闭异步调度与前缀缓存。
# 使用 vLLM 采样默认值，命令末尾追加用户透传的 serve 参数。
exec flock -n -F "$lock" taskset -c "$cores" "$python" -m vllm.entrypoints.cli.main serve "$model" \
    --served-model-name "${SERVED_MODEL:-qwen35b}" --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
    --dtype bfloat16 --tensor-parallel-size 1 --enforce-eager --no-async-scheduling \
    --no-enable-prefix-caching --generation-config vllm --mamba-ssm-cache-dtype float32 \
    --max-model-len "$context" --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-$context}" \
    --max-num-seqs "${MAX_NUM_SEQS:-4}" --limit-mm-per-prompt '{"image":0,"video":0}' "$@"
