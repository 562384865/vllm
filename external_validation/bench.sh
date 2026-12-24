#!/usr/bin/env bash
# 测量已启动的 vLLM 服务。BASE_URL 和 SERVED_MODEL 用于匹配服务地址与模型名。
#   ./bench.sh                 # 完整矩阵，默认每组测三次
#   ./bench.sh smoke            # PP512 和 TG8 冒烟
#   ./bench.sh full --repeats 4 --output results/bench-full.json
#   ./bench.sh online --max-concurrency 4 --num-prompts 20
# 固定矩阵参数用 ./bench.sh --help 查看。原生压测参数用 ./bench.sh online --help 查看。

set -euo pipefail

# 按脚本所在位置定位 validate.py，结果路径仍相对于调用目录。
here=$(cd -- "$(dirname -- "$0")" && pwd)
python=${PYTHON:-python3}

# online 使用 vLLM 原生负载生成器。默认随机生成 20 个 512 输入 / 32 输出 token 的请求，
# 固定 greedy 并预热一次。原生 CLI 需要安装 vLLM，使用 MODEL 指定本地 tokenizer 所在模型目录。
# 请求参数随剩余命令行参数透传；已传入的同名参数不会重复添加。测并发时应同步调整服务端 MAX_NUM_SEQS。
if [[ ${1:-} == online ]]; then
    shift
    export VLLM_TARGET_DEVICE=${VLLM_TARGET_DEVICE:-cpu}
    export VLLM_USE_LAYERNAME=${VLLM_USE_LAYERNAME:-0}
    if [[ ${1:-} == --help || ${1:-} == -h ]]; then
        exec "$python" -m vllm.entrypoints.cli.main bench serve --help
    fi
    args=("$@")
    has_opt() {
        local opt=$1 arg
        for arg in ${args[@]+"${args[@]}"}; do
            [[ $arg == "$opt" || $arg == "$opt="* ]] && return 0
        done
        return 1
    }
    cmd=("$python" -m vllm.entrypoints.cli.main bench serve)
    has_opt --backend || cmd+=(--backend openai)
    has_opt --base-url || cmd+=(--base-url "${BASE_URL:-http://127.0.0.1:8000}")
    has_opt --endpoint || cmd+=(--endpoint /v1/completions)
    has_opt --model || cmd+=(--model "${SERVED_MODEL:-qwen35b}")
    has_opt --tokenizer || cmd+=(--tokenizer "${MODEL:-$HOME/models/Qwen3.6-35B-A3B-BF16}")
    has_opt --dataset-name || cmd+=(--dataset-name random)
    has_opt --random-input-len || cmd+=(--random-input-len 512)
    has_opt --random-output-len || cmd+=(--random-output-len 32)
    has_opt --num-prompts || cmd+=(--num-prompts 20)
    has_opt --ignore-eos || cmd+=(--ignore-eos)
    has_opt --temperature || cmd+=(--temperature 0)
    has_opt --num-warmups || cmd+=(--num-warmups 1)
    has_opt --percentile-metrics || cmd+=(--percentile-metrics ttft,tpot,itl,e2el)
    has_opt --metric-percentiles || cmd+=(--metric-percentiles 50,95)
    has_opt --save-result || cmd+=(--save-result)
    exec "${cmd[@]}" ${args[@]+"${args[@]}"}
fi

# 固定矩阵由 validate.py 串行发送请求、计时并保存原始样本。
exec "$python" "$here/validate.py" bench "$@"
