#!/usr/bin/env bash
# 连接已启动的 vLLM 服务，用多个并发客户端压测流式吞吐和延迟。
#   ./concurrent.sh                                  # 4 客户端，各 4 个 512 输入 / 32 输出请求
#   ./concurrent.sh --clients 8 --requests 2        # 8 客户端，每客户端 2 个请求
#   ./concurrent.sh --input-len 1024 --output-len 64 --warmup 0
# 服务端 MAX_NUM_SEQS 建议不小于 --clients，且输入输出总长不超过 MAX_MODEL_LEN。
# BASE_URL 与 SERVED_MODEL 对应服务地址与模型名。更多参数见 ./concurrent.sh --help。

set -euo pipefail

# 从任意目录调用时均使用同目录的 Python 入口。所有参数原样传给 concurrent 子命令。
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" "$here/validate.py" concurrent "$@"
