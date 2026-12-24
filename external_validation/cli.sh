#!/usr/bin/env bash
# 连接已启动的 vLLM 服务并在终端流式显示回复。
#   ./cli.sh                                # 交互多轮，Ctrl-D 结束并保存
#   ./cli.sh both                           # 分别运行固定短测和长测
#   ./cli.sh ask --prompt '请解释归并排序'    # 单问
#   ./cli.sh --max-tokens 1024                # 提高每轮输出上限，默认 512
#   ./cli.sh long --long-prompt /path/to/context.txt
# 每个回答结束后在 stderr 打印 TTFT、prefill 与 decode 性能汇总。
# BASE_URL 与 SERVED_MODEL 对应服务地址与模型名。更多参数见 ./cli.sh --help。

set -euo pipefail

# 从任意目录调用时均使用同目录的 Python 入口。所有参数原样传给 cli 子命令。
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" "$here/validate.py" cli "$@"
