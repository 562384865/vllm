#!/usr/bin/env bash
# 用运行中的 vLLM 服务计算文本困惑度。PYTHON 环境需安装 Transformers。
#   ./ppl.sh 4 --corpus /path/to/wiki.test.raw  # 默认评分四窗
#   ./ppl.sh 0 --corpus /path/to/wiki.test.raw  # 遍历整份语料
#   ./ppl.sh 4 --tokenizer /path/to/model --context 512 --stride 256
# MODEL 或 --tokenizer 指向与服务一致的本地 tokenizer。更多参数见 ./ppl.sh --help。

set -euo pipefail

# 从任意目录调用时均使用同目录的 Python 入口。所有参数原样传给 ppl 子命令。
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" "$here/validate.py" ppl "$@"
