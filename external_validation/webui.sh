#!/usr/bin/env bash
# 验证运行中的 vLLM OpenAI 兼容服务及可选浏览器前端（如 Open WebUI）。
#   ./webui.sh                                      # 检查健康、模型列表和流式对话
#   ./webui.sh --frontend-url http://127.0.0.1:3000 # 同时检查前端页面可访问
# vLLM 服务本身不内置聊天 WebUI；Open WebUI 部署见 docs/deployment/frameworks/open-webui.md。
# BASE_URL 与 SERVED_MODEL 对应服务地址与模型名。更多参数见 ./webui.sh --help。

set -euo pipefail

# 从任意目录调用时均使用同目录的 Python 入口。所有参数原样传给 webui 子命令。
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" "$here/validate.py" webui "$@"
