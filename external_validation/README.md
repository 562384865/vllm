# Qwen 35B vLLM 单板外部验证

服务在板上加载一次模型。性能、多客户端并发、困惑度、对话和 WebUI 检查都通过 HTTP 连接该实例，可在板上运行，也可从工作站通过 SSH 转发做功能验证。

| 脚本 | 对应 Kimi 入口 | 功能 |
|---|---|---|
| `serve.sh` | `llama-server` | 启动 OpenAI 兼容服务，配置板端 CPU、PACC 和 RVV |
| `bench.sh` | `llama-bench` | 执行固定长度性能测试，或调用 vLLM 原生在线压测 |
| `concurrent.sh` | — | 启动多个并发客户端，测试并发吞吐、首 token 和 Decode 延迟 |
| `ppl.sh` | `llama-perplexity` | 用服务端 prompt logprob 计算语料的困惑度 |
| `cli.sh` | `llama-cli` | 终端流式对话、单问和固定的短长用例 |
| `webui.sh` | 浏览器 WebUI | 检查健康、模型列表、流式对话和可选前端页面 |
| `validate.py` | — | 处理各客户端的参数、请求、指标计算和 JSON 保存 |

## 部署和启动

使用 [`tools/deploy-b2p02.sh`](../tools/deploy-b2p02.sh) 部署。联网时可用 `TARGET=b2p01 ./deploy-b2p02.sh all` 从基线构建。复测已有优化版本时，把运行包和同目录的 `bundle.sha256` 放到板上，再从工作区运行 `runtime` 阶段。`RUNTIME_SOURCE` 和 `RUNTIME_OVERLAY` 是包内相对路径。

```bash
TARGET=b2p02 PROXY_URL= \
  RUNTIME_ARCHIVE=/path/on/board/runtime.tar.zst \
  RUNTIME_SOURCE=home/ubuntu/checkout \
  RUNTIME_OVERLAY=home/ubuntu/stage \
  RUNTIME_WHEELS=/path/on/board/wheels \
  bash ./deploy-b2p02.sh runtime
```

`RUNTIME_WHEELS` 可指定离线依赖目录。离线推理环境可能缺少 HTTP 前端依赖。已验证的 RISC-V Python 3.14 环境补装了 `xgrammar`、`apache-tvm-ffi`、`model-hosting-container-standards`、`jmespath` 和 `supervisor`。

在板上的 `external_validation` 目录运行以下命令。也可用 `PYTHON` 指定已经装好 vLLM 的虚拟环境。

```bash
source /path/to/runtime.env
PORT=18085 bash serve.sh
```

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `PYTHON` | 服务为 `~/venv/bin/python`，客户端为 `python3` | 选择解释器 |
| `MODEL` | `~/models/Qwen3.6-35B-A3B-BF16` | 服务使用的本地模型目录，也是 PPL 和在线压测的 tokenizer 默认目录 |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | 服务监听地址和端口 |
| `SERVED_MODEL` | `qwen35b` | 客户端请求的模型名，需要与服务启动配置一致 |
| `CPU_CORES` | `0-31` | `taskset` 设置的 CPU 核集合 |
| `VLLM_CPU_OMP_THREADS_BIND` | 同 `CPU_CORES` | vLLM worker 的 OpenMP 绑核设置 |
| `VLLM_CPU_KVCACHE_SPACE` | `2` | CPU KV Cache 的 GiB 数 |
| `MAX_MODEL_LEN` | `8192` | 单个请求的输入和输出 token 总数上限，与 Kimi CLI 的 `-c 8192` 对齐 |
| `MAX_NUM_BATCHED_TOKENS` | 同 `MAX_MODEL_LEN` | 调度批次的 token 上限 |
| `MAX_NUM_SEQS` | `1` | 可同时调度的序列数 |
| `VLLM_VALIDATION_LOCK` | `${TMPDIR:-/tmp}/vllm-external-validation-$UID.lock` | 前台服务持有的锁路径 |

服务默认采用 BF16、单板 TP=1、FP32 GDN 状态缓存和 eager 执行，关闭异步调度、前缀缓存和多模态输入。`serve.sh` 默认启用最新纯 BF16 原生 Decode 入口（`VLLM_RVV_QWEN35_LAYER_DECODE=1`、`VLLM_RVV_QWEN35_NATIVE_DECODE=1`），也可通过同名环境变量关闭回退。PACC、MoE 下发门槛、设备线程绑核和 RVV 开关的含义见 [`serve.sh`](serve.sh) 的对应代码块。命令末尾可附加原生 vLLM `serve` 参数。用 `bash serve.sh --help` 查看启动说明，按 Ctrl-C 停止前台服务。

## 连接服务

服务启动后，在另一个板端终端检查 `/health`，并让客户端使用相同端口。

```bash
export BASE_URL=http://127.0.0.1:18085
curl --noproxy 127.0.0.1 -fS "$BASE_URL/health"
bash cli.sh ask --prompt '你好'
bash webui.sh
```

若从工作站访问板端服务，在工作站单独开启 SSH 转发。下面将工作站的 `8000` 转到 b2p02 的 `18085`，客户端可使用默认地址 `http://127.0.0.1:8000`。

```bash
ssh -NT -L 127.0.0.1:8000:127.0.0.1:18085 b2p02
```

客户端共用 `--url`、`--model`、`--timeout` 和 `--output`。`--url` 覆盖 `BASE_URL`，`--model` 覆盖 `SERVED_MODEL`，HTTP 超时默认是 120 秒。固定矩阵、PPL、对话和 WebUI 客户端直接访问 `127.0.0.1`、`localhost` 和 `::1`。对其他地址沿用 Python 的代理设置。如果服务配置了 API key，客户端从 `VLLM_API_KEY` 读取凭据。原生 `bench.sh online` 使用 vLLM 原生客户端的认证与代理设置，可通过 `OPENAI_API_KEY` 和 `NO_PROXY` 配置。

遇到连接失败或 HTTP 503 时，先用不经过代理的 `curl` 检查工作站的 `/health`，然后核对板端服务是否已完成模型加载、转发目标端口是否一致、`BASE_URL` 是否正确。`/v1/models` 可查看服务提供的模型名。

## 性能测试

```bash
bash bench.sh smoke
bash bench.sh full --repeats 4 --warmup 1 --output results/bench-full.json
bash bench.sh online --max-concurrency 4 --num-prompts 20 \
  --result-dir results --result-filename online.json
```

| 用例 | 输入 token | 请求输出 token | 统计项目 |
|---|---:|---:|---|
| `pp512` | 512 | 1 | 首 token 延迟和估算的输入吞吐 |
| `tg8` | 32 | 9 | 首 token 之后的 8 个 Decode token |
| `pp1024` | 1024 | 1 | 首 token 延迟和估算的输入吞吐 |
| `tg16` | 32 | 17 | 首 token 之后的 16 个 Decode token |
| `tg32` | 32 | 33 | 首 token 之后的 32 个 Decode token |
| `pp512-tg32` | 512 | 33 | 512 token 输入和 32 个 Decode token |

`smoke` 测前两项，`full` 测全部六项。默认 `full`，每项串行发送三次请求，并在每个形状正式测量前预热一次（`--warmup 0` 可关闭）。测试通过服务端 tokenizer 取得种子 token，用固定伪随机序列构造固定长度的输入 ID，使用贪心生成并校验实际 token 数、每个 SSE 事件都是单 token。重复样本的贪心 token ID 必须一致，结果保存每项的 `greedy_token_ids_sha256`。

- `ttft_ms` 是发请求到收到首 token 的耗时。PP 吞吐使用输入 token 数除以中位 TTFT，是端到端指标，包含 HTTP、输入处理和流式首 token 时间，不等同于 llama-bench 的纯 prefill 数值；跨实现比较时应标注测试口径。
- `itl_ms` 是相邻流式 token 事件的间隔。每个事件携带的 token 数保存在原始样本 `token_events` 中。
- `tpot_ms` 是每次请求首 token 之后的总耗时除以剩余 token 数。Decode 吞吐用所有样本的剩余 token 总数除以对应耗时之和。
- 延迟以毫秒报告均值、P50 和最近秩 P95，每次请求的用量、输出 token ID、token 哈希及时间戳保留在 `samples`。
- 性能数值建议在板端使用预留核运行客户端，例如服务端 `CPU_CORES=0-30 bash serve.sh`、客户端 `taskset -c 31 bash bench.sh ...`，避免客户端和 worker 争用同一批核心。SSH 转发只用于功能检查，会把转发和网络开销计入 TTFT/ITL。

`online` 调用原生 `vllm bench serve`，默认用随机数据发送 20 个 512 输入、32 输出 token 的请求，固定 `--temperature 0`、预热一次并开启 `--ignore-eos`，并默认导出 `VLLM_TARGET_DEVICE=cpu`、`VLLM_USE_LAYERNAME=0`。可用 `--max-concurrency`、`--request-rate` 和 `--num-prompts` 调整负载；显式传入的同名参数不会重复添加。配置并发时，应相应提高服务侧 `MAX_NUM_SEQS`。`bash bench.sh --help` 和 `bash bench.sh online --help` 分别显示两种入口的参数。进程内 `engine.step()` 的算子 A/B 使用项目已有回放脚本，报告中应标记对应的测试口径。

`concurrent.sh` 是轻量的多客户端并发入口，不依赖安装 vLLM 客户端，可在板端或 SSH 转发后运行：

```bash
bash concurrent.sh
bash concurrent.sh --clients 8 --requests 2 --input-len 512 --output-len 32
bash concurrent.sh --clients 4 --warmup 0 --output results/concurrent-c4.json
```

每个并发客户端使用独立 HTTP 连接和线程，通过屏障同时开始，随后串行发送 `--requests` 个固定输入输出长度的流式请求，请求全部使用贪心、`ignore_eos` 和固定伪随机 token ID。默认 4 客户端、每客户端 4 个请求、512 输入 / 32 输出 token、预热 1 轮。预热轮同样并发，每客户端发送一个请求但不计时。正式测量需让服务端 `MAX_NUM_SEQS` 不小于 `--clients`，且 `input_len + output_len` 不超过 `MAX_MODEL_LEN`；否则请求会在服务端排队或失败。

`wall_time_s` 从最早请求开始计时到最晚请求结束；`requests_per_s`、`input_tokens_per_s`、`output_tokens_per_s` 和 `total_tokens_per_s` 都用总请求数或 usage 总 token 数除以 `wall_time_s`，是端到端并发吞吐，`output_tokens_per_s` 包含每个请求首 token。`ttft_ms`、`itl_ms`、`tpot_ms` 和 `elapsed_ms` 汇总所有并发请求的均值、P50 和 P95。`samples` 保留每请求的客户端号、请求序号、并发时间线偏移、usage、token ID、哈希和事件时间；`distinct_token_hashes` 记录并发贪心结果的不同 token 流数量，便于与串行基线比对，但不会因批处理数值差异直接判失败。

## 困惑度

```bash
bash ppl.sh 4 --corpus /path/to/wiki.test.raw
bash ppl.sh 0 --corpus /path/to/wiki.test.raw \
  --tokenizer /path/to/model --context 512 \
  --output results/ppl-full.json
bash ppl.sh 4 --protocol sliding --corpus /path/to/wiki.test.raw
```

`ppl.sh` 需要同款本地模型 tokenizer 和安装了 Transformers 的 `PYTHON` 环境。默认语料为 `~/models/wikitext-2-raw/wiki.test.raw`，默认四块/四窗。`0` 遍历整个文件。`--context` 默认 512；`llama` 协议要求 `context >= 3`，`sliding` 协议的 `--stride` 必须小于 context，默认 `context // 2`。每次评分请求会额外生成一个 token，因此服务的上下文长度须至少容纳 `--context` 加一个输出 token。

默认 `--protocol llama` 对齐 llama-perplexity 默认口径：按 `context` 划分非重叠完整 chunk，每个 chunk 只计算后半段目标（`context=512` 时每 chunk 255 个目标，4 块共 1020 个目标），`chunks=0` 处理全部完整 chunk，尾部不足一个 chunk 的 token 不计分并记录在 `ignored_tail_tokens`。BOS 默认由本地 tokenizer 的 `add_bos_token` 自动判断，也可用 `--bos {auto,on,off}` 和 `--bos-token-id` 指定。`--protocol sliding` 保留带重叠窗口的原口径：第一个窗口计分位置 1 至 `context-1`，后续每窗只计分新进入的 `stride` 个目标，重叠区作为上下文且不重复累计。结果中的 `protocol`、`scored_tokens`、`corpus_tokens`、`chunks`/`chunks_total`、`complete_corpus` 说明覆盖范围。

脚本先核对一段原文的本地与服务端 token ID，再对整个语料在本地分词。每窗向 `/v1/completions` 请求 `prompt_logprobs` 并按实际 token ID 取分。PPL 是总负对数似然除以目标 token 数后取指数。目标 logprob 缺失或无效会导致测试失败。与 `llama-perplexity` 对照时应使用相同的 tokenizer、BOS 设置、context、chunk 数和 `--protocol llama`；不同协议或不同覆盖范围的结果不能直接比较。

## 对话和结果文件

```bash
bash cli.sh
bash cli.sh ask --prompt '请解释归并排序'
bash cli.sh '请解释归并排序'
bash cli.sh --max-tokens 1024
bash cli.sh both --max-tokens 48
bash cli.sh long --long-prompt /path/to/context.txt
```

`chat` 是默认模式，每轮携带之前的问答，按 Ctrl-D 结束并保存。`ask` 可从 `--prompt` 或终端读取问题。`short`、`long` 和 `both` 用于固定短长用例，`both` 分别发送两个独立请求。`--long-prompt` 替换长测的上下文材料，脚本仍会追加长测问题；默认长测使用与 Kimi `external_validation/data/long_prompt.txt` 相同的约 5000 token 材料，服务端默认 `MAX_MODEL_LEN=8192` 可以完整容纳，不再受小上下文长度限制。

`--max-tokens` 默认是每轮 512 token，较长的代码或说明可适当提高；`finish_reason` 保存在 JSON 中。每轮结果保存 `token_ids_sha256`，便于比较相同贪心用例的 token 流；PACC/内核/路由改动是否通过仍需人工检查输出是否连贯，或用 token 哈希与基线结果对照。输入历史和当轮输出共享服务端 `MAX_MODEL_LEN` 的上下文预算。历史接近上限时，可以按 Ctrl-D 结束当前会话后开启新会话。

## WebUI 检查

```bash
bash webui.sh
bash webui.sh --frontend-url http://127.0.0.1:3000
```

vLLM 服务本身提供 OpenAI 兼容 API，不内置 llama-server 那样的聊天 WebUI。`webui.sh` 自动检查 `/health`、`/v1/models` 是否列出 `SERVED_MODEL`，并通过流式 `/v1/chat/completions` 验证浏览器前端所需的基本对话通路；如果已经按 [`Open WebUI`](../docs/deployment/frameworks/open-webui.md) 文档启动前端，可用 `--frontend-url` 同时检查前端 HTTP 页面可访问。前端聊天质量仍需在浏览器中人工查看。

固定矩阵、并发、PPL、对话和 WebUI 默认将 JSON 写入调用目录下的 `results/`。可用 `--output` 指定新文件，已有同名文件会保留。在线压测的结果路径由原生 `--result-dir` 和 `--result-filename` 参数控制。

干净 EVB2A 环境可用 [`tools/deploy-evb2a.sh`](../tools/deploy-evb2a.sh) 从源码构建；
按顺序应用功能 patch 时设置 `PATCH_DIR=/path/to/patches`，例如
`PATCH_DIR=$PWD/../patches-rvv-pacc-20261224 ./tools/deploy-evb2a.sh all`。

## 性能测试脚本

离线 Qwen3.6 基准脚本已随仓库提供：

- `benchmarks/qwen36/bench-qwen36-evb2-offline.sh`：多上下文/并发 phase 基准（矩阵、单 case、`--context-matrix`）
- `benchmarks/qwen36/bench_decode.sh`：单流 512 输入 + 32 decode 延迟测试
- `external_validation/run_smoke.sh` / `run_ppl.sh` / `run_cli.sh`：一键启动服务并执行 smoke、PPL、CLI 验证

用法示例：

```bash
EVB2_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-BF16 \
  bash benchmarks/qwen36/bench-qwen36-evb2-offline.sh \
  --llama-batched-bench --greedy -npp 512,1024,2048,4096 -ntg 128 -npl 1,2,4

EVB2_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-BF16 \
  bash benchmarks/qwen36/bench_decode.sh

MODEL=/path/to/Qwen3.6-35B-A3B-BF16 external_validation/run_ppl.sh
```
