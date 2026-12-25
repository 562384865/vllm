#!/usr/bin/env python3
"""连接 vLLM HTTP 服务，执行固定长度性能测试、多客户端并发压测、PPL 评分、终端对话和 WebUI 检查。

通常通过 bench.sh、concurrent.sh、ppl.sh、cli.sh 和 webui.sh 调用，也可运行
python validate.py {bench,concurrent,ppl,cli,webui} --help 查看各子命令的用法。
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen


def sse_lines(response):
    """按行拆分二进制流，跨读取边界保留尚未结束的行。"""
    pending = b""
    while chunk := response.read1(65536):
        pending += chunk
        *lines, pending = pending.split(b"\n")
        yield from (line.removesuffix(b"\r") for line in lines)
    if pending:
        yield pending.removesuffix(b"\r")


class Client:
    """集中处理连接设置、JSON 请求和 SSE 生成流。"""

    def __init__(self, url, model, timeout):
        """保存服务地址、模型名和超时，并读取可选的 Bearer token。"""
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}
        # 本机服务和 SSH 本地转发都直接走环回，避免通用代理接管请求。
        host = urlsplit(self.url).hostname
        self.urlopen = (
            build_opener(ProxyHandler({})).open
            if host in {"127.0.0.1", "::1", "localhost"}
            else urlopen
        )
        if key := os.environ.get("VLLM_API_KEY"):
            self.headers["Authorization"] = f"Bearer {key}"

    def open(self, path, data):
        """发送带模型名的 JSON POST 请求，返回由调用方关闭的响应流。"""
        body = json.dumps({"model": self.model, **data}).encode()
        url = self.url + path
        request = Request(url, data=body, headers=self.headers)
        try:
            return self.urlopen(request, timeout=self.timeout)
        except HTTPError as exc:
            # 保留服务端给出的请求错误详情，便于定位参数或上下文长度问题。
            detail = exc.read().decode("utf-8", errors="replace") or exc.reason
            raise RuntimeError(f"{url} HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"连接 {url} 失败，{exc.reason}") from exc

    def request(self, path, data):
        """读取完整的非流式 JSON 响应。"""
        with self.open(path, data) as response:
            return json.load(response)

    def tokenize(self, text, add_special_tokens=False):
        """使用服务端 tokenizer，把文本转换为 token ID。"""
        return self.request("/tokenize", {
            "prompt": text, "add_special_tokens": add_special_tokens,
        })["tokens"]

    def get_text(self, path):
        """读取非流式 GET 响应，返回状态码和文本。"""
        url = self.url + path
        headers = {}
        if "Authorization" in self.headers:
            headers["Authorization"] = self.headers["Authorization"]
        request = Request(url, headers=headers)
        try:
            with self.urlopen(request, timeout=self.timeout) as response:
                return response.status, response.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace") or exc.reason
            raise RuntimeError(f"{url} HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"连接 {url} 失败，{exc.reason}") from exc

    def stream(self, path, data, *, show=False):
        """读取流式输出，返回文本、token ID、用量、事件时间和结束原因。"""
        # 从发出请求之前开始计时。事件时间与总耗时均以秒为单位。
        started = time.perf_counter()
        token_ids, events, content = [], [], []
        usage = None
        finish_reason = None
        finished = False
        # 生成流同时请求原始 token ID 和末尾的 usage，供计时和计数检查使用。
        stream_request = {
            "stream": True,
            "return_token_ids": True,
            "stream_options": {"include_usage": True},
            **data,
        }
        with self.open(path, stream_request) as response:
            for line in sse_lines(response):
                # 跳过 SSE 分隔行等非数据行，用 [DONE] 确认服务已发完。
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    finished = True
                    break
                try:
                    event = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        f"Invalid SSE event {payload[:80]!r}: {exc}"
                    ) from exc
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if event.get("usage") is not None:
                    usage = event["usage"]
                now = time.perf_counter()
                for choice in event.get("choices", []):
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    # Chat 走 delta.content，文本补全走 choice.text。
                    delta = choice.get("delta") or {}
                    fragment = delta.get("content") or choice.get("text") or ""
                    ids = choice.get("token_ids") or []
                    if ids:
                        # 时间戳对应包含真实 token 的事件，并保留每事件的数量。
                        token_ids.extend(ids)
                        events.append((now - started, len(ids)))
                    if fragment:
                        content.append(fragment)
                        if show:
                            print(fragment, end="", flush=True)
        # 检查流尾和实际用量，避免把中断的生成当成完整的测试样本。
        if show:
            print(flush=True)
        if not finished or usage is None or not usage.get("completion_tokens"):
            raise RuntimeError("Incomplete generation stream or missing token counts")
        if finish_reason is None:
            raise RuntimeError("Stream ended without a finish reason")
        if token_ids and len(token_ids) != usage["completion_tokens"]:
            raise RuntimeError("Streamed token IDs do not match completion usage")
        digest = hashlib.sha256(json.dumps(token_ids).encode()).hexdigest()
        return {"text": "".join(content), "usage": usage, "token_ids": token_ids,
                "token_ids_sha256": digest, "token_events": events,
                "elapsed_s": time.perf_counter() - started,
                "finish_reason": finish_reason}


def stats(values):
    """返回均值、中位数和按最近秩计算的 P95。"""
    ordered = sorted(values)
    return {"mean": statistics.mean(values), "p50": statistics.median(values),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def make_bench_prompt(seed, n_input):
    """用固定伪随机序列从种子 token 构造输入，避免整段周期重复。"""
    if not seed:
        raise RuntimeError("Tokenizer returned an empty benchmark seed")
    state = 0x9E3779B97F4A7C15
    ids = []
    for _ in range(n_input):
        state = (state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        value = state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        value ^= value >> 31
        ids.append(seed[value % len(seed)])
    return ids


def generate_fixed(client, ids, n_input, n_output):
    """发送固定 token ID 的贪心补全请求，并核对输入输出数量与单 token 事件。"""
    result = client.stream("/v1/completions", {"prompt": ids, "temperature": 0,
                           "max_tokens": n_output, "ignore_eos": True,
                           "add_special_tokens": False})
    usage = result["usage"]
    events = result["token_events"]
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (n_input, n_output):
        raise RuntimeError(f"Unexpected benchmark token counts: {usage}")
    # 每个生成事件都必须恰好含一个 token，TTFT 和 ITL 才能按事件计时。
    if sum(count for _, count in events) != n_output or any(
            count != 1 for _, count in events):
        raise RuntimeError("Missing streamed IDs or non-single-token stream events")
    return result


def bench(client, args):
    """串行测量固定 token 数的 Prefill 和 Decode，并保留每次请求样本。"""
    if args.repeats < 1 or args.warmup < 0:
        raise ValueError("Require --repeats >= 1 and --warmup >= 0")
    # 用服务端 tokenizer 构造可复用的输入种子。
    seed = client.tokenize("Explain how to merge two sorted arrays in linear time. "
                           "Give an example and discuss edge cases.\n")
    prompts = {}

    def generate(n_input, n_output):
        """截取指定长度的 ID，贪心生成并验证实际输入和输出数量。"""
        # 直接发 token ID，避免重复文本在重新分词时改变输入长度。
        ids = prompts.setdefault(n_input, make_bench_prompt(seed, n_input))
        return generate_fixed(client, ids, n_input, n_output)

    matrix = [("pp512", 512, 1), ("tg8", 32, 9)]
    if args.profile == "full":
        matrix += [("pp1024", 1024, 1), ("tg16", 32, 17), ("tg32", 32, 33),
                   ("pp512-tg32", 512, 33)]
    results = {}
    for label, n_input, n_output in matrix:
        # 每个形状先预热，避免首轮分配器、内核或线程池初始化进入样本。
        for _ in range(args.warmup):
            generate(n_input, n_output)
        # 同一组请求逐个完成。首 token 和端到端耗时按请求统计。
        samples = [generate(n_input, n_output) for _ in range(args.repeats)]
        hashes = [sample["token_ids_sha256"] for sample in samples]
        if len(set(hashes)) != 1:
            raise RuntimeError(f"{label}: greedy token IDs differ across repeats")
        timings = [sample["token_events"] for sample in samples]
        ttft = [events[0][0] for events in timings]
        result = {
            "input_tokens": n_input,
            "output_tokens": n_output,
            "warmup": args.warmup,
            "greedy_token_ids_sha256": hashes[0],
            "ttft_ms": stats([value * 1000 for value in ttft]),
            "http_elapsed_ms": stats([row["elapsed_s"] * 1000 for row in samples]),
            "samples": samples,
        }
        if n_output == 1:
            # PP 用中位 TTFT 估算输入吞吐，计时也包含 HTTP 和首 token 生成。
            rate = n_input / statistics.median(ttft)
            result["input_tokens_per_ttft_s"] = rate
            print(f"{label}: {rate:.2f} input tok/s by TTFT", flush=True)
        else:
            # 去掉每条请求的首 token。ITL 为相邻生成事件的间隔，TPOT 按请求取均值。
            duration = [events[-1][0] - events[0][0] for events in timings]
            gaps = [(right[0] - left[0]) * 1000 for events in timings
                    for left, right in zip(events, events[1:])]
            decoded = n_output - 1
            rate = len(samples) * decoded / math.fsum(duration)
            result["decode_tokens_per_s"] = rate
            result["itl_ms"] = stats(gaps)
            result["tpot_ms"] = stats([value * 1000 / decoded for value in duration])
            print(f"{label}: {rate:.2f} decode tok/s", flush=True)
        results[label] = result
    return results


def concurrent(client, args):
    """用多个并发客户端同时发送固定长度请求，统计端到端吞吐和延迟。"""
    if (args.clients < 1 or args.requests < 1 or args.warmup < 0
            or args.input_len < 1 or args.output_len < 1):
        raise ValueError("Require positive clients/requests/input/output and warmup >= 0")
    # 所有客户端使用同一固定输入，保持每个请求的工作量一致。
    seed = client.tokenize("Explain how to merge two sorted arrays in linear time. "
                           "Give an example and discuss edge cases.\n")
    ids = make_bench_prompt(seed, args.input_len)

    def run_round(requests_per_client, collect):
        """启动本轮客户端，用屏障同时发请求，返回全部样本和失败信息。"""
        records = [[] for _ in range(args.clients)]
        errors = []
        barrier = threading.Barrier(args.clients)

        def worker(index):
            try:
                worker_client = Client(args.url, args.model, args.timeout)
                barrier.wait(timeout=max(args.timeout, 30))
                for request in range(requests_per_client):
                    started = time.perf_counter()
                    result = generate_fixed(
                        worker_client, ids, args.input_len, args.output_len
                    )
                    finished = time.perf_counter()
                    if collect:
                        records[index].append({
                            "client": index, "request": request,
                            "started_at": started, "finished_at": finished,
                            **result,
                        })
            except threading.BrokenBarrierError:
                pass
            except BaseException as exc:
                # 任一客户端失败时释放屏障，避免其他线程永久等待。
                errors.append((index, exc))
                barrier.abort()

        threads = [threading.Thread(target=worker, args=(index,), daemon=True)
                   for index in range(args.clients)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            index, exc = errors[0]
            raise RuntimeError(f"Concurrent client {index} failed: {exc}") from exc
        return [sample for group in records for sample in group]

    # 预热轮与正式测量使用相同的并发客户端数和请求形状。
    for _ in range(args.warmup):
        run_round(1, collect=False)
    samples = run_round(args.requests, collect=True)
    if len(samples) != args.clients * args.requests:
        raise RuntimeError(f"Expected {args.clients * args.requests} samples, "
                           f"got {len(samples)}")
    samples.sort(key=lambda sample: (sample["client"], sample["request"]))
    wall_start = min(sample["started_at"] for sample in samples)
    wall_end = max(sample["finished_at"] for sample in samples)
    wall_time = wall_end - wall_start
    if wall_time <= 0:
        raise RuntimeError("Concurrent benchmark wall time is not positive")
    # 用偏移保存并发时间线，避免暴露无跨进程意义的单调时钟原值。
    for sample in samples:
        sample["started_offset_s"] = sample.pop("started_at") - wall_start
        sample["finished_offset_s"] = sample.pop("finished_at") - wall_start

    ttft = [sample["token_events"][0][0] * 1000 for sample in samples]
    elapsed = [sample["elapsed_s"] * 1000 for sample in samples]
    gaps = [
        (right[0] - left[0]) * 1000
        for sample in samples
        for left, right in zip(sample["token_events"], sample["token_events"][1:])
    ]
    decode_time = [
        sample["token_events"][-1][0] - sample["token_events"][0][0]
        for sample in samples
    ]
    total_requests = args.clients * args.requests
    total_input = sum(sample["usage"]["prompt_tokens"] for sample in samples)
    total_output = sum(sample["usage"]["completion_tokens"] for sample in samples)
    token_hashes = {sample["token_ids_sha256"] for sample in samples}
    result = {
        "clients": args.clients,
        "requests_per_client": args.requests,
        "requests_total": total_requests,
        "input_tokens": args.input_len,
        "output_tokens": args.output_len,
        "warmup": args.warmup,
        "wall_time_s": wall_time,
        "requests_per_s": total_requests / wall_time,
        "input_tokens_per_s": total_input / wall_time,
        "output_tokens_per_s": total_output / wall_time,
        "total_tokens_per_s": (total_input + total_output) / wall_time,
        "ttft_ms": stats(ttft),
        "elapsed_ms": stats(elapsed),
        "distinct_token_hashes": len(token_hashes),
        "samples": samples,
    }
    if args.output_len > 1:
        decoded = args.output_len - 1
        result["itl_ms"] = stats(gaps)
        result["tpot_ms"] = stats([value * 1000 / decoded for value in decode_time])
    print(
        f"concurrent: clients={args.clients} requests={total_requests} "
        f"wall={wall_time:.3f}s output={result['output_tokens_per_s']:.2f} tok/s "
        f"total={result['total_tokens_per_s']:.2f} tok/s "
        f"TTFT p50={result['ttft_ms']['p50']:.1f} ms",
        flush=True,
    )
    return result


def perplexity(client, args):
    """按所选协议对语料分词并通过服务端 prompt logprob 计算困惑度。"""
    # 只有 PPL 依赖本地 tokenizer，性能和对话客户端可只用 Python 标准库。
    from transformers import AutoTokenizer

    if args.context < 2 or args.chunks < 0:
        raise ValueError("Require context >= 2 and chunks >= 0")
    if args.protocol == "llama":
        if args.context < 3:
            raise ValueError("Require context >= 3 for llama protocol")
        if args.stride is not None:
            raise ValueError("--stride is only valid with --protocol sliding")
    else:
        # 保留至少一个重叠 token，给后续窗口的首个计分位置提供上下文。
        stride = args.stride if args.stride is not None else args.context // 2
        if not 0 < stride < args.context:
            raise ValueError("Require 1 <= stride < context for sliding protocol")
    corpus = args.corpus.read_bytes()
    text = corpus.decode("utf-8")
    # 先核对短样本 ID，再本地分词整份语料，避免 HTTP /tokenize 的模型长度限制。
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    add_bos = False
    bos_id = None
    if args.protocol == "llama":
        if args.bos == "on":
            add_bos = True
        elif args.bos == "auto":
            add_bos = bool(getattr(tokenizer, "add_bos_token", False))
        bos_id = args.bos_token_id
        if bos_id is None:
            bos_id = getattr(tokenizer, "bos_token_id", None)
        if add_bos and bos_id is None:
            raise ValueError("BOS is enabled but no bos token id is available")
    special = args.protocol == "llama" and add_bos
    probe = text[:1024]
    if tokenizer.encode(probe, add_special_tokens=special) != client.tokenize(
            probe, add_special_tokens=special):
        raise RuntimeError("The local tokenizer does not match the server's token IDs")
    tokens = tokenizer.encode(
        text, add_special_tokens=special, truncation=False, verbose=False
    )
    if args.protocol == "llama" and add_bos and (not tokens or tokens[0] != bos_id):
        # 对齐 llama-perplexity：启用 BOS 时把 BOS 作为序列首 token。
        tokens = [bos_id, *tokens]
    if len(tokens) < 2:
        raise ValueError("Corpus must tokenize to at least two tokens")
    base_result = {
        "corpus": str(args.corpus),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "tokenizer": str(args.tokenizer),
        "protocol": args.protocol,
        "context": args.context,
        "corpus_tokens": len(tokens),
    }

    if args.protocol == "llama":
        if len(tokens) < 2 * args.context:
            raise ValueError(
                f"Corpus must tokenize to at least {2 * args.context} tokens "
                f"for llama protocol with context {args.context}"
            )
        first = args.context // 2
        chunk_max = len(tokens) // args.context
        chunks = chunk_max if args.chunks == 0 else min(args.chunks, chunk_max)
        windows = []
        for chunk in range(chunks):
            start = chunk * args.context
            prompt = tokens[start:start + args.context]
            model_prompt = list(prompt)
            if add_bos:
                model_prompt[0] = bos_id
            # prompt_logprobs=0 仍返回实际目标 ID 的 logprob，评分只使用 prompt 部分。
            result = client.request("/v1/completions", {
                "prompt": model_prompt, "max_tokens": 1, "temperature": 0,
                "add_special_tokens": False, "prompt_logprobs": 0,
                "return_token_ids": True,
            })
            choice = result["choices"][0]
            logprobs = choice["prompt_logprobs"]
            if (choice["prompt_token_ids"] != model_prompt or logprobs is None
                    or len(logprobs) != len(model_prompt)):
                raise RuntimeError(f"Mismatched prompt IDs or logprobs at offset {start}")
            nlls = []
            # 对齐 llama-perplexity 默认行为：每个独立 chunk 只计算后半段目标。
            for index in range(start + first + 1, start + args.context):
                entries = logprobs[index - start]
                target = entries.get(str(tokens[index])) if isinstance(entries, dict) else None
                value = target.get("logprob") if isinstance(target, dict) else None
                if value is None or not math.isfinite(value) or value == -9999.0:
                    raise RuntimeError(f"Invalid target logprob at token {index}")
                nlls.append(-value)
            nll = math.fsum(nlls)
            windows.append({
                "chunk": chunk, "prompt_offset": start,
                "first_target": start + first + 1, "target_tokens": len(nlls),
                "nll_sum": nll, "ppl": math.exp(nll / len(nlls)),
            })
            print(f"chunk {chunk + 1}/{chunks} targets={len(nlls)} "
                  f"ppl={windows[-1]['ppl']:.6f}", flush=True)
        scored = sum(row["target_tokens"] for row in windows)
        nll = math.fsum(row["nll_sum"] for row in windows)
        if scored == 0:
            raise RuntimeError("No target tokens were scored")
        ppl = math.exp(nll / scored)
        print(f"PPL {ppl:.6f}, protocol=llama, scored {scored} target tokens", flush=True)
        return {
            **base_result,
            "add_bos": add_bos,
            "bos_token_id": bos_id if add_bos else None,
            "chunks": chunks,
            "chunks_total": chunk_max,
            "ignored_tail_tokens": len(tokens) - chunk_max * args.context,
            "nll_sum": nll,
            "scored_tokens": scored,
            "complete_corpus": chunks == chunk_max,
            "ppl": ppl,
            "windows": windows,
        }

    windows = []
    # next_target 指向下一个未评分的全局位置。首 token 没有前文，从位置 1 开始评分。
    next_target = 1
    for offset in range(0, len(tokens) - 1, stride):
        prompt = tokens[offset:offset + args.context]
        end = offset + len(prompt)
        result = client.request("/v1/completions", {
            "prompt": prompt, "max_tokens": 1, "temperature": 0,
            "add_special_tokens": False, "prompt_logprobs": 0,
            "return_token_ids": True,
        })
        choice = result["choices"][0]
        logprobs = choice["prompt_logprobs"]
        # 先校验回显的 ID 和数组长度，再用窗口内下标读取目标位置。
        if (choice["prompt_token_ids"] != prompt or logprobs is None
                or len(logprobs) != len(prompt)):
            raise RuntimeError(f"Mismatched prompt IDs or logprobs at offset {offset}")
        nlls = []
        for index in range(next_target, end):
            # JSON 对象的词表 ID 是字符串。每个窗口只累计尚未评分的后缀。
            entries = logprobs[index - offset]
            target = entries.get(str(tokens[index])) if isinstance(entries, dict) else None
            value = target.get("logprob") if isinstance(target, dict) else None
            # 该接口用 -9999 表示下限，拒绝缺失值和无法用于有限 PPL 的值。
            if value is None or not math.isfinite(value) or value == -9999.0:
                raise RuntimeError(f"Invalid target logprob at token {index}")
            nlls.append(-value)
        nll = math.fsum(nlls)
        windows.append({
            "prompt_offset": offset, "first_target": next_target,
            "target_tokens": len(nlls), "nll_sum": nll,
            "ppl": math.exp(nll / len(nlls)),
        })
        print(f"window {len(windows)} targets={len(nlls)} "
              f"ppl={windows[-1]['ppl']:.6f}", flush=True)
        next_target = end
        # chunks=0 不设窗数限制，继续直到覆盖语料末尾。
        if end == len(tokens) or len(windows) == args.chunks:
            break
    # 全局 PPL 按实际计分 token 加权，使用总 NLL 除以总计分数后取指数。
    scored = sum(row["target_tokens"] for row in windows)
    nll = math.fsum(row["nll_sum"] for row in windows)
    if scored == 0:
        raise RuntimeError("No target tokens were scored")
    ppl = math.exp(nll / scored)
    result = {
        **base_result,
        "stride": stride,
        "nll_sum": nll,
        "scored_tokens": scored,
        "complete_corpus": next_target == len(tokens),
        "ppl": ppl,
        "windows": windows,
    }
    print(f"PPL {ppl:.6f}, protocol=sliding, scored {scored}/{len(tokens) - 1} "
          "target tokens", flush=True)
    return result


def chat(client, args):
    """运行单问、固定用例或终端多轮对话，并保存收到的回复。"""
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be positive")
    # conversation 作为下一轮上下文，exchanges 则保存所有执行过的问答。
    conversation = []
    exchanges = []

    def ask(question, *, keep_history):
        """发送一轮对话，按需将问答追加到下次请求的历史。"""
        messages = [*conversation, {"role": "user", "content": question}]
        # 用贪心采样和非思考模板生成可见回答，接收时立即打印文本。
        response = client.stream("/v1/chat/completions", {
            "messages": messages, "temperature": 0, "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }, show=True)
        if not response["text"].strip():
            raise RuntimeError("The chat response contains no visible text")
        if events := response["token_events"]:
            # 单独打印用量与首 token 延迟、prefill/decode 汇总，保留 stdout 中的回答文本。
            prompt_tokens = response["usage"]["prompt_tokens"]
            output_tokens = response["usage"]["completion_tokens"]
            ttft = events[0][0]
            prefill_tok_s = prompt_tokens / ttft if ttft > 0 else 0.0
            decode_time = events[-1][0] - events[0][0]
            decode_tok_s = (
                (output_tokens - 1) / decode_time
                if decode_time > 0 and output_tokens > 1
                else 0.0
            )
            avg_itl_ms = (
                decode_time / (output_tokens - 1) * 1000.0
                if output_tokens > 1
                else 0.0
            )
            print(
                f"[{prompt_tokens} input, {output_tokens} output, "
                f"TTFT {ttft:.3f} s, prefill {prefill_tok_s:.1f} tok/s, "
                f"decode {decode_tok_s:.1f} tok/s, avg ITL {avg_itl_ms:.1f} ms]",
                file=sys.stderr,
                flush=True,
            )
        exchanges.append({"prompt": question, **response})
        if keep_history:
            conversation.append(messages[-1])
            conversation.append({"role": "assistant", "content": response["text"]})

    if args.mode == "chat":
        # 读到 EOF 时结束交互，让上层保存累积的问答。
        while True:
            try:
                question = input("> ").strip()
            except EOFError:
                break
            if question in {"/exit", "/quit"}:
                break
            if question:
                ask(question, keep_history=True)
    elif args.mode == "ask":
        # 没有 --prompt 时从终端读取一次问题。
        ask(args.prompt or input("Question: "), keep_history=False)
    elif args.mode in {"short", "long", "both"}:
        # 固定短测和长测各自发送独立的请求，便于重复比较。
        if args.mode in {"short", "both"}:
            ask("用两句话说明为什么天空看起来是蓝色的。", keep_history=False)
        if args.mode in {"long", "both"}:
            # 默认长上下文与 Kimi external_validation/data/long_prompt.txt 对齐，
            # 约 5000 token，配合服务端默认 8192 上下文不会被截断。
            long_prompt = (
                args.long_prompt
                if args.long_prompt
                else Path(__file__).with_name("data") / "long_prompt.txt"
            )
            context = long_prompt.read_text(encoding="utf-8")
            question = "\nWhat is the main content of the passage above? Answer briefly."
            ask(context + question, keep_history=False)
    else:
        # 未命中预设模式的第一个位置参数直接作为单问文本。
        ask(args.mode, keep_history=False)
    return {"messages": exchanges}


def fetch_frontend(url, timeout):
    """访问浏览器前端地址，返回状态码、内容类型和响应字节数。"""
    host = urlsplit(url).hostname
    urlopen_fn = (
        build_opener(ProxyHandler({})).open
        if host in {"127.0.0.1", "::1", "localhost"}
        else urlopen
    )
    request = Request(url)
    try:
        with urlopen_fn(request, timeout=timeout) as response:
            return (response.status, response.headers.get_content_type(),
                    len(response.read()))
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace") or exc.reason
        raise RuntimeError(f"{url} HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"连接 {url} 失败，{exc.reason}") from exc


def webui(client, args):
    """验证浏览器/Open WebUI 所需的健康、模型列表、流式对话和可选前端。"""
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be positive")
    health_status, _ = client.get_text("/health")
    if health_status != 200:
        raise RuntimeError(f"/health returned HTTP {health_status}")
    models_status, models_body = client.get_text("/v1/models")
    if models_status != 200:
        raise RuntimeError(f"/v1/models returned HTTP {models_status}")
    try:
        models = json.loads(models_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid /v1/models JSON: {exc}") from exc
    data = models.get("data", []) if isinstance(models, dict) else []
    model_ids = [row["id"] for row in data
                 if isinstance(row, dict) and isinstance(row.get("id"), str)]
    if client.model not in model_ids:
        raise RuntimeError(
            f"Model {client.model!r} is not listed in /v1/models: {model_ids}"
        )
    response = client.stream("/v1/chat/completions", {
        "messages": [{"role": "user", "content": args.prompt}],
        "temperature": 0, "max_tokens": args.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    if not response["text"].strip():
        raise RuntimeError("The webui chat response contains no visible text")
    result = {
        "health": {"status": health_status},
        "models": model_ids,
        "chat": response,
        "frontend": None,
    }
    if args.frontend_url:
        status, content_type, size = fetch_frontend(args.frontend_url, args.timeout)
        if status != 200 or size == 0:
            raise RuntimeError(
                f"Frontend {args.frontend_url} returned HTTP {status}, bytes={size}"
            )
        result["frontend"] = {
            "url": args.frontend_url, "status": status,
            "content_type": content_type, "bytes": size,
        }
    print(f"WebUI API check passed: models={model_ids}", flush=True)
    return result


def main():
    """解析入口参数，执行对应测试并将结果写入一个新 JSON 文件。"""
    # 各测试共用连接设置和结果路径。显式命令行参数覆盖环境变量默认值。
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--url", default=os.getenv("BASE_URL", "http://127.0.0.1:8000"),
        help="服务基地址，默认取 BASE_URL 或 http://127.0.0.1:8000",
    )
    shared.add_argument(
        "--model", default=os.getenv("SERVED_MODEL", "qwen35b"),
        help="请求中的模型名，默认取 SERVED_MODEL 或 qwen35b",
    )
    shared.add_argument("--timeout", type=float, default=120, help="HTTP 超时秒数，默认 120")
    shared.add_argument("--output", type=Path, help="保存到新 JSON 文件，默认位于 results/")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode_name", required=True)
    # 在线并发压测由 bench.sh 直接转交原生 vLLM CLI，此处定义固定矩阵的参数。
    speed = modes.add_parser(
        "bench", parents=[shared], description="固定输入和输出长度，串行测量 HTTP 吞吐与延迟。",
        epilog="在线并发压测的参数见 ./bench.sh online --help。",
    )
    speed.add_argument(
        "profile", choices=("smoke", "full"), default="full", nargs="?",
        help="smoke 测 PP512 和 TG8，full 跑完整矩阵（默认）",
    )
    speed.add_argument("--repeats", type=int, default=3, help="每组请求次数，默认 3")
    speed.add_argument("--warmup", type=int, default=1, help="每个形状正式测量前的预热次数，默认 1")
    # 多客户端并发压测：服务端需相应提高 MAX_NUM_SEQS 才能同时调度全部请求。
    multi = modes.add_parser(
        "concurrent", parents=[shared],
        description="多个客户端同时发送流式请求，测量并发吞吐和延迟。",
    )
    multi.add_argument("--clients", type=int, default=4, help="并发客户端数，默认 4")
    multi.add_argument(
        "--requests", type=int, default=4,
        help="每个客户端串行发送的请求数，默认 4；总请求数为 clients × requests",
    )
    multi.add_argument("--input-len", type=int, default=512, help="每个请求的输入 token 数，默认 512")
    multi.add_argument("--output-len", type=int, default=32, help="每个请求生成的 token 数，默认 32")
    multi.add_argument(
        "--warmup", type=int, default=1,
        help="正式测量前的并发预热轮数（每客户端每轮一请求），默认 1",
    )
    # PPL 的位置参数定义评分数量，另外可调整语料、tokenizer 和滑窗。
    score = modes.add_parser(
        "ppl", parents=[shared], description="对文本分词并通过服务端 logprob 计算困惑度。",
    )
    score.add_argument(
        "chunks", type=int, default=4, nargs="?",
        help="默认 4；0 遍历整个文件（llama 协议为全部完整 chunk）",
    )
    corpus = Path.home() / "models/wikitext-2-raw/wiki.test.raw"
    score.add_argument(
        "--corpus", type=Path, default=corpus,
        help="UTF-8 语料，默认 ~/models/wikitext-2-raw/wiki.test.raw",
    )
    score.add_argument(
        "--tokenizer", type=Path,
        default=os.getenv("MODEL", Path.home() / "models/Qwen3.6-35B-A3B-BF16"),
        help="服务使用的本地 tokenizer 目录，默认取 MODEL 或本地千问 35B 模型目录",
    )
    score.add_argument(
        "--context", type=int, default=512, help="每窗最多送入的语料 token 数，默认 512",
    )
    score.add_argument(
        "--stride", type=int, help="仅 sliding 协议的窗口位移 token 数，默认 context // 2",
    )
    score.add_argument(
        "--protocol", choices=("llama", "sliding"), default="llama",
        help="llama 对齐 llama-perplexity 默认口径（默认）；sliding 为带重叠滑窗",
    )
    score.add_argument(
        "--bos", choices=("auto", "on", "off"), default="auto",
        help="llama 协议 BOS 处理，默认按本地 tokenizer 属性自动判断",
    )
    score.add_argument(
        "--bos-token-id", type=int, help="覆盖 llama 协议使用的 BOS token ID",
    )
    # 对话支持预设模式，也可将首个位置参数当作单问文本。
    dialogue = modes.add_parser(
        "cli", parents=[shared], description="在终端流式运行单问、固定用例或多轮对话。",
    )
    dialogue.add_argument(
        "mode", default="chat", nargs="?",
        help="chat（默认）、ask、short、long、both，也可直接传问题",
    )
    dialogue.add_argument("--prompt", help="ask 模式的问题文本")
    dialogue.add_argument(
        "--long-prompt", type=Path, help="long 或 both 模式的 UTF-8 上下文文件",
    )
    dialogue.add_argument(
        "--max-tokens", type=int, default=512, help="每轮最多生成的 token 数，默认 512",
    )
    portal = modes.add_parser(
        "webui", parents=[shared],
        description="验证 OpenAI 兼容服务及可选 WebUI 前端的健康、模型列表和流式对话。",
    )
    portal.add_argument(
        "--prompt", default="Say hello in one short sentence.",
        help="WebUI 流式检查使用的提示词",
    )
    portal.add_argument(
        "--max-tokens", type=int, default=16, help="WebUI 流式检查最多生成的 token 数，默认 16",
    )
    portal.add_argument(
        "--frontend-url", help="可选浏览器前端地址，例如 Open WebUI 的 http://127.0.0.1:3000",
    )
    args = parser.parse_args()
    client = Client(args.url, args.model, args.timeout)
    try:
        run = {"bench": bench, "concurrent": concurrent, "ppl": perplexity,
               "cli": chat, "webui": webui}[args.mode_name]
        result = run(client, args)
        # 默认用 UTC 时间和进程号命名，避免不同测试覆盖已有文件。
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        filename = f"{args.mode_name}-{stamp}-{os.getpid()}.json"
        output = args.output or Path("results") / filename
        output.parent.mkdir(parents=True, exist_ok=True)
        # 使用独占创建模式，提供的输出路径已存在时保留原文件。
        with output.open("x", encoding="utf-8") as stream:
            json.dump({"base_url": args.url, "model": args.model, **result}, stream,
                      indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(f"Saved {output}")
    except (OSError, ValueError, RuntimeError, OverflowError, EOFError) as exc:
        # 常见输入、HTTP 和写盘失败以非零状态退出，供 shell 驱动判断失败。
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
