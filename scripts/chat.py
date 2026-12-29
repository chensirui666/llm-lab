"""使用本地 M7 权重流式聊天，或逐行评测 JSONL 中的 prompt / messages。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_lab.chat.template import IM_END_TOKEN_ID, ChatFormatter, contains_control_token
from llm_lab.eval.manifest import atomic_writer, iter_jsonl
from llm_lab.tokenizer import load_tokenizer

if TYPE_CHECKING:
    from llm_lab.chat import GenerationConfig
    from llm_lab.model import ModernLLM

Message = dict[str, str]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="outputs/v1_m7_sft/best_model.pt")
    parser.add_argument("--model-config", help="权重缺少模型配置时使用的 YAML")
    parser.add_argument("--tokenizer", default="outputs/tokenizer/tokenizer.json")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--system", help="默认系统提示，题目自带的 system 优先")
    parser.add_argument("--temperature", type=float, default=0.7, help="设为 0 使用贪婪解码")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-prompts", metavar="JSONL", help="每行一个 prompt 或 messages 对象")
    parser.add_argument("--out", metavar="JSON", help="同时保存批测报告")
    args = parser.parse_args(argv)
    if args.out and not args.eval_prompts:
        parser.error("--out 仅可与 --eval-prompts 一起使用")
    if args.system and contains_control_token(args.system):
        parser.error("--system 含有控制符")
    return args


def trim_conversation_history(
    formatter: ChatFormatter,
    messages: Sequence[Message],
    max_prompt_tokens: int,
    *,
    reserve_tokens: int = 0,
) -> list[Message]:
    """按完整轮次淘汰最早的历史，保留可选 system、最新 user 和生成头。"""
    history = list(messages)
    size = len(formatter.format_prompt(history))
    start = int(history[0]["role"] == "system")
    if (len(history) - start) % 2 != 1 or any(
        msg["role"] != ("assistant" if i % 2 else "user") for i, msg in enumerate(history[start:])
    ):
        raise ValueError("可选 system 之后须按 user、assistant 交替，且以 user 结尾")
    if not history[-1]["content"].strip():
        raise ValueError("最新 user 消息不能为空")
    # 尽量为回复留出空间，但绝不为了留足预算而截断 system 或当前问题。
    while size + reserve_tokens > max_prompt_tokens and len(history) > start + 1:
        # ChatML 逐条编码。移除整轮的长度时，不能重复扣掉 assistant 生成头。
        pair = history[start : start + 2]
        size -= len(formatter.format_prompt(pair, add_generation_prompt=False))
        del history[start : start + 2]
    if size > max_prompt_tokens:
        raise ValueError(f"system 与最新 user 需要 {size} 个 token，超过上限 {max_prompt_tokens}")
    return history


def _reply(
    model: ModernLLM,
    formatter: ChatFormatter,
    config: GenerationConfig,
    messages: list[Message],
    *,
    stream: bool,
) -> dict:
    from llm_lab.chat import stream_generate

    window = model.config.max_seq_len
    # 最后一个 token 由窗口内的最后一个位置预测，无需再次作为输入。
    history = trim_conversation_history(
        formatter, messages, window, reserve_tokens=config.max_new_tokens - 1
    )
    prompt = formatter.format_prompt(history)
    limit = min(config.max_new_tokens, window - len(prompt) + 1)
    parts = []
    if stream:
        print("助手> ", end="", flush=True)
    started = time.perf_counter()
    for chunk in stream_generate(
        model, formatter.tokenizer, prompt, replace(config, max_new_tokens=limit)
    ):
        parts.append(chunk.text)
        if stream and chunk.text:
            print(chunk.text, end="", flush=True)
    speed = chunk.step / (time.perf_counter() - started)
    stop_id = chunk.token_id if chunk.is_stop else None
    if chunk.is_stop:
        reason = "im_end" if stop_id == IM_END_TOKEN_ID else "eos"
    else:
        reason = "context_limit" if limit < config.max_new_tokens else "max_new_tokens"
    if stream:
        print(f"\n[{chunk.step} tokens · {speed:.2f} tok/s · {reason}]")
    return {
        "messages": history,
        "answer": "".join(parts),
        "generated_tokens": chunk.step,
        "stop_token_id": stop_id,
        "natural_stop": stop_id == IM_END_TOKEN_ID,
        "stop_reason": reason,
        "tokens_per_second": speed,
    }


def _system(text: str | None) -> list[Message]:
    return [{"role": "system", "content": text}] if text else []


def _evaluate(args, model, formatter, config) -> None:
    results = []
    for line, row in iter_jsonl(Path(args.eval_prompts)):
        try:
            if "prompt" in row and "messages" not in row:
                messages = [{"role": "user", "content": row["prompt"]}]
            elif isinstance(row.get("messages"), list) and row["messages"] and "prompt" not in row:
                messages = row["messages"]
            else:
                raise ValueError("每题请提供 prompt 字符串或非空 messages 列表")
            if not isinstance(messages[0], dict) or messages[0].get("role") != "system":
                messages = _system(args.system) + messages
            results.append(_reply(model, formatter, config, messages, stream=False))
        except ValueError as exc:
            raise ValueError(f"{args.eval_prompts}:{line}: {exc}") from exc
    if not results:
        raise ValueError(f"{args.eval_prompts} 没有评测题目")
    report = {
        "results": results,
        "natural_stop_rate": sum(r["natural_stop"] for r in results) / len(results),
    }
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        with atomic_writer(Path(args.out)) as file:
            file.write(output + "\n")
    print(output)


def _interact(args, model, formatter, config) -> None:
    system = _system(args.system)
    history = system.copy()
    print(f"{args.model} · {next(model.parameters()).device} · 窗口 {model.config.max_seq_len}")
    print("/clear 清空对话 · /system <text> 设置提示 · /history 历史 · /params 参数 · /exit 退出")
    while True:
        try:
            text = input("你> ").strip()
            if text == "/exit":
                return
            if not text:
                continue
            if text == "/clear":
                history = system.copy()
                print("已清空对话。")
            elif text == "/system" or text.startswith("/system "):
                content = text.removeprefix("/system").strip()
                if contains_control_token(content):
                    raise ValueError("system 含有控制符")
                history = history[len(system) :]
                system = _system(content)
                history = system + history
                print("已更新系统提示。" if system else "已移除系统提示。")
            elif text == "/history":
                print(json.dumps(history, ensure_ascii=False, indent=2))
            elif text == "/params":
                print(json.dumps(asdict(config), indent=2))
            else:
                messages = [*history, {"role": "user", "content": text}]
                result = _reply(model, formatter, config, messages, stream=True)
                if contains_control_token(result["answer"]):
                    print("回复含有控制符，本轮未写入历史。")
                    continue
                history = result["messages"] + [{"role": "assistant", "content": result["answer"]}]
        except ValueError as exc:
            print(f"输入无效：{exc}", file=sys.stderr)
        except (EOFError, KeyboardInterrupt):
            print()
            return


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    from llm_lab.chat import GenerationConfig
    from llm_lab.train.sft import load_model_for_inference
    from llm_lab.utils import detect_runtime

    config = GenerationConfig(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    device = detect_runtime(args.device).device
    model, _ = load_model_for_inference(args.model, args.model_config, device)
    formatter = ChatFormatter(load_tokenizer(args.tokenizer))
    if len(formatter.tokenizer.get_vocab()) != model.config.vocab_size:
        raise ValueError("模型与 tokenizer 的 vocab_size 不一致")
    if args.eval_prompts:
        _evaluate(args, model, formatter, config)
    else:
        _interact(args, model, formatter, config)


if __name__ == "__main__":
    main()
