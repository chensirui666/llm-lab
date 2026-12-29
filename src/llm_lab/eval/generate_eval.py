"""无 KV 缓存的确定性生成，以及格式遵循、基础算术的逐题判分与续评。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .choices import _chat_prompt, _encode, _summarize_groups
from .format_rules import verify_format_item
from .manifest import atomic_writer
from .math_rules import verify_math_item

if TYPE_CHECKING:
    from llm_lab.utils.device import RuntimeEnv

    from .loader import LoadedEvalModel


def greedy_generate_one(
    loaded: LoadedEvalModel,
    prompt_ids: Sequence[int],
    runtime: RuntimeEnv,
    *,
    max_new_tokens: int,
    stop_token_ids: Sequence[int],
    text_stop_strings: Sequence[str] = (),
) -> dict[str, Any]:
    """停止 token 不入回复。文本边界可能落在 token 内，只裁剪 text，保留生成轨迹。"""
    import torch

    from .loader import forward_logits

    if not prompt_ids or max_new_tokens <= 0 or loaded.max_seq_len <= 0:
        raise ValueError("prompt_ids 不能为空，max_new_tokens 与 max_seq_len 必须为正")
    if any(not marker for marker in text_stop_strings):
        raise ValueError("文本停止串不能为空")
    window = loaded.max_seq_len
    history = list(prompt_ids[-window:])
    token_ids = []
    reason = "max_new_tokens"
    text = ""
    with torch.inference_mode(), runtime.autocast():
        for _ in range(max_new_tokens):
            inputs = torch.tensor([history[-window:]], device=runtime.device, dtype=torch.long)
            logits = forward_logits(loaded, inputs)[0, -1]
            token = int(logits.float().argmax(dim=-1).item())
            if token in stop_token_ids:
                reason = "stop_token"
                break
            token_ids.append(token)
            history.append(token)
            if text_stop_strings:
                # 合并解码才能正确处理跨 token 的 UTF-8 字符和多 token 停止串。
                text = loaded.tokenizer.decode(token_ids, skip_special_tokens=False)
                positions = [text.find(marker) for marker in text_stop_strings]
                boundary = min((pos for pos in positions if pos >= 0), default=None)
                if boundary is not None:
                    text = text[:boundary]
                    reason = "stop_string"
                    break
    if not text_stop_strings:
        text = loaded.tokenizer.decode(token_ids, skip_special_tokens=False)
    return {
        "text": text,
        "token_ids": token_ids,
        "num_tokens": len(token_ids),
        "natural_stop": reason != "max_new_tokens",
        "stop_reason": reason,
    }


def _generation_summary(rows: list[dict], task: str) -> dict:
    count = len(rows)
    summary = {
        "count": count,
        "natural_stop_rate": sum(r["natural_stop"] for r in rows) / (count or 1),
    }
    accuracy = sum(r["passed"] for r in rows) / (count or 1)
    if task == "format":
        checks = sum(r["checks_total"] for r in rows)
        summary["prompt_strict_acc"] = accuracy
        summary["inst_strict_acc"] = sum(r["checks_passed"] for r in rows) / (checks or 1)
    else:
        summary["accuracy"] = accuracy
    return summary


def _evaluate_generation(
    loaded: LoadedEvalModel,
    items: Sequence[dict],
    runtime: RuntimeEnv,
    *,
    task: str,
    mode: str,
    max_new_tokens: int,
    system_prompt: str | None,
    partial_path: str | Path | None,
) -> dict:
    tokenizer = loaded.tokenizer
    if mode == "chat":
        from llm_lab.chat.template import ChatFormatter

        formatter = ChatFormatter(tokenizer)
        stops = [t for t in (loaded.im_end_token_id, loaded.eos_token_id) if t is not None]
        markers = ()
    elif mode == "base":
        formatter = None
        stops = [loaded.eos_token_id]
        markers = ("\n\n问题：", "\n\nQ:")
    else:
        raise ValueError("mode 必须为 base 或 chat")
    verify = verify_format_item if task == "format" else verify_math_item
    path = Path(partial_path) if partial_path is not None else None
    completed = {}
    if path is not None:
        config = {
            "task": task,
            "mode": mode,
            "max_new_tokens": max_new_tokens,
            "system_prompt": system_prompt,
            "source_kind": loaded.source_kind,
            "model_path": str(loaded.metadata.get("path", "")),
            "tokenizer_path": str(loaded.metadata.get("tokenizer_path", "")),
            "step": loaded.metadata.get("step"),
            "max_seq_len": loaded.max_seq_len,
            "stop_token_ids": stops,
        }
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("config") != config:
                raise ValueError(f"{path} 的模型或生成配置不匹配，不能续评")
            completed = {row["id"]: row for row in saved["rows"]}

    rows = []
    for item in items:
        item_id = item["id"]
        cached = completed.get(item_id)
        if cached is not None and all(cached.get(k) == v for k, v in item.items()):
            rows.append(cached)
            continue
        if formatter is None:
            prompt_ids = _encode(tokenizer, f"问题：{item['prompt']}\n回答：")
        else:
            prompt_ids = _chat_prompt(formatter, item["prompt"], system_prompt)
        reply = greedy_generate_one(
            loaded,
            prompt_ids,
            runtime,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stops,
            text_stop_strings=markers,
        )
        row = {**item, **reply, **verify(reply["text"], item)}
        rows.append(row)
        if path is not None:
            completed[item_id] = row
            with atomic_writer(path) as stream:
                json.dump(
                    {"config": config, "rows": list(completed.values())},
                    stream,
                    ensure_ascii=False,
                    allow_nan=False,
                )
    keys = ("category",) if task == "format" else ("suite", "subtask")
    summary = _summarize_groups(rows, keys, lambda group: _generation_summary(group, task))
    return {"summary": summary, "rows": rows}


def evaluate_format(
    loaded: LoadedEvalModel,
    items: Sequence[dict],
    runtime: RuntimeEnv,
    *,
    mode: str = "chat",
    max_new_tokens: int = 160,
    system_prompt: str | None = None,
    partial_path: str | Path | None = None,
) -> dict[str, Any]:
    return _evaluate_generation(
        loaded, items, runtime, task="format", mode=mode, max_new_tokens=max_new_tokens,
        system_prompt=system_prompt, partial_path=partial_path,
    )


def evaluate_math(
    loaded: LoadedEvalModel,
    items: Sequence[dict],
    runtime: RuntimeEnv,
    *,
    mode: str = "chat",
    max_new_tokens: int = 128,
    system_prompt: str | None = None,
    partial_path: str | Path | None = None,
) -> dict[str, Any]:
    return _evaluate_generation(
        loaded, items, runtime, task="math", mode=mode, max_new_tokens=max_new_tokens,
        system_prompt=system_prompt, partial_path=partial_path,
    )
