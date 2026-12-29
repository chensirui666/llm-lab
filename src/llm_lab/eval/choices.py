"""按完整候选的条件对数似然打分，主指标的长度单位是 UTF-8 字节。"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .manifest import atomic_writer

if TYPE_CHECKING:
    import torch

    from llm_lab.chat.template import ChatFormatter
    from llm_lab.utils.device import RuntimeEnv

    from .loader import LoadedEvalModel


def _encode(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


def _chat_prompt(formatter: ChatFormatter, content: str, system_prompt: str | None) -> list[int]:
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})
    return formatter.format_prompt(
        messages, add_generation_prompt=True, reject_control_tokens=False
    )


def _choice_formatter(tokenizer: Any, mode: str) -> ChatFormatter | None:
    if mode == "base":
        return None
    if mode != "chat":
        raise ValueError("mode 必须为 base 或 chat")
    from llm_lab.chat.template import ChatFormatter

    try:
        return ChatFormatter(tokenizer)
    except (ValueError, AttributeError) as exc:
        warnings.warn(
            f"分词器不符合 M1 ChatML 三个控制符约定，选择题回退到纯文本 prompt：{exc}",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def _context_ids(
    item: dict, tokenizer: Any, formatter: ChatFormatter | None, system_prompt: str | None
) -> list[int]:
    if formatter is None:
        return _encode(tokenizer, item["prompt"])
    suffix = r"\s*(?:答案：|Answer:)\s*$"
    prompt = re.sub(suffix, "", item["prompt"]).strip()
    raw = re.sub(suffix, "", item.get("question_raw") or "").strip()
    if prompt != raw:
        prompt = re.sub(r"^(?:问题：|Question:)\s*", "", prompt)
    # 只有去掉包装后没有额外材料时才取原题。标点差异也不能导致阅读材料丢失。
    question = raw if raw and prompt in raw else prompt
    return _chat_prompt(formatter, question, system_prompt)


def encode_choice_context(
    item: dict, tokenizer: Any, *, mode: str = "base", system_prompt: str | None = None
) -> list[int]:
    return _context_ids(item, tokenizer, _choice_formatter(tokenizer, mode), system_prompt)


def _full_ids(
    context: Sequence[int], choice: Sequence[int], limit: int
) -> tuple[list[int], bool]:
    if not context or not choice:
        raise ValueError("context_ids 与 choice_ids 均不能为空")
    if len(choice) >= limit:
        raise ValueError("候选长度必须小于 max_seq_len，以保留至少一个上下文 token")
    available = limit - len(choice)
    return [*context[-available:], *choice], len(context) > available


def _sum_lls(token_lls: torch.Tensor) -> float:
    # Apple MPS 不能构建 float64 张量，只把已选出的 token 分数搬到 CPU。
    if token_lls.device.type == "mps":
        token_lls = token_lls.cpu()
    return token_lls.double().sum().item()


def score_choices_single(
    loaded: LoadedEvalModel,
    context_ids: Sequence[int],
    choice_ids_list: Sequence[Sequence[int]],
    runtime: RuntimeEnv,
) -> tuple[list[float], int]:
    """单候选、无填充的参考实现。最后一个上下文 token 预测候选的第一个 token。"""
    import torch
    import torch.nn.functional as F

    from .loader import forward_logits

    scores = []
    truncated_count = 0
    with torch.inference_mode():
        for choice in choice_ids_list:
            ids, truncated = _full_ids(context_ids, choice, loaded.max_seq_len)
            truncated_count += truncated
            inputs = torch.tensor([ids], dtype=torch.long, device=runtime.device)
            with runtime.autocast():
                logits = forward_logits(loaded, inputs)
            start = len(ids) - len(choice) - 1
            log_probs = F.log_softmax(logits[0, start:-1].float(), dim=-1)
            targets = inputs[0, start + 1 :].unsqueeze(-1)
            scores.append(_sum_lls(log_probs.gather(-1, targets)))
    return scores, truncated_count


def score_choices_batched(
    loaded: LoadedEvalModel,
    requests: Sequence[tuple[Sequence[int], Sequence[int]]],
    runtime: RuntimeEnv,
    *,
    batch_size: int = 16,
) -> tuple[list[float], int]:
    """每批动态右填充。因果注意力保证右侧 pad 不会影响真实 token。"""
    import torch
    import torch.nn.functional as F

    from .loader import forward_logits

    if batch_size <= 0:
        raise ValueError("batch_size 必须为正数")
    scores = []
    truncated_count = 0
    with torch.inference_mode():
        for offset in range(0, len(requests), batch_size):
            batch = requests[offset : offset + batch_size]
            sequences, lengths, starts = [], [], []
            for context, choice in batch:
                ids, truncated = _full_ids(context, choice, loaded.max_seq_len)
                truncated_count += truncated
                sequences.append(ids)
                lengths.append(len(choice))
                starts.append(len(ids) - len(choice) - 1)
            width = max(map(len, sequences))
            padded = [ids + [loaded.pad_token_id] * (width - len(ids)) for ids in sequences]
            inputs = torch.tensor(padded, dtype=torch.long, device=runtime.device)
            with runtime.autocast():
                logits = forward_logits(loaded, inputs)
            # 只在候选对应的位置计算全词表分布，避免把整段上下文转成 FP32。
            spans = list(zip(starts, lengths, strict=True))
            selected = torch.cat([logits[i, s : s + n] for i, (s, n) in enumerate(spans)])
            del logits
            targets = torch.cat([inputs[i, s + 1 : s + n + 1] for i, (s, n) in enumerate(spans)])
            token_lls = F.log_softmax(selected.float(), dim=-1).gather(-1, targets[:, None])
            # 一次同步整个 batch，逐候选在 CPU 以 float64 累加。
            scores.extend(_sum_lls(part) for part in token_lls.cpu().split(lengths))
    return scores, truncated_count


def choice_item_metrics(
    raw_lls: Sequence[float], choice_texts: Sequence[str], gold: int
) -> dict[str, Any]:
    count = len(raw_lls)
    if count < 2 or count != len(choice_texts) or not 0 <= gold < count:
        raise ValueError("至少需要两个候选，候选与分数必须等长，gold 必须为合法下标")
    byte_lengths = [len(text.encode("utf-8")) for text in choice_texts]
    if not all(byte_lengths):
        raise ValueError("候选的 UTF-8 字节数必须为正")
    norm_scores = [ll / size for ll, size in zip(raw_lls, byte_lengths, strict=True)]
    pred_norm = max(range(count), key=norm_scores.__getitem__)
    pred_raw = max(range(count), key=raw_lls.__getitem__)
    weights = [math.exp(ll - raw_lls[pred_raw]) for ll in raw_lls]
    return {
        "byte_lengths": byte_lengths,
        "norm_scores": norm_scores,
        "pred_norm": pred_norm,
        "pred_raw": pred_raw,
        "correct_norm": pred_norm == gold,
        "correct_raw": pred_raw == gold,
        "margin": norm_scores[gold] - max(v for i, v in enumerate(norm_scores) if i != gold),
        "gold_prob": weights[gold] / math.fsum(weights),
    }


def _summarize_groups(
    rows: list[dict], keys: Sequence[str], summarize: Callable[[list[dict]], dict]
) -> dict:
    summary = {"overall": summarize(rows)}
    for key in keys:
        groups = defaultdict(list)
        for row in rows:
            groups[row.get(key, "unknown")].append(row)
        summary[f"by_{key}"] = {label: summarize(group) for label, group in groups.items()}
    return summary


def _choice_summary(rows: list[dict]) -> dict:
    count = len(rows)
    return {
        "count": count,
        "acc_norm": sum(r["correct_norm"] for r in rows) / (count or 1),
        "acc_raw": sum(r["correct_raw"] for r in rows) / (count or 1),
        "mean_margin": math.fsum(r["margin"] for r in rows) / (count or 1),
        "mean_gold_prob": math.fsum(r["gold_prob"] for r in rows) / (count or 1),
    }


def _matches_choice_item(row: dict, item: dict) -> bool:
    # 用原始分数还原输出字段，确保输入字段被删掉时也能识别题目变化。
    metrics = choice_item_metrics(row["raw_lls"], row["choices"], row["gold"])
    return row == {**item, "raw_lls": row["raw_lls"], **metrics}


def evaluate_choices(
    loaded: LoadedEvalModel,
    items: Sequence[dict],
    runtime: RuntimeEnv,
    *,
    mode: str = "base",
    batch_size: int = 16,
    system_prompt: str | None = None,
    verify_first: int = 3,
    partial_path: str | Path | None = None,
) -> dict[str, Any]:
    if batch_size <= 0 or verify_first < 0:
        raise ValueError("batch_size 必须为正数，verify_first 必须非负")
    tokenizer = loaded.tokenizer
    formatter = _choice_formatter(tokenizer, mode)
    rows, verification = [], []
    result = {"rows": rows, "truncated_count": 0, "verification": verification}
    path = Path(partial_path) if partial_path is not None else None
    if path is not None:
        config = {
            "task": "choices",
            "mode": mode,
            "system_prompt": system_prompt,
            "batch_size": batch_size,
            "verify_first": verify_first,
            "source_kind": loaded.source_kind,
            "model_path": str(loaded.metadata.get("path", "")),
            "tokenizer_path": str(loaded.metadata.get("tokenizer_path", "")),
            "step": loaded.metadata.get("step"),
            "max_seq_len": loaded.max_seq_len,
            "device": str(runtime.device),
            "use_amp": runtime.use_amp,
            "amp_dtype": str(runtime.amp_dtype),
        }
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("config") != config:
                raise ValueError(f"{path} 的模型或选择题配置不匹配，不能续评")
            # 截断数按整批累计，只有完整前缀才能复用。切换快测和全卷时允许重算。
            prefix = saved["rows"]
            if len(prefix) <= len(items) and all(
                _matches_choice_item(row, items[i]) for i, row in enumerate(prefix)
            ):
                rows.extend(prefix)
                verification.extend(saved["verification"])
                result["truncated_count"] = saved["truncated_count"]

    # 分块的单位为题，前向的单位为候选。进度文件只包含已完整判完的题。
    for offset in range(len(rows), len(items), batch_size):
        questions = items[offset : offset + batch_size]
        requests = []
        for item in questions:
            context = _context_ids(item, tokenizer, formatter, system_prompt)
            requests.extend((context, _encode(tokenizer, choice)) for choice in item["choices"])
        scores, truncated = score_choices_batched(loaded, requests, runtime, batch_size=batch_size)
        result["truncated_count"] += truncated
        start = 0
        for item in questions:
            end = start + len(item["choices"])
            raw_lls = scores[start:end]
            metrics = choice_item_metrics(raw_lls, item["choices"], item["gold"])
            if len(rows) < verify_first:
                reference, _ = score_choices_single(
                    loaded, requests[start][0], [c for _, c in requests[start:end]], runtime
                )
                error = max(abs(a - b) for a, b in zip(reference, raw_lls, strict=True))
                verification.append({"id": item["id"], "max_abs_error": error})
            rows.append({**item, "raw_lls": raw_lls, **metrics})
            start = end
        if path is not None:
            with atomic_writer(path) as stream:
                json.dump({"config": config, **result}, stream, ensure_ascii=False, allow_nan=False)
    result["summary"] = _summarize_groups(rows, ("lang", "suite", "category"), _choice_summary)
    return result
