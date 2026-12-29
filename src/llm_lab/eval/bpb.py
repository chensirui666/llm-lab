"""在同一份冻结 Token 流上按多个上下文长度计算每字节比特数。"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .loader import LoadedEvalModel, forward_logits

if TYPE_CHECKING:
    from llm_lab.utils import RuntimeEnv


def _hf_val_loss(
    loaded: LoadedEvalModel,
    runtime: RuntimeEnv,
    val_bin: str | Path,
    seq_len: int,
    batch_size: int,
    eval_batches: int,
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from llm_lab.data.memmap import TokenMemmap
    from llm_lab.train.eval import _validation_batches, select_eval_indices

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size 必须是正整数")
    if type(eval_batches) is not int or eval_batches < 0:
        raise ValueError("eval_batches 必须是非负整数")
    data = TokenMemmap(val_bin, seq_len)
    count = eval_batches * batch_size
    full = count == 0 or count >= len(data)
    indices = range(len(data)) if full else select_eval_indices(len(data), count)
    total_loss, targets = 0.0, 0
    with torch.inference_mode():
        for batch in _validation_batches(data, indices, batch_size, full):
            ids = torch.from_numpy(batch.astype(np.int64)).to(runtime.device)
            x, y = ids[:, :-1], ids[:, 1:]
            # 标签已错开一位，不能再传 labels 让 HF 内部重复移位。
            with runtime.autocast():
                logits = forward_logits(loaded, x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
            ).item()
            del logits
            if not math.isfinite(loss):
                raise FloatingPointError(f"val_loss 非有限值：{loss}")
            total_loss += loss
            targets += y.numel()
    if full and targets != data.total_tokens - 1:
        raise RuntimeError(f"全量验证目标数量不符，实际为 {targets}")
    return {
        "val_loss": total_loss / targets,
        "val_targets": targets,
        "seq_len": seq_len,
        "full": full,
    }


def evaluate_bpb_single_seq_len(
    loaded: LoadedEvalModel,
    runtime: RuntimeEnv,
    val_bin: str | Path,
    val_meta: dict,
    seq_len: int,
    *,
    batch_size: int = 16,
    eval_batches: int = 0,
) -> dict[str, Any]:
    """按目标 Token 数加权，eval_batches=0 时计入最后不足一窗的尾片。"""
    from llm_lab.train.eval import compute_bpb, evaluate_val_loss, get_bytes_per_token

    if type(seq_len) is not int or not 1 <= seq_len <= loaded.max_seq_len:
        raise ValueError(f"seq_len 必须在 [1, {loaded.max_seq_len}] 内")
    bpt = get_bytes_per_token(val_meta)
    if loaded.source_kind == "native_pt":
        result = evaluate_val_loss(loaded.model, runtime, val_bin, seq_len, batch_size, eval_batches)
    elif loaded.source_kind == "hf_dir":
        result = _hf_val_loss(loaded, runtime, val_bin, seq_len, batch_size, eval_batches)
    else:
        raise ValueError(f"未知模型来源：{loaded.source_kind}")
    return {**result, "bytes_per_token": bpt, "val_bpb": compute_bpb(result["val_loss"], bpt)}


def evaluate_bpb(
    loaded: LoadedEvalModel,
    runtime: RuntimeEnv,
    val_bin: str | Path = "data/tokens/val.bin",
    val_meta_path: str | Path | None = None,
    *,
    seq_lens: Sequence[int] = (1024, 256),
    batch_size: int = 16,
    eval_batches: int = 0,
) -> dict[str, Any]:
    """按请求顺序取首个可用长度为主口径，所有长度均超限时主分留空。"""
    from llm_lab.train.eval import get_bytes_per_token

    path = Path(val_bin)
    meta_path = Path(val_meta_path) if val_meta_path is not None else path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bpt = get_bytes_per_token(meta)
    by_seq_len = {}
    skipped = []
    for length in dict.fromkeys(seq_lens):
        if type(length) is not int or length <= 0:
            raise ValueError("seq_lens 中的长度必须是正整数")
        if length > loaded.max_seq_len:
            skipped.append(length)
            continue
        by_seq_len[str(length)] = evaluate_bpb_single_seq_len(
            loaded, runtime, path, meta, length, batch_size=batch_size, eval_batches=eval_batches
        )

    primary = next(iter(by_seq_len.values()), {})
    return {
        "primary_seq_len": primary.get("seq_len"),
        "primary_val_loss": primary.get("val_loss"),
        "primary_val_bpb": primary.get("val_bpb"),
        "bytes_per_token": bpt,
        "by_seq_len": by_seq_len,
        "skipped_seq_lens": skipped,
    }
