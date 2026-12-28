"""冻结验证集评测与可复现的预训练续写样张。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from llm_lab.data.memmap import TokenMemmap
from llm_lab.utils import RuntimeEnv

DEFAULT_PRETRAIN_PROMPTS = (
    "人工智能是计算机科学的一个重要分支，",
    "地球是太阳系中",
    "清晨，车站的钟刚敲过六下，",
    "太阳能电池将光能转化为电能的原理是",
    "def fibonacci(n):\n    ",
)


def _positive(value, name: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须是有限正数")
    return float(value)


def get_bytes_per_token(meta: dict) -> float:
    value = meta.get("bytes_per_token")
    if value is None:
        value = _positive(meta.get("utf8_bytes"), "utf8_bytes") / _positive(
            meta.get("total_tokens"), "total_tokens"
        )
    return _positive(value, "bytes_per_token")


def compute_bpb(val_loss: float, bytes_per_token: float) -> float:
    """将每 Token 的平均交叉熵（nat）换算成每字节比特数。"""
    return val_loss / (math.log(2) * _positive(bytes_per_token, "bytes_per_token"))


def select_eval_indices(total: int, count: int) -> list[int]:
    """单点取中间，多点等距覆盖首尾。"""
    if any(type(n) is not int or n < 0 for n in (total, count)):
        raise ValueError("total 和 count 必须为非负整数")
    if count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    return [i * (total - 1) // (count - 1) for i in range(count)]


def _validation_batches(data: TokenMemmap, indices: Sequence[int], batch_size: int, full: bool):
    length = data.seq_len
    for start in range(0, len(indices), batch_size):
        offsets = (i * length for i in indices[start : start + batch_size])
        yield np.stack([data.tokens[i : i + length + 1] for i in offsets])
    if full:
        # 尾片首 Token 正好是上一窗最后一个目标，仅作输入，不重复计分。
        tail = data.tokens[len(data) * length :]
        if len(tail) > 1:
            yield tail[None, :]


@torch.inference_mode()
def evaluate_val_loss(
    model: torch.nn.Module,
    runtime: RuntimeEnv,
    val_bin: str | Path,
    seq_len: int,
    batch_size: int,
    eval_batches: int = 0,
) -> dict[str, float | int]:
    """按有效预测目标加权，抽样覆盖所有完整窗口时自动补齐尾片。"""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size 必须是正整数")
    if type(eval_batches) is not int or eval_batches < 0:
        raise ValueError("eval_batches 必须是非负整数")
    data = TokenMemmap(val_bin, seq_len)
    count = eval_batches * batch_size
    full = count == 0 or count >= len(data)
    indices = range(len(data)) if full else select_eval_indices(len(data), count)
    total_loss, targets = 0.0, 0
    training = model.training
    model.eval()
    try:
        for batch in _validation_batches(data, indices, batch_size, full):
            ids = torch.from_numpy(batch.astype(np.int64)).to(runtime.device)
            x, y = ids[:, :-1], ids[:, 1:]
            with runtime.autocast():
                loss = model(x, y).loss.item()
            if not math.isfinite(loss):
                raise FloatingPointError(f"val_loss 非有限值：{loss}")
            total_loss += loss * y.numel()
            targets += y.numel()
    finally:
        model.train(training)

    if full and targets != data.total_tokens - 1:
        raise RuntimeError(f"全量验证目标数量不符，实际为 {targets}")
    return {
        "val_loss": total_loss / targets,
        "val_targets": targets,
        "seq_len": seq_len,
        "full": full,
    }


@torch.inference_mode()
def generate_samples(
    model, codec, runtime: RuntimeEnv, prompts: Sequence[str], max_new_tokens: int, seed: int
) -> str:
    """同一前缀分别贪婪解码与 top-k 采样，退出时恢复训练模式和随机数流。"""
    training = model.training
    model.eval()
    lines = []
    devices = [] if runtime.device_type == "cpu" else [runtime.device]
    try:
        with torch.random.fork_rng(devices=devices, device_type=runtime.device_type):
            torch.default_generator.manual_seed(seed)
            if runtime.device_type == "cuda":
                torch.cuda.manual_seed(seed)
            elif runtime.device_type == "mps":
                torch.mps.manual_seed(seed)
            for prompt in prompts:
                ids = codec.encode(prompt, add_special_tokens=False).ids
                if not ids:
                    raise ValueError(f"续写前缀编码为空：{prompt!r}")
                x = torch.tensor([ids], device=runtime.device, dtype=torch.long)
                for temperature, top_k in ((0.0, None), (0.8, 50)):
                    with runtime.autocast():
                        output = model.generate(
                            x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k
                        )
                    tokens = output[0, len(ids) :].tolist()
                    text = codec.decode(tokens, skip_special_tokens=False)
                    mode = "greedy" if top_k is None else f"top_k={top_k}"
                    lines.extend((f"[T={temperature}, {mode}]", prompt + text, ""))
    finally:
        model.train(training)
    return "\n".join(lines)
