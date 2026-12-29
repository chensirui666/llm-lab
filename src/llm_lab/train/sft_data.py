"""SFT 对话预编码、按全局步采样与批内右侧补齐。"""

from __future__ import annotations

import hashlib
import json
from array import array
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from llm_lab.chat.template import ChatFormatter
from llm_lab.eval.manifest import iter_jsonl, sha256_file
from llm_lab.tokenizer.special_tokens import EOS_TOKEN_ID

from .schedule import DeterministicWindowSampler, _check_int

_Arrays = tuple[np.ndarray, np.ndarray, np.ndarray]


def _tokenizer_sha256(formatter: ChatFormatter, tokenizer_path: str | Path | None) -> str:
    if tokenizer_path is not None:
        path = Path(tokenizer_path)
        return sha256_file(path / "tokenizer.json" if path.is_dir() else path)
    vocab = json.dumps(formatter.tokenizer.get_vocab(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(vocab.encode("utf-8")).hexdigest()


def _encode_jsonl(path: Path, formatter: ChatFormatter, seq_len: int) -> _Arrays:
    # 边读边追加紧凑整数，避免把全量 token 暂存为 Python int 列表。
    flat_x, flat_y, offsets = array("i"), array("i"), array("i", [0])
    for line_no, row in iter_jsonl(path):
        try:
            x, y = formatter.encode_for_sft(row.get("messages"))
            if not 1 <= len(x) <= seq_len:
                raise ValueError(f"输入长度 {len(x)} 不在 [1, seq_len={seq_len}] 内")
            if len(x) != len(y) or not any(target != -100 for target in y):
                raise ValueError("targets 必须与输入等长且包含有效 assistant 目标")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        flat_x.extend(x)
        flat_y.extend(y)
        offsets.append(len(flat_x))
    if not flat_x:
        raise ValueError(f"{path}: SFT 数据集不能为空")
    return np.asarray(flat_x, np.int32), np.asarray(flat_y, np.int32), np.asarray(offsets, np.int32)


def _read_cache(path: Path, metadata: dict) -> _Arrays | None:
    try:
        with np.load(path, allow_pickle=False) as cache:
            if any(cache[key].item() != value for key, value in metadata.items()):
                return None
            x, y, offsets = cache["flat_x"], cache["flat_y"], cache["offsets"]
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError):
        return None
    if any(a.ndim != 1 or a.dtype != np.int32 for a in (x, y, offsets)):
        return None
    if len(x) != len(y) or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(x):
        return None
    lengths = np.diff(offsets.astype(np.int64))
    if lengths.min() < 1 or lengths.max() > metadata["seq_len"]:
        return None
    if not np.logical_or.reduceat(y != -100, offsets[:-1]).all():
        return None
    return x, y, offsets


def _write_cache(path: Path, metadata: dict, arrays: _Arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x, y, offsets = arrays
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, flat_x=x, flat_y=y, offsets=offsets, **metadata)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class SFTDatasetCache:
    """存放已错位的 x 和 targets。offsets[i:i+2] 标出一条对话的左右边界。"""

    def __init__(
        self,
        jsonl_path: str | Path,
        formatter: ChatFormatter,
        seq_len: int = 1024,
        cache_dir: str | Path | None = None,
        *,
        tokenizer_path: str | Path | None = None,
    ):
        _check_int("seq_len", seq_len)
        path = Path(jsonl_path)
        if cache_dir is None:
            arrays = _encode_jsonl(path, formatter, seq_len)
        else:
            cache_path = Path(cache_dir) / f"{path.stem}.npz"
            metadata = {
                "jsonl_sha256": sha256_file(path),
                "tokenizer_sha256": _tokenizer_sha256(formatter, tokenizer_path),
                "seq_len": seq_len,
            }
            arrays = _read_cache(cache_path, metadata)
            if arrays is None:
                arrays = _encode_jsonl(path, formatter, seq_len)
                _write_cache(cache_path, metadata, arrays)
        self.flat_x, self.flat_y, self.offsets = arrays
        for a in arrays:
            a.flags.writeable = False
        self.total_tokens = len(self.flat_x)
        self.total_assistant_tokens = int(np.count_nonzero(self.flat_y != -100))

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = self.offsets[index : index + 2]
        return self.flat_x[start:end], self.flat_y[start:end]


class DeterministicSFTSampler(DeterministicWindowSampler):
    """沿用预训练的按步寻址与末批丢弃规则，置换单位为完整对话。"""


def collate_dynamic_pad(
    samples: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    pad_id: int = EOS_TOKEN_ID,
    ignore_index: int = -100,
    pad_multiple: int = 64,
    max_seq_len: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """只在批内右侧补齐，超长输入直接报错，保留所有真实监督目标。"""
    _check_int("pad_multiple", pad_multiple)
    _check_int("max_seq_len", max_seq_len)
    if not samples:
        raise ValueError("samples 不能为空")
    longest = 0
    for x, y in samples:
        if not len(x) or len(x) != len(y):
            raise ValueError("每条样本的输入与 targets 必须非空且等长")
        longest = max(longest, len(x))
    if longest > max_seq_len:
        raise ValueError(f"输入长度 {longest} 超过 max_seq_len={max_seq_len}")
    padded_len = min(max_seq_len, (longest + pad_multiple - 1) // pad_multiple * pad_multiple)
    batch_x = np.full((len(samples), padded_len), pad_id, dtype=np.int64)
    batch_y = np.full_like(batch_x, ignore_index)
    for i, (x, y) in enumerate(samples):
        batch_x[i, : len(x)] = x
        batch_y[i, : len(y)] = y
    return batch_x, batch_y
