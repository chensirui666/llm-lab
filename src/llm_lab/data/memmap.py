"""只读映射小端 uint16 文件，按固定窗口取相邻的输入和预测目标。"""

from __future__ import annotations

from operator import index
from pathlib import Path

import numpy as np


class TokenMemmap:
    """切片共享文件映射，尾部不足 seq_len + 1 个 Token 的窗口丢弃。"""

    def __init__(self, bin_path: str | Path, seq_len: int, stride: int | None = None):
        path = Path(bin_path)
        self.seq_len = index(seq_len)
        self.stride = self.seq_len if stride is None else index(stride)
        if self.seq_len <= 0 or self.stride <= 0:
            raise ValueError("seq_len 和 stride 必须为正整数")
        self.total_tokens, remainder = divmod(path.stat().st_size, 2)
        if remainder:
            raise ValueError(f"{path} 字节数不是 2 的倍数，无法按 uint16 读取")
        if self.total_tokens <= self.seq_len:
            raise ValueError(
                f"{path} 只有 {self.total_tokens} 个 Token，"
                f"seq_len={self.seq_len} 至少需要 {self.seq_len + 1} 个"
            )
        self.tokens = np.memmap(path, dtype="<u2", mode="r")
        self.n_samples = (self.total_tokens - 1 - self.seq_len) // self.stride + 1

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        idx = index(idx)
        if not 0 <= idx < self.n_samples:
            raise IndexError(f"样本索引 {idx} 超出范围 [0, {self.n_samples})")
        pos = idx * self.stride
        end = pos + self.seq_len
        return self.tokens[pos:end], self.tokens[pos + 1:end + 1]


class MemmapTokenDataset:
    """DataLoader 可直接采样的映射式数据集，只在取样时加载 PyTorch。"""

    def __init__(self, bin_path: str | Path, seq_len: int, stride: int | None = None):
        self.data = TokenMemmap(bin_path, seq_len, stride)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        import torch

        x, y = self.data[idx]
        return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))
