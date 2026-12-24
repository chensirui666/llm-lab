"""仅在支持 PyTorch 的环境运行，验证 M2 的 DataLoader 入口。"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from llm_lab.data import MemmapTokenDataset


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "tokens.bin"
    np.arange(41, dtype="<u2").tofile(path)
    return MemmapTokenDataset(path, seq_len=8)


def test_int64_sample(dataset):
    assert len(dataset) == 5
    x, y = dataset[1]
    assert x.shape == y.shape == (8,)
    assert x.dtype == y.dtype == torch.int64
    assert torch.equal(x, torch.arange(8, 16))
    assert torch.equal(y, torch.arange(9, 17))


def test_dataloader_batch(dataset):
    x, y = next(iter(DataLoader(dataset, batch_size=4)))
    assert x.shape == y.shape == (4, 8)
    assert x.dtype == y.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y[:, -1], torch.tensor([8, 16, 24, 32]))
