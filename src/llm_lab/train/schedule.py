"""按全局优化步寻址的学习率、训练窗口和 Loss 异常检测。"""

from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Any

import numpy as np


def _check_int(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 必须是 >= {minimum} 的整数")


def _check_positive(name: str, value: float) -> None:
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须是有限正数")


def compute_cosine_lr(
    step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int
) -> float:
    """兼容 M4 的 1 起始步号。若预热覆盖整个训练，末步仍使用线性预热。"""
    _check_int("total_steps", total_steps)
    _check_int("step", step)
    if step > total_steps:
        raise ValueError("step 不能超过 total_steps")
    _check_int("warmup_steps", warmup_steps, 0)
    _check_positive("max_lr", max_lr)
    if type(min_lr) not in (int, float) or not 0 <= min_lr <= max_lr:
        raise ValueError("min_lr 必须在 [0, max_lr] 内")

    if step <= warmup_steps:
        return max_lr * (step / warmup_steps)
    if step == total_steps:
        return min_lr
    peak = max(1, warmup_steps)
    if step == peak:
        return max_lr
    progress = (step - peak) / (total_steps - peak)
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


class DeterministicWindowSampler:
    """只缓存所访问轮次的置换。恢复时可直接重建该轮，无需跳过历史批次。"""

    def __init__(self, num_samples: int, global_batch_size: int, micro_batch_size: int, seed: int):
        _check_int("num_samples", num_samples)
        _check_int("global_batch_size", global_batch_size)
        _check_int("micro_batch_size", micro_batch_size)
        _check_int("seed", seed, 0)
        if global_batch_size % micro_batch_size:
            raise ValueError("global_batch_size 必须能被 micro_batch_size 整除")
        self.num_samples = num_samples
        self.global_batch_size = global_batch_size
        self.micro_batch_size = micro_batch_size
        self.seed = seed
        self.steps_per_epoch = num_samples // global_batch_size
        if not self.steps_per_epoch:
            raise ValueError("num_samples 不足一个完整的 global_batch_size")
        self._epoch = -1
        self._indices = np.empty(0, dtype=np.int64)

    def total_steps_for_epochs(self, epochs: int) -> int:
        _check_int("epochs", epochs)
        return epochs * self.steps_per_epoch

    def step_position(self, step: int) -> tuple[int, int]:
        """全局 step 从 1 开始，返回的 epoch、step_in_epoch 从 0 开始。"""
        _check_int("step", step)
        return divmod(step - 1, self.steps_per_epoch)

    def micro_batch_indices(self, step: int, micro_step: int) -> np.ndarray:
        """按轮内偏移返回一片只读的样本下标，micro_step 从 0 开始。"""
        epoch, local_step = self.step_position(step)
        _check_int("micro_step", micro_step, 0)
        if micro_step >= self.global_batch_size // self.micro_batch_size:
            raise ValueError("micro_step 超过当前全局批量的范围")
        if epoch != self._epoch:
            rng = np.random.default_rng(self.seed + epoch)
            self._indices = rng.permutation(self.num_samples)[
                : self.steps_per_epoch * self.global_batch_size
            ]
            self._indices.flags.writeable = False
            self._epoch = epoch
        start = local_step * self.global_batch_size + micro_step * self.micro_batch_size
        return self._indices[start : start + self.micro_batch_size]


class LossSpikeTracker:
    """用预热结束后的历史窗口判定尖峰，再将当前损失放入窗口。"""

    def __init__(
        self, window: int = 50, delta: float = 0.5, std_mult: float = 5.0, warmup_steps: int = 0
    ):
        _check_int("window", window)
        _check_int("warmup_steps", warmup_steps, 0)
        _check_positive("delta", delta)
        _check_positive("std_mult", std_mult)
        self.window = window
        self.delta = delta
        self.std_mult = std_mult
        self.warmup_steps = warmup_steps
        self._history: deque[float] = deque(maxlen=window)
        self.spikes: list[dict[str, int | float]] = []

    @property
    def spike_count(self) -> int:
        return len(self.spikes)

    def update(self, step: int, loss: float) -> bool:
        _check_int("step", step)
        if type(loss) not in (float, int) or not math.isfinite(loss):
            raise ValueError("loss 必须是有限数")
        if step <= self.warmup_steps:
            return False
        spike = False
        if len(self._history) >= min(10, self.window):
            mean = statistics.fmean(self._history)
            std = statistics.pstdev(self._history)
            spike = loss > mean + self.delta or (std > 0 and loss > mean + self.std_mult * std)
            if spike:
                self.spikes.append(
                    {"step": step, "loss": loss, "rolling_mean": mean, "rolling_std": std}
                )
        self._history.append(loss)
        return spike

    def state_dict(self) -> dict[str, Any]:
        """用内置类型保存独立快照，便于通过 weights_only 模式读取。"""
        return {
            "window": self.window,
            "delta": self.delta,
            "std_mult": self.std_mult,
            "warmup_steps": self.warmup_steps,
            "history": list(self._history),
            "spikes": [record.copy() for record in self.spikes],
            "spike_count": self.spike_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["spike_count"] != len(state["spikes"]):
            raise ValueError("spike_count 与 spikes 数量不一致")
        self.__init__(state["window"], state["delta"], state["std_mult"], state["warmup_steps"])
        self._history.extend(state["history"])
        self.spikes = [record.copy() for record in state["spikes"]]
