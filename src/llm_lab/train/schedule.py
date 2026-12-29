"""按全局优化步寻址的学习率、训练窗口和 Loss 异常检测。"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_right
from collections import deque
from itertools import pairwise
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


def resolve_wsd_decay_steps(wsd_decay_steps: int | str, total_steps: int, warmup_steps: int) -> int:
    """将 all 解析为预热后的全部步数。在推导实际步数后也执行同一校验。"""
    _check_int("total_steps", total_steps)
    _check_int("warmup_steps", warmup_steps, 0)
    if wsd_decay_steps == "all":
        wsd_decay_steps = total_steps - warmup_steps
    _check_int("wsd_decay_steps", wsd_decay_steps, 0)
    if warmup_steps + wsd_decay_steps > total_steps:
        raise ValueError("warmup_steps + wsd_decay_steps 不能超过 total_steps")
    return wsd_decay_steps


def compute_wsd_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    wsd_decay_steps: int | str,
    decay_style: str = "1-sqrt",
) -> float:
    """从 1 开始计步。退火期首步进度为 1/D，末步精确到达 min_lr。"""
    decay = resolve_wsd_decay_steps(wsd_decay_steps, total_steps, warmup_steps)
    _check_int("step", step)
    if step > total_steps:
        raise ValueError("step 不能超过 total_steps")
    _check_positive("max_lr", max_lr)
    if type(min_lr) not in (int, float) or not 0 <= min_lr <= max_lr:
        raise ValueError("min_lr 必须在 [0, max_lr] 内")
    if decay_style not in ("1-sqrt", "linear", "cosine"):
        raise ValueError("decay_style 必须为 1-sqrt、linear 或 cosine")

    if step <= warmup_steps:
        return max_lr * (step / warmup_steps)
    if step <= total_steps - decay:
        return max_lr
    if step == total_steps:
        return min_lr
    progress = (step - (total_steps - decay)) / decay
    if decay_style == "1-sqrt":
        factor = 1 - math.sqrt(progress)
    elif decay_style == "linear":
        factor = 1 - progress
    else:
        factor = (1 + math.cos(math.pi * progress)) / 2
    return min_lr + (max_lr - min_lr) * factor


class BatchSizeSchedule:
    """固定微批大小，只调整累积次数。各档记录开始前已完成的步数和样本数。"""

    def __init__(
        self,
        micro_batch_size: int,
        grad_accum_steps: int,
        seq_len: int,
        batch_warmup_steps: int = 0,
        grad_accum_schedule: list[int] | None = None,
    ):
        _check_int("micro_batch_size", micro_batch_size)
        _check_int("grad_accum_steps", grad_accum_steps)
        _check_int("seq_len", seq_len)
        _check_int("batch_warmup_steps", batch_warmup_steps, 0)
        levels = [grad_accum_steps] if grad_accum_schedule is None else grad_accum_schedule
        if not isinstance(levels, list) or not levels:
            raise ValueError("grad_accum_schedule 必须是非空列表")
        for level in levels:
            _check_int("grad_accum_schedule", level)
        if any(a > b for a, b in pairwise(levels)) or levels[-1] != grad_accum_steps:
            raise ValueError("grad_accum_schedule 必须非递减且末项等于 grad_accum_steps")
        if batch_warmup_steps < len(levels) - 1 or (batch_warmup_steps and len(levels) < 2):
            raise ValueError("batch_warmup_steps 与 grad_accum_schedule 档数不匹配")

        self.micro_batch_size = micro_batch_size
        self.seq_len = seq_len
        self._levels = tuple(levels)
        self._warmup = batch_warmup_steps
        self._width, self._extra = divmod(batch_warmup_steps, max(1, len(levels) - 1))
        self._steps = [0]
        self._samples = [0]
        for idx, accum in enumerate(levels[:-1]):
            width = self._width + int(idx < self._extra)
            self._steps.append(self._steps[-1] + width)
            self._samples.append(self._samples[-1] + width * accum * micro_batch_size)

    def _level(self, step: int) -> int:
        _check_int("step", step)
        done = step - 1
        if done >= self._warmup:
            return len(self._levels) - 1
        # 余数分给前面的档，预热期只有两种档宽，可直接定位。
        cutoff = self._extra * (self._width + 1)
        if done < cutoff:
            return done // (self._width + 1)
        return self._extra + (done - cutoff) // self._width

    def grad_accum_for_step(self, step: int) -> int:
        return self._levels[self._level(step)]

    def global_batch_at_step(self, step: int) -> int:
        return self.micro_batch_size * self.grad_accum_for_step(step)

    def tokens_at_step(self, step: int) -> int:
        return self.seq_len * self.global_batch_at_step(step)

    def samples_before_step(self, step: int) -> int:
        idx = self._level(step)
        local_steps = step - 1 - self._steps[idx]
        return self._samples[idx] + local_steps * self._levels[idx] * self.micro_batch_size

    def tokens_before_step(self, step: int) -> int:
        return self.seq_len * self.samples_before_step(step)

    def total_steps_for_samples(self, total_samples: int) -> int:
        """反查样本预算能完成的最大步数，丢弃最后不满一步的余量。"""
        _check_int("total_samples", total_samples, 0)
        idx = bisect_right(self._samples, total_samples) - 1
        batch = self._levels[idx] * self.micro_batch_size
        steps = self._steps[idx] + (total_samples - self._samples[idx]) // batch
        if steps == 0:
            raise ValueError("total_samples 不足一个完整的优化步")
        return steps


class DeterministicSampleCursor:
    """以完整 epoch 置换首尾相接形成样本流，按全局偏移直接寻址。"""

    def __init__(self, num_samples: int, schedule: BatchSizeSchedule, seed: int):
        _check_int("num_samples", num_samples)
        _check_int("seed", seed, 0)
        self.num_samples = num_samples
        self.schedule = schedule
        self.seed = seed
        self._epoch = -1
        self._indices = np.empty(0, dtype=np.int64)

    def micro_batch_indices(self, step: int, micro_step: int) -> np.ndarray:
        _check_int("micro_step", micro_step, 0)
        if micro_step >= self.schedule.grad_accum_for_step(step):
            raise ValueError("micro_step 超过当前全局批量的范围")
        size = self.schedule.micro_batch_size
        start = self.schedule.samples_before_step(step) + micro_step * size
        epoch, offset = divmod(start, self.num_samples)
        result = np.empty(size, dtype=np.int64)
        filled = 0
        while filled < size:
            if epoch != self._epoch:
                self._indices = np.random.default_rng(self.seed + epoch).permutation(
                    self.num_samples
                )
                self._epoch = epoch
            count = min(size - filled, self.num_samples - offset)
            result[filled : filled + count] = self._indices[offset : offset + count]
            filled += count
            epoch, offset = epoch + 1, 0
        result.flags.writeable = False
        return result


def compute_swa_save_steps(
    total_steps: int, swa_save_count: int, swa_start_fraction: float
) -> list[int]:
    """在末段均匀取点，拒绝因取整导致快照数量缩水的配置。"""
    _check_int("total_steps", total_steps)
    _check_int("swa_save_count", swa_save_count, 0)
    if type(swa_start_fraction) not in (float, int) or not 0 < swa_start_fraction <= 1:
        raise ValueError("swa_start_fraction 必须在 (0, 1] 内")
    if swa_save_count == 0:
        return []
    if swa_save_count == 1:
        return [total_steps]
    start = max(1, min(total_steps, round(total_steps * swa_start_fraction)))
    span = total_steps - start
    if span + 1 < swa_save_count:
        raise ValueError("末段步数不足，无法满足 swa_save_count")
    steps = sorted({round(start + span * i / (swa_save_count - 1)) for i in range(swa_save_count)})
    if len(steps) != swa_save_count:
        raise ValueError("取整后步点重复，无法满足 swa_save_count")
    return steps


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
