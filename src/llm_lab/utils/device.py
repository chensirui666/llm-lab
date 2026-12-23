"""设备与混合精度自动适配层。

设计目标：同一套代码无缝运行在：
- Colab A100 / L4 (CUDA, 支持原生 bf16)
- Colab T4 (CUDA, 不支持原生 bf16 -> 自动回退 fp16 + GradScaler)
- 本地 Apple Silicon M 系列 (MPS)
- 纯 CPU 环境
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class RuntimeEnv:
    device: torch.device
    device_type: str  # "cuda" | "mps" | "cpu"
    device_name: str
    amp_dtype: torch.dtype
    use_amp: bool
    use_grad_scaler: bool

    def autocast(self) -> Any:
        """返回与当前设备匹配的自动混合精度上下文管理器。"""
        if not self.use_amp:
            return nullcontext()
        return torch.amp.autocast(device_type=self.device_type, dtype=self.amp_dtype)

    def create_grad_scaler(self) -> torch.amp.GradScaler:
        """仅在 CUDA + fp16 模式下启用 GradScaler，其余模式为空操作（enabled=False）。"""
        return torch.amp.GradScaler(device=self.device_type, enabled=self.use_grad_scaler)

    def summary(self) -> str:
        dtype_name = str(self.amp_dtype).replace("torch.", "")
        return (
            f"device={self.device_type} ({self.device_name}) | "
            f"amp={self.use_amp} ({dtype_name}) | grad_scaler={self.use_grad_scaler}"
        )


def detect_runtime(
    preferred_device: str = "auto",
    preferred_dtype: str = "auto",
) -> RuntimeEnv:
    """自动检测当前硬件并选择最稳妥的精度组合。

    Args:
        preferred_device: "auto" | "cuda" | "mps" | "cpu"
        preferred_dtype: "auto" | "bf16" | "fp16" | "fp32"
    """
    if preferred_device == "auto":
        if torch.cuda.is_available():
            device_type = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_type = "mps"
        else:
            device_type = "cpu"
    else:
        device_type = preferred_device

    device = torch.device(device_type)

    if device_type == "cuda":
        device_name = torch.cuda.get_device_name(0)
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        if preferred_dtype == "auto":
            if bf16_supported:
                amp_dtype, use_amp, use_scaler = torch.bfloat16, True, False
            else:
                amp_dtype, use_amp, use_scaler = torch.float16, True, True
        elif preferred_dtype == "bf16":
            amp_dtype, use_amp, use_scaler = torch.bfloat16, True, False
        elif preferred_dtype == "fp16":
            amp_dtype, use_amp, use_scaler = torch.float16, True, True
        else:
            amp_dtype, use_amp, use_scaler = torch.float32, False, False

    elif device_type == "mps":
        device_name = "Apple Silicon MPS"
        # 本地 M 系列主要用于调试、单测与极小规模冒烟，默认 fp32 最稳，也允许显式开 bf16
        if preferred_dtype == "bf16":
            amp_dtype, use_amp, use_scaler = torch.bfloat16, True, False
        elif preferred_dtype == "fp16":
            amp_dtype, use_amp, use_scaler = torch.float16, True, False
        else:
            amp_dtype, use_amp, use_scaler = torch.float32, False, False

    else:
        device_name = "CPU"
        if preferred_dtype == "bf16":
            amp_dtype, use_amp, use_scaler = torch.bfloat16, True, False
        else:
            amp_dtype, use_amp, use_scaler = torch.float32, False, False

    return RuntimeEnv(
        device=device,
        device_type=device_type,
        device_name=device_name,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        use_grad_scaler=use_scaler,
    )
