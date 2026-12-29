"""离线合并 ModernLLM 权重。在加载共享参数前检查每份原始快照。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from llm_lab.eval.manifest import sha256_file
from llm_lab.model import ModelConfig, ModernLLM
from llm_lab.utils import save_model_weights

_EMBED = "embed_tokens.weight"
_HEAD = "lm_head.weight"
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _read_snapshot(path: Path) -> tuple[ModelConfig, dict[str, torch.Tensor]]:
    # 映射文件，避免把多份 FP32 模型及完整断点中的 AdamW 状态全部复制到内存。
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise TypeError(f"{path} 缺少 model 权重")
    state = {}
    for key, value in payload["model"].items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"{path} 非法权重项 {key!r}")
        while key.startswith(("_orig_mod.", "module.")):
            key = key.partition(".")[2]
        if key in state:
            raise ValueError(f"{path} 剥离前缀后出现重复键 {key}")
        state[key] = value
    if not isinstance(payload.get("model_config"), dict) or not payload["model_config"]:
        raise ValueError(f"{path} 缺少 model_config")
    return ModelConfig(**payload["model_config"]), state


def _architecture(config: ModelConfig) -> dict[str, Any]:
    # 名称、初始化尺度和训练期 dropout 不改变模型推理结构。
    result = config.to_dict()
    for key in ("name", "initializer_range", "dropout"):
        del result[key]
    return result


def _normalized_weights(weights: Sequence[float] | None, count: int) -> list[float]:
    if weights is None:
        return [1.0 / count] * count
    if len(weights) != count:
        raise ValueError("weights 数量必须与源文件数量相等")
    if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("weights 必须是有限非负数")
    scale = max(weights)
    if not scale:
        raise ValueError("weights 总和必须大于 0")
    # 先缩放，避免多个很大的有限权重相加溢出。
    scaled = [w / scale for w in weights]
    total = math.fsum(scaled)
    return [w / total for w in scaled]


@torch.no_grad()
def merge_model_weights(
    checkpoint_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    weights: Sequence[float] | None = None,
    save_dtype: str = "fp32",
    export_hf_dir: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """逐张量以 FP64 加权，保存轻量模型和可追溯的合并记录。"""
    paths = [Path(p).expanduser().resolve() for p in checkpoint_paths]
    output = Path(output_path).expanduser().resolve()
    if not paths or output in paths:
        raise ValueError("至少需要一份源权重，输出路径不能覆盖源文件")
    if save_dtype not in _DTYPES:
        raise ValueError("save_dtype 只能是 fp32 或 bf16")
    tokenizer = Path(tokenizer_path).expanduser().resolve() if tokenizer_path else None
    if tokenizer is not None:
        if tokenizer.is_dir():
            tokenizer /= "tokenizer.json"
        if not tokenizer.is_file():
            raise FileNotFoundError(tokenizer)

    snapshots = [_read_snapshot(path) for path in paths]
    config, reference = snapshots[0]
    for path, (cfg, state) in zip(paths, snapshots):
        if _architecture(cfg) != _architecture(config):
            raise ValueError(f"{path} 的 model_config 核心架构不一致")
        if state.keys() != reference.keys():
            raise ValueError(f"{path} 的权重键集合不一致")
        for key, tensor in state.items():
            if tensor.shape != reference[key].shape or tensor.dtype != reference[key].dtype:
                raise ValueError(f"{path} 的 {key} 形状或 dtype 不一致")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{path} 的 {key} 含 NaN 或 Inf")

    # load_state_dict 会依次写入同一个 Parameter，必须提前拒绝两个键值不等的源。
    if config.tie_word_embeddings:
        for path, (_, state) in zip(paths, snapshots):
            if (
                _EMBED not in state
                or _HEAD not in state
                or not torch.equal(state[_EMBED], state[_HEAD])
            ):
                raise ValueError(f"{path} 的共享权重 {_EMBED} 与 {_HEAD} 缺失或不一致")

    coefficients = _normalized_weights(weights, len(paths))
    dtype = _DTYPES[save_dtype]
    merged = {}
    for key, tensor in reference.items():
        if config.tie_word_embeddings and key == _HEAD:
            continue
        if not tensor.is_floating_point():
            if any(not torch.equal(state[key], tensor) for _, state in snapshots[1:]):
                raise ValueError(f"非浮点张量 {key} 不一致")
            merged[key] = tensor
            continue
        accumulator = torch.zeros_like(tensor, dtype=torch.float64)
        for (_, state), coefficient in zip(snapshots, coefficients):
            accumulator.add_(state[key].double(), alpha=coefficient)
        merged[key] = accumulator.to(dtype)
        if not torch.isfinite(merged[key]).all():
            raise ValueError(f"{key} 合并后在 {save_dtype} 下溢出")
    if config.tie_word_embeddings:
        merged[_HEAD] = merged[_EMBED]

    model = ModernLLM(config).eval()
    model.load_state_dict(merged, strict=True)
    if config.tie_word_embeddings and model.embed_tokens.weight is not model.lm_head.weight:
        raise RuntimeError("合并后词表共享权重未绑定")
    meta = {
        "sources": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
        "weights": coefficients,
        "save_dtype": save_dtype,
    }
    save_model_weights(output, model, config, dtype=dtype, extra={"merge_meta": meta})
    result = {"output_path": str(output), "merge_meta": meta}
    if export_hf_dir is not None:
        target = Path(export_hf_dir).expanduser().resolve()
        if tokenizer is None:
            from llm_lab.model import export_to_hf_qwen3

            export_to_hf_qwen3(model).save_pretrained(target)
        else:
            from .pretrain import _export_hf

            _export_hf(model, tokenizer, target)
        result["export_hf_dir"] = str(target)
    return result
