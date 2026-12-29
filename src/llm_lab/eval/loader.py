"""离线加载原生权重或 Hugging Face 目录，统一考场的前向与分词接口。"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from llm_lab.utils import RuntimeEnv


@dataclass
class LoadedEvalModel:
    model: torch.nn.Module
    tokenizer: Any
    max_seq_len: int
    vocab_size: int
    pad_token_id: int
    eos_token_id: int
    im_end_token_id: int | None
    source_kind: str
    architecture: str
    num_parameters: int
    metadata: dict[str, Any] = field(default_factory=dict)


class _AutoTokenizerAdapter:
    """AutoTokenizer.encode 返回 ID 列表，考场和 ChatFormatter 读取 .ids。"""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer

    def encode(self, text: str, add_special_tokens: bool = False) -> SimpleNamespace:
        ids = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return SimpleNamespace(ids=ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def get_vocab(self) -> dict[str, int]:
        return self.tokenizer.get_vocab()


def _load_tokenizer(path: Path, explicit: str | Path | None) -> tuple[Any, Path]:
    is_hf = path.is_dir()
    local = (path if is_hf else path.parent) / "tokenizer.json"
    if explicit is not None and not (is_hf and local.is_file()):
        local = Path(explicit)
        if local.is_dir():
            local /= "tokenizer.json"
    elif not local.is_file():
        if is_hf:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            return _AutoTokenizerAdapter(tokenizer), path
        local = Path(__file__).resolve().parents[3] / "outputs/tokenizer/tokenizer.json"

    if not local.is_file():
        raise FileNotFoundError(f"找不到分词器 {local}，请指定 tokenizer_path")
    from llm_lab.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(local)
    return (tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer), local


def _read_config(path: Path, explicit: str | Path | None) -> dict[str, Any]:
    from llm_lab.utils.config import load_yaml

    directory = path.parent
    candidates = [directory / "model_config.yaml", directory / "config.json"]
    # M6 完整断点位于 <run>/checkpoints/，模型配置单独写在 <run> 的快照中。
    candidates.append(directory / "config_snapshot.yaml")
    if directory.name == "checkpoints":
        candidates.append(directory.parent / "config_snapshot.yaml")
    if explicit is not None:
        candidates = [Path(explicit)]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if candidate.suffix == ".json":
            data = json.loads(candidate.read_text(encoding="utf-8"))
        else:
            data = load_yaml(candidate)
        return data.get("model", data.get("model_config", data))
    raise FileNotFoundError(f"{path} 缺少 model_config，请指定 model_config_path，已查找 {candidates}")


def _native_model(path: Path, explicit: str | Path | None) -> tuple[torch.nn.Module, dict]:
    import torch
    from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

    from llm_lab.model import GPTClassic, MinimalLM, ModelConfig, ModernLLM

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError):
        # M6/M7 完整断点可能含 NumPy RNG 状态。回退会执行 pickle，仅可加载可信断点。
        payload = torch.load(path, map_location="cpu", weights_only=False)
    extra = payload.get("extra", {})
    raw = payload.get("model_config") or extra.get("model_config") or _read_config(path, explicit)
    state = payload.get("model", payload.get("state_dict", payload))
    while state:
        prefix = next(iter(state)).partition(".")[0] + "."
        if prefix not in ("_orig_mod.", "module.") or not all(k.startswith(prefix) for k in state):
            break
        consume_prefix_in_state_dict_if_present(state, prefix)

    # 三种架构共用 ModelConfig，旧权重没有 architecture 时以实际参数名区分。
    architecture = (
        payload.get("architecture") or extra.get("architecture") or raw.get("architecture")
    )
    if architecture:
        key = str(architecture).lower().replace("_", "").replace("-", "")
        classes = {
            "gptclassic": GPTClassic,
            "classic": GPTClassic,
            "modernllm": ModernLLM,
            "modern": ModernLLM,
            "minimallm": MinimalLM,
            "minimal": MinimalLM,
        }
        if key not in classes:
            raise ValueError(f"不支持的原生模型 architecture={architecture!r}")
        model_class = classes[key]
    elif "embed_positions.weight" in state:
        model_class = GPTClassic
    elif any(key.startswith("layers.") for key in state):
        model_class = ModernLLM
    elif set(state) == {"embed_tokens.weight", "lm_head.weight"}:
        model_class = MinimalLM
    else:
        model_class = GPTClassic if "classic" in raw.get("name", "").lower() else ModernLLM

    values = {f.name: raw[f.name] for f in fields(ModelConfig) if f.name in raw}
    if "max_position_embeddings" in raw:
        values.setdefault("max_seq_len", raw["max_position_embeddings"])
    if "rope_theta" in (raw.get("rope_parameters") or {}):
        values.setdefault("rope_theta", raw["rope_parameters"]["rope_theta"])
    if not values:
        raise ValueError(f"{path} 缺少有效模型配置，请指定 model_config_path")
    # PyYAML 可能将 1e-06、1e6 等科学计数法读成字符串。
    for key in ("rope_theta", "rms_norm_eps", "initializer_range", "dropout"):
        value = values.get(key)
        if isinstance(value, str):
            try:
                values[key] = float(value)
            except ValueError as exc:
                raise ValueError(f"{key} 必须是浮点数，收到 {value!r}") from exc
    config = ModelConfig(**values)
    if config.tie_word_embeddings:
        embedding, head = state.get("embed_tokens.weight"), state.get("lm_head.weight")
        if embedding is not None and head is not None and not torch.equal(embedding, head):
            raise ValueError("tie_word_embeddings=True，但 embed_tokens 与 lm_head 权重不一致")
    model = model_class(config).float()
    model.load_state_dict(state, strict=True)
    return model, {
        "model_config": config.to_dict(),
        "step": payload.get("step", extra.get("step", 0)),
        "tokens_seen": payload.get("tokens_seen", extra.get("tokens_seen", 0)),
    }


def load_eval_model(
    checkpoint_or_dir: str | Path,
    runtime: RuntimeEnv,
    *,
    model_config_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
) -> LoadedEvalModel:
    """在目标设备上建立冻结的 FP32 模型，混合精度由评测时的 autocast 控制。"""
    import torch

    path = Path(checkpoint_or_dir)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True)
        source_kind = "hf_dir"
        max_seq_len = model.config.max_position_embeddings
        metadata = {"model_config": model.config.to_dict()}
    else:
        model, metadata = _native_model(path, model_config_path)
        source_kind = "native_pt"
        max_seq_len = model.config.max_seq_len

    model.to(device=runtime.device, dtype=torch.float32)
    config = model.config
    if config.tie_word_embeddings:
        # 跨设备转换可能产生两个不同的 Parameter，移动后再绑定。
        if source_kind == "native_pt":
            model.lm_head.weight = model.embed_tokens.weight
        else:
            model.tie_weights()
            if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
                raise RuntimeError("HF 模型未能恢复共享的词嵌入与输出权重")
    model.eval().requires_grad_(False)

    tokenizer, source = _load_tokenizer(path, tokenizer_path)
    vocab = tokenizer.get_vocab()
    codec = tokenizer.tokenizer if isinstance(tokenizer, _AutoTokenizerAdapter) else tokenizer
    eos = getattr(config, "eos_token_id", None)
    if isinstance(eos, (tuple, list)):
        eos = eos[0] if eos else None
    if eos is None:
        eos = getattr(codec, "eos_token_id", None)
    if eos is None:
        eos = vocab.get("<|endoftext|>", 0)
    pad = getattr(config, "pad_token_id", None)
    if pad is None:
        pad = getattr(codec, "pad_token_id", None)
    im_end = vocab.get("<|im_end|>", getattr(config, "im_end_token_id", None))
    metadata.update(path=str(path), tokenizer_path=str(source))
    return LoadedEvalModel(
        model=model,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        vocab_size=config.vocab_size,
        pad_token_id=eos if pad is None else pad,
        eos_token_id=eos,
        im_end_token_id=im_end,
        source_kind=source_kind,
        architecture=type(model).__name__,
        num_parameters=sum(p.numel() for p in model.parameters()),
        metadata=metadata,
    )


def forward_logits(loaded: LoadedEvalModel, input_ids: torch.Tensor) -> torch.Tensor:
    """两种后端均返回 [batch, seq_len, vocab_size]，不移动预测目标。"""
    if loaded.source_kind == "native_pt":
        return loaded.model(input_ids).logits
    if loaded.source_kind == "hf_dir":
        return loaded.model(input_ids=input_ids, use_cache=False).logits
    raise ValueError(f"未知模型来源：{loaded.source_kind}")
