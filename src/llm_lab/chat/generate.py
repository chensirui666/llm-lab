"""单条对话的无缓存滑窗生成与增量文本输出。"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from llm_lab.tokenizer.special_tokens import EOS_TOKEN_ID

from .template import IM_END_TOKEN_ID


def _finite(value: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate_penalty(penalty: float) -> None:
    if not _finite(penalty) or penalty <= 0:
        raise ValueError("repetition_penalty 必须是有限正数")


@dataclass(frozen=True)
class GenerationConfig:
    """temperature=0 表示贪婪解码；top_k=0 或 None、top_p=1 分别关闭对应过滤。"""

    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int | None = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    stop_token_ids: tuple[int, ...] = (IM_END_TOKEN_ID, EOS_TOKEN_ID)
    seed: int | None = None

    def __post_init__(self) -> None:
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens 必须是正整数")
        if not _finite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature 必须是非负有限数")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 0):
            raise ValueError("top_k 必须是非负整数或 None")
        if not _finite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p 必须在 (0, 1] 内")
        _validate_penalty(self.repetition_penalty)
        if (
            not isinstance(self.stop_token_ids, tuple)
            or not self.stop_token_ids
            or any(type(token) is not int or token < 0 for token in self.stop_token_ids)
            or len(set(self.stop_token_ids)) != len(self.stop_token_ids)
        ):
            raise ValueError("stop_token_ids 必须是非空、无重复的非负整数元组")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**64):
            raise ValueError("seed 必须是 64 位无符号整数或 None")


@dataclass(frozen=True)
class StreamChunk:
    """step 从 1 开始；一个 token 不一定立即产生可显示的文字。"""

    token_id: int
    text: str
    is_stop: bool
    step: int


def apply_repetition_penalty(
    logits: torch.Tensor, seen_token_ids: Iterable[int], penalty: float
) -> torch.Tensor:
    """同一 ID 只缩放一次，不修改调用方的 logits。"""
    _validate_penalty(penalty)
    adjusted = logits.clone()
    if penalty == 1:
        return adjusted
    if isinstance(seen_token_ids, torch.Tensor):
        seen_token_ids = seen_token_ids.flatten().tolist()
    seen = list(set(seen_token_ids))
    if seen:
        if min(seen) < 0 or max(seen) >= logits.size(-1):
            raise ValueError("seen_token_ids 超出词表范围")
        values = logits[..., seen]
        adjusted[..., seen] = torch.where(values < 0, values * penalty, values / penalty)
    return adjusted


def _generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    return torch.Generator(device="cpu" if device.type == "mps" else device).manual_seed(seed)


def sample_next_token(
    logits: torch.Tensor,
    config: GenerationConfig,
    *,
    seen_token_ids: Iterable[int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """对单个位置的词表分数先做重复惩罚，再按温度、top-k、top-p 顺序采样。"""
    if logits.ndim != 1 or not logits.numel():
        raise ValueError("logits 必须是非空的一维词表分数")
    scores = logits.float()
    if seen_token_ids is not None and config.repetition_penalty != 1:
        scores = apply_repetition_penalty(scores, seen_token_ids, config.repetition_penalty)
    if config.temperature == 0:
        return int(scores.argmax().item())

    scores = scores / config.temperature
    indices = None
    if config.top_k:
        scores, indices = scores.topk(min(config.top_k, scores.numel()))
    elif config.top_p < 1:
        scores, indices = scores.sort(descending=True)
    if config.top_p < 1:
        cumulative = scores.softmax(dim=-1).cumsum(dim=-1)
        scores[1:].masked_fill_(cumulative[:-1] >= config.top_p, -torch.inf)

    if generator is None:
        generator = _generator(scores.device, config.seed)
    probabilities = scores.softmax(dim=-1)
    if generator is not None:
        probabilities = probabilities.to(generator.device)
    choice = torch.multinomial(probabilities, num_samples=1, generator=generator).item()
    return choice if indices is None else int(indices[choice].item())


def stream_generate(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt_ids: Iterable[int],
    config: GenerationConfig | None = None,
    *,
    device: str | torch.device | None = None,
) -> Iterator[StreamChunk]:
    """仅前向最近一个窗口，累计解码回复，延迟输出可能尚缺字节的尾字符。"""
    config = config or GenerationConfig()
    history = prompt_ids.tolist() if isinstance(prompt_ids, torch.Tensor) else list(prompt_ids)
    if not history or any(type(token) is not int or token < 0 for token in history):
        raise ValueError("prompt_ids 必须是非空的非负整数序列")
    if device is None:
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else "cpu"
    generator = _generator(torch.device(device), config.seed)
    codec = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
    window = model.config.max_seq_len
    reply_ids = []
    emitted = 0
    training = model.training
    model.eval()
    try:
        for step in range(1, config.max_new_tokens + 1):
            with torch.inference_mode():
                inputs = torch.tensor([history[-window:]], device=device, dtype=torch.long)
                token_id = sample_next_token(
                    model(inputs).logits[0, -1], config, seen_token_ids=history, generator=generator
                )
            is_stop = token_id in config.stop_token_ids
            if not is_stop:
                history.append(token_id)
                reply_ids.append(token_id)
            decoded = codec.decode(reply_ids, skip_special_tokens=False)
            if is_stop or step == config.max_new_tokens:
                break
            stable = decoded.rstrip("\ufffd")
            yield StreamChunk(token_id, stable[emitted:], False, step)
            emitted = len(stable)
    finally:
        model.train(training)
    yield StreamChunk(token_id, decoded[emitted:], is_stop, step)
