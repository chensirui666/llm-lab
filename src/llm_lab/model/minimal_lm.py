"""最小语言模型：词嵌入直接映射到下一词的分数。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig


@dataclass
class LMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    z_loss_raw: torch.Tensor | None = None
    valid_tokens: int | None = None
    max_logit: float | None = None


def init_lm_weights(module: nn.Module, std: float = 0.02) -> None:
    """统一初始化词嵌入和线性层，保留全零的填充行。"""
    if isinstance(module, (nn.Embedding, nn.Linear)):
        nn.init.normal_(module.weight, mean=0.0, std=std)
    if isinstance(module, nn.Embedding) and module.padding_idx is not None:
        nn.init.zeros_(module.weight[module.padding_idx])
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


class MinimalLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 先初始化再共享，避免同一块权重被初始化两次。
        self.apply(partial(init_lm_weights, std=config.initializer_range))
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def num_parameters(self, trainable_only: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen or (trainable_only and not p.requires_grad):
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> LMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids 应为形状 [batch, seq_len] 的二维张量")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets 的形状必须与 input_ids 一致")

        hidden = self.embed_tokens(input_ids)
        logits = self.lm_head(hidden)
        loss = None
        if targets is not None:
            # M1 数据加载器已将目标错开一位，各位置直接计算交叉熵。
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return LMOutput(logits=logits, loss=loss)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """逐步续写，返回含原始前缀的完整序列。"""
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids 应为形状 [batch, seq_len] 且序列长度大于 0 的二维张量")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须是非负整数")
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature 必须是非负有限数")
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k 必须是正整数或 None")
        if eos_token_id is not None and (
            type(eos_token_id) is not int or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError("eos_token_id 必须是词表内的整数 ID 或 None")

        generated = input_ids.clone()
        if max_new_tokens == 0:
            return generated

        if eos_token_id is not None:
            finished = torch.zeros(
                (input_ids.size(0), 1), dtype=torch.bool, device=input_ids.device
            )
        for _ in range(max_new_tokens):
            logits = self.forward(generated).logits[:, -1, :].float()
            if temperature == 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    logits, indices = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                if top_k is not None:
                    # 采样得到的是候选集下标，需映射回原词表。
                    next_token = indices.gather(-1, next_token)

            if eos_token_id is not None:
                next_token = next_token.masked_fill(finished, eos_token_id)
                finished |= next_token.eq(eos_token_id)
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id is not None and finished.all():
                break
        return generated
