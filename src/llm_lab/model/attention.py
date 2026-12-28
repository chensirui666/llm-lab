"""手写缩放点积注意力与因果多头自注意力。"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .minimal_lm import init_lm_weights


def scaled_dot_product_attention_manual(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用 [B, H, T, d_h] 的 q 查询 [B, H, S, d_h] 的 k、v。

    布尔掩码中 True 表示允许关注，每行应至少允许一个位置。省略掩码时允许
    关注所有位置。返回每个头的输出和 dropout 前的权重 [B, H, T, S]。
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q、k、v 必须是四维张量 [batch, heads, seq_len, head_dim]")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
        raise ValueError("q、k、v 的 batch 和 heads 必须一致")
    d_h = q.size(-1)
    if d_h == 0 or d_h != k.size(-1) or d_h != v.size(-1):
        raise ValueError("q、k、v 的 head_dim 必须一致且大于 0")
    if q.size(-2) == 0 or k.size(-2) == 0 or k.size(-2) != v.size(-2):
        raise ValueError("q、k、v 的 seq_len 必须大于 0，且 k 与 v 的 seq_len 必须一致")

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_h)
    if causal_mask is not None:
        if causal_mask.dtype != torch.bool:
            raise ValueError("causal_mask 必须是布尔张量")
        scores = scores.masked_fill(~causal_mask, float("-inf"))
    attn_weights = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
    attn_probs = F.dropout(attn_weights, p=dropout_p, training=training)
    return torch.matmul(attn_probs, v), attn_weights


class CausalSelfAttention(nn.Module):
    """每个头独立计算注意力，每个位置只能看到自身和之前的位置。"""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.max_seq_len = config.max_seq_len
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=config.attention_bias)
        self.attn_dropout_p = float(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(self.max_seq_len, self.max_seq_len, dtype=torch.bool)),
            persistent=False,
        )
        self.apply(partial(init_lm_weights, std=config.initializer_range))

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """返回 [B, T, D] 的输出，可选同时返回 dropout 前的权重 [B, H, T, T]。"""
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states 应为形状 [batch, seq_len, hidden_size] 的三维张量")
        batch, seq_len, hidden_size = hidden_states.shape
        if not 1 <= seq_len <= self.max_seq_len:
            raise ValueError(f"seq_len 必须在 [1, {self.max_seq_len}] 内，收到 {seq_len}")
        if hidden_size != self.hidden_size:
            raise ValueError(f"hidden_size 应为 {self.hidden_size}，收到 {hidden_size}")

        # 拆头后将头维移到序列维之前，让每个头独立计算 T × T 的分数。
        shape = (batch, seq_len, self.num_heads, self.head_dim)
        q = self.q_proj(hidden_states).view(shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        context, attn_weights = scaled_dot_product_attention_manual(
            q,
            k,
            v,
            causal_mask=self.causal_mask[:seq_len, :seq_len],
            dropout_p=self.attn_dropout_p,
            training=self.training,
        )
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, hidden_size)
        output = self.resid_dropout(self.o_proj(context))
        if return_attn_weights:
            return output, attn_weights
        return output
