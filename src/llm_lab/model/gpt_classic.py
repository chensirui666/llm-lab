"""经典 GPT：可学习绝对位置嵌入与 Pre-LN Transformer。"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from .attention import CausalSelfAttention
from .config import ModelConfig
from .minimal_lm import LMOutput, init_lm_weights


class ClassicFFN(nn.Module):
    """逐位置计算的两层 GELU 前馈网络。"""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=config.mlp_bias
        )
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.resid_dropout(self.down_proj(F.gelu(self.up_proj(hidden_states))))


class GPTClassicBlock(nn.Module):
    """注意力与前馈分支各自在入口做 LayerNorm。"""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.ffn = ClassicFFN(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.ln1(hidden_states))
        hidden_states = hidden_states + self.ffn(self.ln2(hidden_states))
        return hidden_states


class GPTClassic(nn.Module):
    """用多层因果自注意力预测下一个 token。"""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_positions = nn.Embedding(config.max_seq_len, config.hidden_size)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [GPTClassicBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.ln_f = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # LayerNorm 保留默认的全 1 权重和全 0 偏置。
        self.apply(partial(init_lm_weights, std=config.initializer_range))
        # 每层有两次残差相加，只缩小这两条分支的输出投影。
        resid_std = config.initializer_range / math.sqrt(2 * config.num_hidden_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)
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
        seq_len = input_ids.size(1)
        if not 1 <= seq_len <= self.config.max_seq_len:
            raise ValueError(f"seq_len 必须在 [1, {self.config.max_seq_len}] 内，收到 {seq_len}")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets 的形状必须与 input_ids 一致")

        positions = torch.arange(seq_len, device=input_ids.device)
        hidden = self.emb_dropout(self.embed_tokens(input_ids) + self.embed_positions(positions))
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(self.ln_f(hidden))
        loss = None
        if targets is not None:
            # 数据加载器已将目标错开一位。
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
        """只用最近一个窗口预测，返回含原始前缀的完整序列。"""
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
            cond = generated[:, -self.config.max_seq_len :]
            logits = self(cond).logits[:, -1, :].float()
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
