"""M5 停靠点 2：与标准 Qwen3ForCausalLM 对齐权重、全量 logits 和 Loss。"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import Qwen3ForCausalLM

from llm_lab.model import (
    ModelConfig,
    ModernLLM,
    export_to_hf_qwen3,
    to_hf_qwen3_config,
    to_hf_qwen3_state_dict,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs/model"


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.fixture
def small_config():
    return ModelConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=80,
        max_seq_len=16,
    )


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        pytest.param("tiny_15m", {"tie_word_embeddings": True}, id="tiny-tied"),
        pytest.param("tiny_15m", {"tie_word_embeddings": False}, id="tiny-untied"),
        pytest.param("base_64m", {}, id="base"),
        pytest.param("tiny_15m", {"attention_bias": True}, id="tiny-attention-bias"),
    ],
)
@torch.no_grad()
def test_qwen3_matches_modern_llm(name, overrides):
    config = replace(ModelConfig.from_yaml(CONFIG_DIR / f"{name}.yaml"), **overrides)
    model = ModernLLM(config).eval()
    if config.attention_bias:
        # 用非零偏置覆盖实际计算，避免漏掉偏置时零初始化仍能通过。
        for layer in model.layers:
            attn = layer.self_attn
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
                proj.bias.normal_(std=0.01)

    hf_model = export_to_hf_qwen3(model)
    assert isinstance(hf_model, Qwen3ForCausalLM)
    assert not model.training and not hf_model.training
    embedding = hf_model.model.embed_tokens.weight
    head = hf_model.lm_head.weight
    assert (head is embedding) == config.tie_word_embeddings
    assert torch.equal(embedding, model.embed_tokens.weight)
    assert torch.equal(head, model.lm_head.weight)

    tokens = torch.randint(config.vocab_size, (2, 16))
    logits = model(tokens).logits
    hf_logits = hf_model(input_ids=tokens, use_cache=False).logits
    assert logits.shape == hf_logits.shape == (*tokens.shape, config.vocab_size)
    assert (logits - hf_logits).abs().max().item() < 1e-5

    # ModernLLM 接收已错位的目标，HF 在计算 Loss 时自行错位。
    loss = model(tokens[:, :-1], targets=tokens[:, 1:]).loss
    hf_loss = hf_model(input_ids=tokens, labels=tokens, use_cache=False).loss
    assert (loss - hf_loss).abs().item() < 1e-5


@pytest.mark.parametrize("tie", [True, False])
@torch.no_grad()
def test_export_preserves_training_dtype_and_independent_weights(small_config, tie):
    model = ModernLLM(replace(small_config, tie_word_embeddings=tie)).double().train()
    state = to_hf_qwen3_state_dict(model)
    hf_model = export_to_hf_qwen3(model)
    assert model.training and hf_model.training
    assert state.keys() == hf_model.state_dict().keys()
    assert (state["lm_head.weight"] is state["model.embed_tokens.weight"]) == tie
    for param in hf_model.parameters():
        assert param.device == model.embed_tokens.weight.device
        assert param.dtype == model.embed_tokens.weight.dtype

    expected = {key: tensor.clone() for key, tensor in state.items()}
    for param in model.parameters():
        param.add_(1)
    for key, tensor in hf_model.state_dict().items():
        assert torch.equal(state[key], expected[key])
        assert torch.equal(tensor, expected[key])


@pytest.mark.parametrize(("field", "value"), [("use_qk_norm", False), ("mlp_bias", True)])
def test_qwen3_rejects_incompatible_architecture(small_config, field, value):
    config = replace(small_config, **{field: value})
    model = ModernLLM(config)
    with pytest.raises(ValueError, match=field):
        to_hf_qwen3_config(config)
    with pytest.raises(ValueError, match=field):
        to_hf_qwen3_state_dict(model)
    with pytest.raises(ValueError, match=field):
        export_to_hf_qwen3(model)


def test_qwen3_rejects_odd_head_dim(small_config):
    with pytest.raises(ValueError, match="head_dim"):
        to_hf_qwen3_config(replace(small_config, hidden_size=28))
