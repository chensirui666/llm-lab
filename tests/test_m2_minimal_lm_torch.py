"""M2 停靠点 1：只用合成 token 验证最小语言模型。"""

import math
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_lab.model import LMOutput, MinimalLM, ModelConfig, init_lm_weights


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


def test_forward_contract():
    model = MinimalLM(ModelConfig(vocab_size=32, hidden_size=24))
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    output = model(x)
    assert isinstance(output, LMOutput)
    assert output.logits.shape == (2, 3, 32)
    assert output.loss is None
    torch.testing.assert_close(output.logits, model.embed_tokens.weight[x] @ model.lm_head.weight.T)
    with pytest.raises(ValueError, match="input_ids"):
        model(x.flatten())
    with pytest.raises(ValueError, match="targets"):
        model(x, x.T)


def test_weight_tying_sums_both_gradients_and_counts_parameters_once():
    config = ModelConfig(vocab_size=32, hidden_size=24)
    tied = MinimalLM(config)
    weight = tied.embed_tokens.weight
    assert tied.lm_head.weight is weight
    assert tied.lm_head.weight.data_ptr() == weight.data_ptr()
    size = config.vocab_size * config.hidden_size
    assert tied.num_parameters() == size

    untied = MinimalLM(replace(config, tie_word_embeddings=False))
    embedding, head = untied.embed_tokens.weight, untied.lm_head.weight
    assert embedding.data_ptr() != head.data_ptr()
    assert untied.num_parameters() == 2 * size
    with torch.no_grad():
        embedding.copy_(weight)
        head.copy_(weight)

    tokens = torch.tensor([[1, 2, 1, 4], [3, 1, 5, 6]])
    x, y = tokens[:, :-1], tokens[:, 1:]
    tied(x, y).loss.backward()
    untied(x, y).loss.backward()
    assert embedding.grad.data_ptr() != head.grad.data_ptr()
    assert embedding.grad.count_nonzero() and head.grad.count_nonzero()
    assert torch.allclose(weight.grad, embedding.grad + head.grad)
    embedding.requires_grad_(False)
    assert untied.num_parameters(trainable_only=True) == size
    assert untied.num_parameters(trainable_only=False) == 2 * size


def test_initialization():
    embedding = nn.Embedding(512, 64, padding_idx=3)
    linear = nn.Linear(64, 512)
    for module in (embedding, linear):
        init_lm_weights(module, 0.05)
        assert module.weight.std().item() == pytest.approx(0.05, rel=0.03)
    assert embedding.weight[3].count_nonzero() == 0
    assert linear.bias.count_nonzero() == 0


def test_model_uses_configured_initializer_range_for_both_weights():
    config = ModelConfig(
        vocab_size=512, hidden_size=96, tie_word_embeddings=False, initializer_range=0.07
    )
    model = MinimalLM(config)
    for weight in (model.embed_tokens.weight, model.lm_head.weight):
        assert weight.std().item() == pytest.approx(config.initializer_range, rel=0.03)


def test_tiny_initial_loss_is_near_uniform():
    config = ModelConfig.from_yaml(Path(__file__).parents[1] / "configs/model/tiny_15m.yaml")
    model = MinimalLM(config)
    assert model.num_parameters() == 4_718_592
    tokens = torch.randint(config.vocab_size, (4, 33))
    loss = model(tokens[:, :-1], tokens[:, 1:]).loss
    assert abs(loss.item() - math.log(12_288)) < 0.1


def test_loss_uses_pre_shifted_targets_and_ignores_masked_positions():
    model = MinimalLM(ModelConfig(vocab_size=32, hidden_size=24)).double()
    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    x, targets = tokens[:, :-1], tokens[:, 1:].clone()
    logits = model(x).logits.float()
    per_position = [F.cross_entropy(logits[:, t], targets[:, t]) for t in range(targets.size(1))]
    loss = model(x, targets).loss
    assert loss.dtype == torch.float32
    assert abs(loss.item() - torch.stack(per_position).mean().item()) < 1e-6

    targets[0, :2] = -100
    targets[1, -1] = -100
    valid = targets != -100
    expected = F.cross_entropy(logits[valid], targets[valid])
    torch.testing.assert_close(model(x, targets).loss, expected, rtol=0, atol=1e-6)


def test_overfit_one_batch_in_50_steps():
    model = MinimalLM(ModelConfig(vocab_size=512, hidden_size=96))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    # 每个输入 token 只有一个后继，避免无上下文模型遇到互相冲突的标签。
    tokens = torch.randperm(512)[: 4 * 64 + 1]
    x, y = tokens[:-1].reshape(4, 64), tokens[1:].reshape(4, 64)
    losses = []
    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, y).loss
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        losses.append(model(x, y).loss.item())
    assert all(math.isfinite(value) for value in losses)
    assert all(after <= before for before, after in pairwise(losses))
    assert losses[0] - losses[-1] > 3.0


@pytest.fixture
def transition_model():
    config = ModelConfig(
        vocab_size=4,
        hidden_size=4,
        num_attention_heads=1,
        num_key_value_heads=1,
        tie_word_embeddings=False,
    )
    model = MinimalLM(config)
    # 每行给出当前 token 对四个后继的分数。贪心路径为 0 → 1 → 2 → 3 → 0。
    scores = torch.tensor([[0, 3, 2, 1], [1, 0, 3, 2], [2, 1, 0, 3], [3, 2, 1, 0]])
    with torch.no_grad():
        model.embed_tokens.weight.copy_(torch.eye(4))
        model.lm_head.weight.copy_(scores.T)
    return model


def test_generate_greedy_eos_and_input_immutability(transition_model):
    prompt = torch.tensor([[0, 2], [1, 0]])
    original = prompt.clone()
    unchanged = transition_model.generate(prompt, 0)
    assert torch.equal(unchanged, original)
    assert unchanged.data_ptr() != prompt.data_ptr()
    for _ in range(2):
        result = transition_model.generate(prompt, 5, temperature=0, eos_token_id=3)
        assert result.tolist() == [[0, 2, 3, 3, 3], [1, 0, 1, 2, 3]]
    assert torch.equal(prompt, original)


def test_generate_temperature_and_top_k(transition_model):
    prompt = torch.zeros((32, 1), dtype=torch.long)
    result = transition_model.generate(prompt, 4, temperature=0.8, top_k=2)
    assert result.shape == (32, 5)
    assert torch.equal(result[:, :1], prompt)
    assert result.min() >= 0 and result.max() < 4
    # 每行分数最高的两个候选都是当前 token 加 1 或 2 后对 4 取模。
    assert set(result.diff(dim=1).remainder(4).flatten().tolist()) == {1, 2}


@pytest.mark.parametrize("top_k", [None, 5])
def test_generate_full_vocabulary(transition_model, top_k):
    result = transition_model.generate(torch.tensor([[0], [1]]), 3, top_k=top_k)
    assert result.shape == (2, 4)
    assert result.min() >= 0 and result.max() < 4


@pytest.mark.parametrize("shape", [(2,), (2, 0)])
def test_generate_rejects_invalid_prompt(transition_model, shape):
    with pytest.raises(ValueError, match="input_ids"):
        transition_model.generate(torch.zeros(shape, dtype=torch.long), 1)


@pytest.mark.parametrize(
    ("name", "value"), [("max_new_tokens", -1), ("temperature", -0.1), ("top_k", 0)]
)
def test_generate_rejects_invalid_arguments(transition_model, name, value):
    with pytest.raises(ValueError, match=name):
        transition_model.generate(torch.tensor([[1]]), **{"max_new_tokens": 1, name: value})
