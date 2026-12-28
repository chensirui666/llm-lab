"""M4 停靠点 1：经典 GPT 的整网因果性、初始化、生成与可学习性。"""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_lab.model import (
    CausalSelfAttention,
    ClassicFFN,
    GPTClassic,
    GPTClassicBlock,
    LMOutput,
    ModelConfig,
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
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=80,
        max_seq_len=8,
    )


@pytest.fixture(params=["tiny_15m_classic", "base_64m"])
def config(request):
    return ModelConfig.from_yaml(CONFIG_DIR / f"{request.param}.yaml")


@torch.no_grad()
def test_changing_any_suffix_cannot_affect_prefix_logits(config):
    model = GPTClassic(config).eval()
    x = torch.randint(config.vocab_size, (2, 7))
    original = model(x)
    assert isinstance(original, LMOutput)
    assert original.loss is None
    assert original.logits.shape == (*x.shape, config.vocab_size)
    for k in range(1, x.size(1)):
        changed = x.clone()
        changed[:, k:] = (x[:, k:] + 1) % config.vocab_size
        diff = model(changed).logits - original.logits
        assert diff[:, :k].abs().max().item() == 0.0
        assert diff[:, k:].count_nonzero() > 0


def test_prefix_loss_has_no_gradient_on_future_embeddings(config):
    model = GPTClassic(config).eval()
    tokens = torch.randint(config.vocab_size, (2, 8))
    k = 3
    # 共享词表还接收输出端的梯度，按位置检查时只看输入端的嵌入输出。
    embeddings = []

    def retain_embeddings(module, inputs, output):
        output.retain_grad()
        embeddings.append(output)

    with model.embed_tokens.register_forward_hook(retain_embeddings):
        logits = model(tokens[:, :-1]).logits
    loss = F.cross_entropy(logits[:, : k + 1].transpose(1, 2), tokens[:, 1 : k + 2])
    loss.backward()
    grad = embeddings[0].grad
    assert torch.isfinite(grad).all()
    assert (grad[:, : k + 1].abs().sum(dim=-1) > 0).all()
    assert grad[:, k + 1 :].count_nonzero() == 0
    for name, param in model.blocks.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        if param.ndim == 2:
            assert param.grad.count_nonzero() > 0, name


@torch.no_grad()
def test_absolute_positions_distinguish_permutations(small_config):
    # 单层时，去掉位置嵌入后末位注意力只看到同一组键值，无法辨别前文排列。
    model = GPTClassic(replace(small_config, num_hidden_layers=1)).eval()
    x = torch.tensor([[1, 2, 3, 4], [2, 3, 1, 4]])
    last = model(x).logits[:, -1]
    assert (last[0] - last[1]).abs().max().item() > 1e-5
    model.embed_positions.weight.zero_()
    last = model(x).logits[:, -1]
    torch.testing.assert_close(last[0], last[1], rtol=0, atol=1e-6)


@torch.no_grad()
def test_pre_ln_block_and_configured_ffn(small_config):
    config = replace(small_config, dropout=0.25, mlp_bias=True)
    model = GPTClassic(config).eval()
    assert model.emb_dropout.p == config.dropout
    assert len(model.blocks) == config.num_hidden_layers
    block = model.blocks[0]
    assert isinstance(block, GPTClassicBlock)
    assert isinstance(block.attn, CausalSelfAttention)
    ffn = block.ffn
    assert isinstance(ffn, ClassicFFN)
    assert ffn.up_proj.out_features == ffn.down_proj.in_features == config.intermediate_size
    assert ffn.up_proj.bias is not None and ffn.down_proj.bias is not None
    assert ffn.resid_dropout.p == config.dropout
    x = torch.randn(2, 5, config.hidden_size)
    residual = x + block.attn(block.ln1(x))
    expected = residual + ffn.down_proj(F.gelu(ffn.up_proj(block.ln2(residual))))
    torch.testing.assert_close(block(x), expected)


def test_exact_parameter_count(config):
    expected = {"tiny_15m_classic": 15_562_752, "base_64m": 55_076_352}
    model = GPTClassic(config)
    assert model.num_parameters() == expected[config.name]
    assert model.num_parameters(trainable_only=True) == expected[config.name]


def test_weight_tying_sums_both_gradients_and_counts_parameters_once(small_config):
    tied = GPTClassic(small_config)
    weight = tied.embed_tokens.weight
    assert tied.lm_head.weight is weight
    untied = GPTClassic(replace(small_config, tie_word_embeddings=False))
    untied.load_state_dict(tied.state_dict())
    embedding, head = untied.embed_tokens.weight, untied.lm_head.weight
    assert embedding.data_ptr() != head.data_ptr()
    size = small_config.vocab_size * small_config.hidden_size
    assert untied.num_parameters() - tied.num_parameters() == size

    tokens = torch.tensor([[1, 2, 1, 4], [3, 1, 5, 6]])
    x, y = tokens[:, :-1], tokens[:, 1:]
    tied(x, y).loss.backward()
    untied(x, y).loss.backward()
    assert embedding.grad.count_nonzero() and head.grad.count_nonzero()
    torch.testing.assert_close(weight.grad, embedding.grad + head.grad)
    weight.requires_grad_(False)
    assert tied.num_parameters(trainable_only=True) == tied.num_parameters() - size


@torch.no_grad()
def test_residual_initialization_and_layer_norm():
    config = ModelConfig.from_yaml(CONFIG_DIR / "tiny_15m_classic.yaml")
    config = replace(config, initializer_range=0.03, tie_word_embeddings=False)
    model = GPTClassic(config)
    resid_std = config.initializer_range / math.sqrt(2 * config.num_hidden_layers)
    residuals = {
        projection
        for block in model.blocks
        for projection in (block.attn.o_proj, block.ffn.down_proj)
    }
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = resid_std if module in residuals else config.initializer_range
            assert module.weight.std().item() == pytest.approx(std, rel=0.03), name
        if isinstance(module, nn.LayerNorm):
            assert module.eps == 1e-5
            assert (module.weight == 1).all(), name
            assert module.bias.count_nonzero() == 0, name
        if isinstance(module, nn.Linear) and module.bias is not None:
            assert module.bias.count_nonzero() == 0, name


@torch.no_grad()
def test_tiny_classic_initial_loss_is_near_uniform():
    config = ModelConfig.from_yaml(CONFIG_DIR / "tiny_15m_classic.yaml")
    model = GPTClassic(config).eval()
    tokens = torch.randint(config.vocab_size, (8, 65))
    loss = model(tokens[:, :-1], tokens[:, 1:]).loss
    assert 9.20 <= loss.item() <= 9.65


@torch.no_grad()
def test_loss_uses_pre_shifted_targets_and_ignores_masked_positions(small_config):
    model = GPTClassic(small_config).eval()
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    targets = torch.tensor([[2, -100, 4], [-100, 6, 7]])
    output = model(x, targets)
    valid = targets != -100
    expected = F.cross_entropy(output.logits[valid], targets[valid])
    torch.testing.assert_close(output.loss, expected, rtol=0, atol=1e-6)
    custom = model(x, targets.masked_fill(~valid, -1), ignore_index=-1)
    torch.testing.assert_close(custom.loss, expected, rtol=0, atol=1e-6)


def test_forward_rejects_invalid_shapes(small_config):
    model = GPTClassic(small_config)
    x = torch.zeros(2, small_config.max_seq_len + 1, dtype=torch.long)
    with pytest.raises(ValueError, match="input_ids"):
        model(x[0])
    with pytest.raises(ValueError, match="seq_len"):
        model(x[:, :0])
    with pytest.raises(ValueError, match="seq_len"):
        model(x)
    with pytest.raises(ValueError, match="targets"):
        model(x[:, :3], x[:, :2])


@torch.no_grad()
def test_bfloat16_forward_is_finite(small_config):
    model = GPTClassic(small_config).bfloat16().eval()
    tokens = torch.randint(small_config.vocab_size, (2, 9))
    output = model(tokens[:, :-1], tokens[:, 1:])
    assert output.logits.dtype == torch.bfloat16
    assert output.loss.dtype == torch.float32
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.loss)


@pytest.fixture
def transition_model(small_config):
    config = replace(
        small_config,
        vocab_size=4,
        hidden_size=4,
        num_hidden_layers=1,
        tie_word_embeddings=False,
    )
    model = GPTClassic(config).eval()
    # 只保留词嵌入的残差直通路径，让每个 token 的前两名候选固定为 +1、+2。
    with torch.no_grad():
        model.embed_positions.weight.zero_()
        model.blocks[0].attn.o_proj.weight.zero_()
        model.blocks[0].ffn.down_proj.weight.zero_()
        model.embed_tokens.weight.copy_(torch.eye(4))
        scores = torch.tensor([[0, 3, 2, 1], [1, 0, 3, 2], [2, 1, 0, 3], [3, 2, 1, 0]])
        model.lm_head.weight.copy_(scores.T)
    return model


def test_generate_greedy_and_batched_eos(transition_model):
    prompt = torch.tensor([[0, 2], [1, 0]])
    original = prompt.clone()
    unchanged = transition_model.generate(prompt, 0)
    assert torch.equal(unchanged, original)
    assert unchanged.data_ptr() != prompt.data_ptr()
    for _ in range(2):
        result = transition_model.generate(prompt, 5, temperature=0, eos_token_id=3)
        assert result.tolist() == [[0, 2, 3, 3, 3], [1, 0, 1, 2, 3]]
    assert torch.equal(prompt, original)


def test_generate_top_k_and_full_vocabulary(transition_model):
    prompt = torch.zeros((32, 1), dtype=torch.long)
    result = transition_model.generate(prompt, 4, temperature=2.0, top_k=2)
    assert set(result.diff(dim=1).remainder(4).flatten().tolist()) == {1, 2}
    for top_k in (None, 5):
        result = transition_model.generate(prompt, 3, top_k=top_k)
        assert result.shape == (32, 4)
        assert result.min() >= 0 and result.max() < 4


@pytest.mark.parametrize("prompt_len", [6, 10])
def test_generate_slides_over_the_most_recent_window(small_config, prompt_len):
    model = GPTClassic(small_config).eval()
    prompt = torch.arange(prompt_len).unsqueeze(0)
    windows = []

    def record_window(module, inputs):
        windows.append(inputs[0].clone())

    with model.register_forward_pre_hook(record_window):
        result = model.generate(prompt, 5, temperature=0.0)
    assert result.shape == (1, prompt_len + 5)
    assert torch.equal(result[:, :prompt_len], prompt)
    assert len(windows) == 5
    for end, window in enumerate(windows, start=prompt_len):
        start = max(0, end - small_config.max_seq_len)
        assert torch.equal(window, result[:, start:end])


@pytest.mark.parametrize("shape", [(2,), (2, 0)])
def test_generate_rejects_invalid_prompt(small_config, shape):
    with pytest.raises(ValueError, match="input_ids"):
        GPTClassic(small_config).generate(torch.zeros(shape, dtype=torch.long), 1)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_new_tokens", -1),
        ("max_new_tokens", 1.5),
        ("temperature", -0.1),
        ("temperature", math.nan),
        ("temperature", math.inf),
        ("top_k", 0),
        ("top_k", True),
        ("eos_token_id", -1),
        ("eos_token_id", 32),
    ],
)
def test_generate_rejects_invalid_arguments(small_config, name, value):
    model = GPTClassic(small_config)
    with pytest.raises(ValueError, match=name):
        model.generate(torch.tensor([[1]]), **{"max_new_tokens": 1, name: value})


def test_overfit_one_sequence_in_40_steps(small_config):
    model = GPTClassic(small_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    x, y = tokens[:, :-1], tokens[:, 1:]
    for step in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, y).loss
        assert torch.isfinite(loss)
        loss.backward()
        if step == 0:
            initial_loss = loss.item()
            for name, param in model.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                assert param.grad.count_nonzero() > 0, name
        optimizer.step()
    with torch.no_grad():
        final_loss = model(x, y).loss.item()
    assert final_loss < 0.1 * initial_loss
