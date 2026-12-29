"""M7：采样、滑窗生成、UTF-8 拆字及 HF 磁盘往返。仅在沙盒外执行。"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_lab.chat import (
    ChatFormatter,
    GenerationConfig,
    StreamChunk,
    apply_repetition_penalty,
    sample_next_token,
    stream_generate,
    write_hf_chat_files,
)
from llm_lab.model import ModelConfig, ModernLLM, export_to_hf_qwen3
from llm_lab.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_DIR = ROOT / "outputs/tokenizer"


@pytest.fixture(scope="module")
def codec():
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    return tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_new_tokens", 0),
        ("max_new_tokens", True),
        ("temperature", -0.1),
        ("temperature", float("nan")),
        ("top_k", -1),
        ("top_k", 1.5),
        ("top_p", 0),
        ("top_p", 1.1),
        ("repetition_penalty", 0),
        ("repetition_penalty", float("inf")),
        ("stop_token_ids", ()),
        ("stop_token_ids", (-1,)),
        ("stop_token_ids", (True,)),
        ("stop_token_ids", (2, 2)),
        ("seed", -1),
        ("seed", True),
    ],
)
def test_invalid_generation_config(name, value):
    with pytest.raises(ValueError, match=name):
        GenerationConfig(**{name: value})


def test_repetition_penalty_and_greedy():
    scores = torch.tensor([-2.0, 4.0, 0.0, 3.0], dtype=torch.float16)
    original = scores.clone()
    adjusted = apply_repetition_penalty(scores, [0, 1, 1, 2], 2.0)
    assert adjusted.tolist() == [-4.0, 2.0, 0.0, 3.0]
    config = GenerationConfig(temperature=0, repetition_penalty=2.0)
    assert sample_next_token(scores, config) == 1
    assert sample_next_token(scores, config, seen_token_ids=[1]) == 3
    assert torch.equal(scores, original)


@pytest.mark.parametrize(
    ("top_k", "top_p", "expected"),
    [(1, 1.0, {3}), (2, 1.0, {3, 1}), (None, 0.01, {3}), (0, 0.7, {3, 1}), (2, 0.55, {3})],
)
def test_sampling_filters_and_seed(top_k, top_p, expected):
    scores = torch.tensor([0.1, 0.3, 0.1, 0.5]).log() * 2
    config = GenerationConfig(temperature=2.0, top_k=top_k, top_p=top_p, seed=42)

    def draw():
        generator = torch.Generator().manual_seed(config.seed)
        return [sample_next_token(scores, config, generator=generator) for _ in range(64)]

    samples = draw()
    assert set(samples) == expected
    assert samples == draw()
    assert sample_next_token(scores, config) == samples[0]


class ScriptedModel(torch.nn.Module):
    """每步只允许指定的候选，记录实际送入前向的窗口。"""

    def __init__(self, candidates):
        super().__init__()
        self.config = SimpleNamespace(max_seq_len=3)
        self.candidates = iter(candidates)
        self.windows = []

    def forward(self, inputs):
        assert not self.training and not torch.is_grad_enabled()
        assert inputs.shape[0] == 1 and inputs.shape[1] <= self.config.max_seq_len
        self.windows.append(inputs[0].tolist())
        allowed = next(self.candidates)
        logits = torch.full((*inputs.shape, 12288), -torch.inf, device=inputs.device)
        logits[0, -1, allowed] = 1.0
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("stop", [2, 0])
@pytest.mark.parametrize("training", [True, False])
def test_stream_stops_slides_and_buffers_utf8(codec, stop, training):
    byte_chars = "".join(codec.encode("你好", add_special_tokens=False).tokens)
    byte_ids = [codec.token_to_id(char) for char in byte_chars]
    assert len(byte_ids) == 6 and codec.decode(byte_ids) == "你好"
    model = ScriptedModel([*byte_ids, stop]).train(training)
    prompt = [12, 13, 14, 15, 16]
    stream = stream_generate(model, codec, prompt, GenerationConfig(temperature=0))
    chunks = [next(stream) for _ in range(7)]
    assert model.training is training
    assert list(stream) == []
    assert chunks[-1] == StreamChunk(stop, "", True, 7)
    assert [chunk.token_id for chunk in chunks[:-1]] == byte_ids
    assert not any(chunk.is_stop for chunk in chunks[:-1])
    assert [chunk.text for chunk in chunks] == ["", "", "你", "", "", "好", ""]
    assert "".join(chunk.text for chunk in chunks) == "你好"
    assert all("\ufffd" not in chunk.text for chunk in chunks)
    assert model.windows == [(prompt + byte_ids[:step])[-3:] for step in range(7)]


@pytest.mark.parametrize("with_stop", [True, False])
def test_flush_buffer_at_stop_or_limit(codec, with_stop):
    body = codec.encode("好\ufffd", add_special_tokens=False).ids
    sequence = body + [2] if with_stop else body
    config = GenerationConfig(temperature=0, max_new_tokens=len(sequence))
    chunks = list(stream_generate(ScriptedModel(sequence), codec, [1], config))
    assert chunks[-1].is_stop is with_stop
    assert all("\ufffd" not in chunk.text for chunk in chunks[:-1])
    assert "".join(chunk.text for chunk in chunks) == "好\ufffd"


def test_stream_seed_is_local_and_advances(codec):
    candidates = [codec.token_to_id(char) for char in "abc"]
    config = GenerationConfig(max_new_tokens=16, seed=123, repetition_penalty=1.0)

    def draw():
        model = ScriptedModel([candidates] * config.max_new_tokens)
        return [chunk.token_id for chunk in stream_generate(model, codec, [1], config)]

    state = torch.get_rng_state()
    samples = draw()
    assert samples == draw() and len(set(samples)) > 1
    assert torch.equal(state, torch.get_rng_state())


def test_stream_close_restores_training(codec):
    model = ScriptedModel([12]).train()
    stream = stream_generate(model, codec, [1], GenerationConfig(temperature=0))
    next(stream)
    stream.close()
    assert model.training


@torch.no_grad()
def test_tiny_hf_chat_disk_roundtrip(tmp_path):
    config = ModelConfig.from_yaml(ROOT / "configs/model/tiny_15m.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = ModernLLM(config).eval()
        export_to_hf_qwen3(model).save_pretrained(tmp_path)
        write_hf_chat_files(tmp_path, TOKENIZER_DIR, model_name="tiny_15m")
        tokenizer = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True).eval()
        assert tokenizer.eos_token_id == 2 and tokenizer.pad_token_id == 0
        assert hf_model.generation_config.eos_token_id == [2, 0]
        assert hf_model.generation_config.pad_token_id == 0

        formatter = ChatFormatter(load_tokenizer(TOKENIZER_DIR))
        history = [
            {"role": "system", "content": "请简短回答。"},
            {"role": "user", "content": "你好！"},
            {"role": "assistant", "content": "你好，有什么可以帮你？"},
            {"role": "user", "content": "\n1+1 等于多少？"},
        ]
        for messages in (history[1:2], history[1:], history):
            for append_header in (False, True):
                ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=append_header, return_dict=False
                )
                assert ids == formatter.format_prompt(messages, add_generation_prompt=append_header)

        inputs = torch.tensor([formatter.format_prompt(history)], dtype=torch.long)
        native_logits = model(inputs).logits
        hf_logits = hf_model(input_ids=inputs, use_cache=False).logits
        assert native_logits.shape == hf_logits.shape
        assert (native_logits - hf_logits).abs().max().item() < 1e-5
        output = hf_model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=8,
            use_cache=False,
        )
        assert torch.equal(output[:, : inputs.size(1)], inputs)
        assert 1 <= output.size(1) - inputs.size(1) <= 8
