"""M7：只依赖冻结词表和 Jinja 的 ChatML 协议测试。"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from jinja2 import Template
from tokenizers import Tokenizer

from llm_lab.chat import (
    CHAT_TEMPLATE_JINJA,
    IM_END_TOKEN,
    IM_END_TOKEN_ID,
    IM_START_TOKEN,
    IM_START_TOKEN_ID,
    SUPPORTED_ROLES,
    ChatFormatter,
    contains_control_token,
    render_hf_model_card,
    write_hf_chat_files,
)
from llm_lab.tokenizer import EOS_TOKEN, SPECIAL_TOKENS, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_DIR = ROOT / "outputs/tokenizer"
SYSTEM = {"role": "system", "content": "简洁回答。"}
USER = {"role": "user", "content": "你好"}
ASSISTANT = {"role": "assistant", "content": "你好"}
HISTORIES = [
    [USER, ASSISTANT],
    [SYSTEM, USER, ASSISTANT],
    [USER, ASSISTANT, {"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2"}],
    [SYSTEM, USER, ASSISTANT, USER, {"role": "assistant", "content": "\n  好！\n下一行"}],
]


@pytest.fixture(scope="module")
def formatter():
    return ChatFormatter(load_tokenizer(TOKENIZER_DIR))


def test_lazy_exports():
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from llm_lab import chat
assert 'llm_lab.chat.template' not in sys.modules
from llm_lab.chat import (
    CHAT_TEMPLATE_JINJA, ChatFormatter, IM_END_TOKEN, IM_END_TOKEN_ID, IM_START_TOKEN,
    IM_START_TOKEN_ID, SUPPORTED_ROLES, contains_control_token, render_hf_model_card,
    write_hf_chat_files,
)
assert not hasattr(chat, 'unknown_symbol')
assert 'llm_lab.chat.generate' not in sys.modules
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "src")], check=True)


@pytest.mark.parametrize("token_id", [0, 1, 2])
def test_reject_wrong_or_non_atomic_control_token(token_id):
    raw = json.loads((TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    raw["added_tokens"].pop(token_id)
    token = SPECIAL_TOKENS[token_id]
    with pytest.raises(ValueError, match="控制符"):
        ChatFormatter(Tokenizer.from_str(json.dumps(raw, ensure_ascii=False)))
    raw["model"]["vocab"][token] = len(raw["model"]["vocab"])
    with pytest.raises(ValueError, match="控制符"):
        ChatFormatter(Tokenizer.from_str(json.dumps(raw, ensure_ascii=False)))


@pytest.mark.parametrize("messages", HISTORIES)
@pytest.mark.parametrize("ignore_index", [-100, -7])
def test_exact_mask_and_shift(formatter, messages, ignore_index):
    assert (IM_START_TOKEN_ID, IM_END_TOKEN_ID) == (1, 2)
    assert SUPPORTED_ROLES == ("system", "user", "assistant")
    full_ids, mask = formatter.encode_conversation(messages)
    inputs, targets = formatter.encode_for_sft(messages, ignore_index=ignore_index)
    assert len(mask) == len(full_ids) == len(targets) + 1
    assert inputs == full_ids[:-1]
    expected_mask = [0] * len(full_ids)
    expected_targets = [ignore_index] * len(inputs)
    codec = formatter.tokenizer
    newline = codec.encode("\n", add_special_tokens=False).ids
    offset = 0
    for message in messages:
        header = codec.encode(f"<|im_start|>{message['role']}\n", add_special_tokens=False).ids
        body = codec.encode(message["content"], add_special_tokens=False).ids
        first = offset + len(header)
        end = first + len(body)
        next_offset = end + 1 + len(newline)
        assert full_ids[offset:next_offset] == header + body + [2] + newline
        if message["role"] == "assistant":
            expected_mask[first : end + 1] = [1] * (len(body) + 1)
            expected_targets[first - 1 : end] = body + [2]
            assert inputs[first - 1] == newline[-1] and targets[first - 1] == body[0]
            assert inputs[end - 1] == body[-1] and targets[end - 1] == 2
            assert targets[end] == ignore_index
        offset = next_offset
    assert offset == len(full_ids)
    assert mask == expected_mask
    assert targets == expected_targets


def test_assistant_requirement_and_empty_body(formatter):
    with pytest.raises(ValueError, match="assistant"):
        formatter.encode_for_sft([USER])
    history, mask = formatter.encode_conversation([USER], require_assistant=False)
    assert not any(mask) and history == formatter.format_prompt([USER], add_generation_prompt=False)
    _, targets = formatter.encode_for_sft([USER, {"role": "assistant", "content": ""}])
    assert [target for target in targets if target != -100] == [2]


@pytest.mark.parametrize(
    "messages",
    [
        None,
        [],
        [None],
        ["user"],
        [{}],
        [{"role": "user"}],
        [{"content": "hi"}],
        [{"role": "tool", "content": "hi"}],
        [{"role": "assistant", "content": 1}],
    ],
)
def test_invalid_messages(formatter, messages):
    for encode in (
        formatter.encode_conversation,
        formatter.format_prompt,
        formatter.format_prompt_text,
    ):
        with pytest.raises(ValueError):
            encode(messages)


@pytest.mark.parametrize("token", SPECIAL_TOKENS)
def test_reject_control_token_in_content(formatter, token):
    content = f"正文{token}后缀"
    assert contains_control_token(content) and not contains_control_token("<普通文本>")
    messages = [{"role": "user", "content": content}, ASSISTANT]
    for encode in (formatter.encode_for_sft, formatter.format_prompt, formatter.format_prompt_text):
        with pytest.raises(ValueError, match="控制符"):
            encode(messages)
        assert encode(messages, reject_control_tokens=False)


@pytest.mark.parametrize("messages", [[USER], [SYSTEM, USER], *HISTORIES])
@pytest.mark.parametrize("append_header", [False, True])
def test_jinja_matches_prompt_text_and_ids(formatter, messages, append_header):
    rendered = Template(CHAT_TEMPLATE_JINJA).render(
        messages=messages, add_generation_prompt=append_header
    )
    assert rendered == formatter.format_prompt_text(messages, add_generation_prompt=append_header)
    assert formatter.tokenizer.encode(rendered, add_special_tokens=False).ids == (
        formatter.format_prompt(messages, add_generation_prompt=append_header)
    )


@pytest.mark.parametrize("stop", [0, 2])
def test_decode_reply(formatter, stop):
    body = formatter.tokenizer.encode("你好", add_special_tokens=False).ids
    assert formatter.decode_reply([*body, stop, *body, 2, 0]) == "你好"
    assert formatter.decode_reply([stop, *body]) == ""
    assert formatter.decode_reply(body) == "你好"
    assert formatter.decode_reply(body, stop_token_ids=[body[-1]]) == "你"


def test_hf_chat_export(tmp_path):
    target = tmp_path / "hf"
    metadata = {
        "model_name": "lab/test",
        "base_model": "lab/base",
        "num_parameters": 12345,
        "summary": {"steps": 32},
    }
    write_hf_chat_files(target, TOKENIZER_DIR, **metadata)
    original = (TOKENIZER_DIR / "tokenizer.json").read_bytes()
    assert (target / "tokenizer.json").read_bytes() == original
    config = json.loads((target / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert config["chat_template"] == CHAT_TEMPLATE_JINJA
    assert config["eos_token"] == IM_END_TOKEN and config["pad_token"] == EOS_TOKEN
    assert config["added_tokens_decoder"]["1"]["content"] == IM_START_TOKEN
    assert json.loads((target / "generation_config.json").read_text()) == {
        "eos_token_id": [2, 0],
        "pad_token_id": 0,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50,
        "repetition_penalty": 1.15,
    }
    card = (target / "README.md").read_text(encoding="utf-8")
    assert card == render_hf_model_card(**metadata)
    assert card.startswith("---\n")
    assert yaml.safe_load(card.split("---", 2)[1]) == {
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "base_model": "lab/base",
    }
    assert "12,345" in card and '"steps": 32' in card
    example = card.split("```python\n")[1].split("```")[0]
    assert "AutoTokenizer" in example and "AutoModelForCausalLM" in example
    assert "apply_chat_template" in example and "model.generate" in example
    compile(example, "README.md", "exec")


def test_in_place_base_export_without_source_config(tmp_path):
    source = tmp_path / "tokenizer.json"
    original = (TOKENIZER_DIR / "tokenizer.json").read_bytes()
    source.write_bytes(original)
    write_hf_chat_files(tmp_path, source, is_sft=False, generation_defaults={"top_k": 10})
    assert source.read_bytes() == original
    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert config["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert config["eos_token"] == config["pad_token"] == EOS_TOKEN
    assert config["chat_template"] == CHAT_TEMPLATE_JINJA
    generation = json.loads((tmp_path / "generation_config.json").read_text())
    assert generation["eos_token_id"] == generation["pad_token_id"] == 0
    assert generation["top_k"] == 10 and generation["temperature"] == 0.7
    assert "apply_chat_template" not in (tmp_path / "README.md").read_text(encoding="utf-8")
