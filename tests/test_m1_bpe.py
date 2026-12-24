"""M1 Step 5 离线测试，训练与评测仅使用合成语料。"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from llm_lab.tokenizer import (
    EOS_TOKEN,
    PRETOKENIZE_PATTERN,
    SPECIAL_TOKENS,
    load_tokenizer,
    save_tokenizer,
    train_bpe_tokenizer,
)
from llm_lab.tokenizer.eval import TokenizerAdapter, evaluate_tokenizer

SAMPLES = {
    "zh_general": "中文分词测试，地球绕着太阳公转。Hello世界！",
    "zh_wiki": "自然语言处理与机器学习，中国百科全书。",
    "en_general": "We're learning ByteLevel encoding. Don't change the spaces!",
    "code": "def square(x):\n    if x:\n        return x * x\n\treturn 0\n",
    "math": "x2026y+0123456789=3.1415926!-42" * 8,
}


def _jsonl(path, rows):
    path.write_text(
        "\n" + "\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def tiny(tmp_path):
    trained = train_bpe_tokenizer(iter(SAMPLES.values()), vocab_size=320)
    directory = tmp_path / "bpe_320"
    save_tokenizer(trained, directory)
    return directory


def test_saved_contract(tiny):
    spec = json.loads((tiny / "tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads((tiny / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert spec["normalizer"] is None and spec["model"]["type"] == "BPE"
    assert spec["decoder"]["type"] == "ByteLevel"
    split, byte_level = spec["pre_tokenizer"]["pretokenizers"]
    assert split["type"] == "Split" and split["behavior"] == "Isolated"
    assert split["pattern"]["Regex"] == PRETOKENIZE_PATTERN
    assert byte_level["type"] == "ByteLevel"
    assert byte_level["add_prefix_space"] is byte_level["use_regex"] is False
    assert config["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert config["pad_token"] == config["eos_token"] == EOS_TOKEN
    assert config["bos_token"] is config["unk_token"] is None
    assert config["clean_up_tokenization_spaces"] is False
    assert config["additional_special_tokens"] == list(SPECIAL_TOKENS[1:])
    tok = TokenizerAdapter(load_tokenizer(tiny))
    assert len(tok.vocab) == len(spec["model"]["vocab"]) == 320
    assert len(spec["added_tokens"]) == len(config["added_tokens_decoder"]) == 12
    for i, symbol in enumerate(SPECIAL_TOKENS):
        item = spec["added_tokens"][i]
        assert item["content"] == symbol and item["special"] is True
        assert item["id"] == tok.vocab[symbol] == i
        assert config["added_tokens_decoder"][str(i)] == {
            k: v for k, v in item.items() if k != "id"
        }
        assert tok.encode(symbol) == [i]
    assert tok.encode("".join(SPECIAL_TOKENS)) == list(range(12))


def test_digits_and_roundtrip(tiny):
    tok = TokenizerAdapter(load_tokenizer(tiny / "tokenizer.json"))
    assert len(tok.encode("2026")) == 4
    assert not any(
        re.search(r"[0-9]", token) and len(token) > 1
        for token in tok.vocab if token not in SPECIAL_TOKENS
    )
    for text in [*SAMPLES.values(), "  Ａa０0🌏龘\r\n    \t  ", "<think>123</think>", ""]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        pieces = [tok.decode([i]) for i in ids]
        assert [p for p in pieces if re.search("[0-9]", p)] == re.findall("[0-9]", text)


def test_pretoken_boundaries():
    # 让每个分段都学到完整的一词，检查跨语言和缩进边界。
    parts = ["We", "'re", "中文", "!!", "2", "0", "\n", "    ", "x", "\t"]
    text = "".join(parts)
    # 四空格只需两条规则，第二条将两个双空格合并。
    trained = train_bpe_tokenizer([text] * 10, vocab_size=268 + 1 + 2 + 5 + 1 + 2)
    tok = TokenizerAdapter(trained.tokenizer)
    assert [tok.decode([i]) for i in tok.encode(text)] == parts


def test_full_eval(tiny, tmp_path):
    train = _jsonl(tmp_path / "train.jsonl", [{"text": s} for s in SAMPLES.values()])
    val = _jsonl(tmp_path / "val.jsonl", [
        {"category": category, "text": text + "\n\t新样本a2026b<|reserved_0|>"}
        for category, text in SAMPLES.items()
    ])
    result = evaluate_tokenizer(tiny / "tokenizer.json", val, train_path=train)
    check = result["correctness"]
    assert check["passed"], check
    assert check["val_merged_digit_ids"] == [] and check["boundary_total"] == 30
    assert result["compression"]["overall"]["docs"] == 5
    assert result["utilization"]["train_vocab_size"] == 320 - 12
    assert result["utilization"]["train_lt5_count"] is not None


def test_reject_wrong_size():
    with pytest.raises(ValueError, match="至少"):
        train_bpe_tokenizer(["a"], 267)
    with pytest.raises(ValueError, match="实际词表大小"):
        train_bpe_tokenizer(["1234"], 280)


def test_cli_controlled_input(tmp_path):
    train = _jsonl(tmp_path / "train.jsonl", [{"text": s} for s in SAMPLES.values()])
    run = subprocess.run(
        [sys.executable, "scripts/train_tokenizers.py", "--train", train,
         "--vocab-sizes", "280", "300", "--output-dir", tmp_path],
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
        capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stderr
    for size in (280, 300):
        path = tmp_path / f"bpe_{size}"
        meta = json.loads((path / "train_meta.json").read_text(encoding="utf-8"))
        assert meta["vocab_size"] == len(TokenizerAdapter(load_tokenizer(path)).vocab) == size
        assert meta["train_sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()
        assert meta["docs"] == len(SAMPLES)
        assert meta["utf8_bytes"] == sum(len(s.encode("utf-8")) for s in SAMPLES.values())
        assert meta["elapsed_seconds"] >= 0
