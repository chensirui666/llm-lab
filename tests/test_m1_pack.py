"""M1 Step 6 离线测试，使用微型词表和临时文件。"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from llm_lab.data import TokenMemmap
from llm_lab.data.pack import freeze_tokenizer, pack_jsonl_to_bin
from llm_lab.tokenizer import EOS_TOKEN, SPECIAL_TOKENS, save_tokenizer, train_bpe_tokenizer
from llm_lab.tokenizer.eval import TokenizerAdapter

ROWS = [
    ("zh_general", "世界你好，2026！🌏"),
    ("code", "def square(x):\n    return x * x\n\t# 备注\n"),
    ("zh_general", "<think>多字节龘</think>  "),
    ("math", ""),
]


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "bpe"
    trained = train_bpe_tokenizer((text for _, text in ROWS), vocab_size=280)
    save_tokenizer(trained, directory)
    return directory


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "clean.jsonl"
    lines = [json.dumps({"category": c, "text": s}, ensure_ascii=False) for c, s in ROWS]
    path.write_bytes(("\n" + "\r\n\n".join(lines) + "\n").encode())
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("with_meta", [True, False])
def test_freeze_and_repeat(source, tmp_path, with_meta):
    if with_meta:
        (source / "train_meta.json").write_text('{"vocab_size": 280}', encoding="utf-8")
    dest = tmp_path / "outputs/tokenizer"
    info = freeze_tokenizer(source, dest)
    assert info["tokenizer_sha256"] == _sha(source / "tokenizer.json")
    assert info["vocab_size"] == 280 and info["eos_token_id"] == 0
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == {
        p.name: p.read_bytes() for p in source.iterdir()
    }
    tok = TokenizerAdapter(dest / "tokenizer.json")
    assert [tok.encode(symbol) for symbol in SPECIAL_TOKENS] == [[i] for i in range(12)]
    assert freeze_tokenizer(source, dest) == info


@pytest.mark.parametrize("key,value,error", [
    ("vocab_size", 281, "vocab_size"),
    ("tokenizer_sha256", "incorrect", "SHA-256"),
])
def test_freeze_rejects_mismatched_meta(source, tmp_path, key, value, error):
    (source / "train_meta.json").write_text(json.dumps({key: value}), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        freeze_tokenizer(source, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_freeze_checks_protocol_before_publish(source, tmp_path):
    dest = tmp_path / "dest"
    freeze_tokenizer(source, dest)
    config = source / "tokenizer_config.json"
    previous = config.read_bytes()
    obj = json.loads(previous)
    obj["added_tokens_decoder"]["11"]["content"] = EOS_TOKEN
    config.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="SPECIAL_TOKENS"):
        freeze_tokenizer(source, dest)
    assert (dest / config.name).read_bytes() == previous


def test_reject_oversized_vocab(source, corpus, tmp_path):
    path = source / "tokenizer.json"
    spec = json.loads(path.read_bytes())
    vocab = spec["model"]["vocab"]
    vocab.update({f"spare_{i}": i for i in range(len(vocab), 65536)})
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="65535"):
        pack_jsonl_to_bin(corpus, path, tmp_path / "train.bin")
    assert not (tmp_path / "train.bin").exists()


def test_pack_roundtrip_and_meta(source, corpus, tmp_path):
    frozen = tmp_path / "tokenizer"
    freeze_tokenizer(source, frozen)
    tokenizer = frozen / "tokenizer.json"
    output = tmp_path / "tokens/train.bin"
    meta = pack_jsonl_to_bin(corpus, tokenizer, output)
    tok = TokenizerAdapter(tokenizer)
    data = np.fromfile(output, dtype="<u2")
    ends = np.flatnonzero(data == 0)
    assert len(ends) == len(ROWS) and ends[-1] == len(data) - 1
    start = 0
    categories = {}
    for (category, text), end in zip(ROWS, ends.tolist(), strict=True):
        assert tok.decode(data[start:end].tolist()).encode() == text.encode()
        group = categories.setdefault(category, {"docs": 0, "utf8_bytes": 0, "tokens": 0})
        group["docs"] += 1
        group["utf8_bytes"] += len(text.encode())
        group["tokens"] += len(tok.encode(text)) + 1
        start = end + 1
    size = sum(len(text.encode()) for _, text in ROWS)
    assert len(data) == sum(b["tokens"] for b in categories.values())
    assert output.stat().st_size == 2 * len(data)
    assert json.loads(output.with_suffix(".meta.json").read_bytes()) == meta
    assert meta == {
        "dtype": "uint16", "byte_order": "little", "vocab_size": 280, "eos_token_id": 0,
        "tokenizer_sha256": _sha(tokenizer), "source_jsonl": str(corpus),
        "source_sha256": _sha(corpus), "docs": len(ROWS), "total_tokens": len(data),
        "utf8_bytes": size, "bytes_per_token": size / len(data),
        "bytes_per_token_includes_eos": True, "by_category": categories,
    }


@pytest.mark.parametrize("bad,exc", [
    (b'{"text": 42}', TypeError),
    (b'{"text":"a<|endoftext|>b"}', ValueError),
    (b'{', ValueError),
])
def test_failed_repack_keeps_existing_pair(source, corpus, tmp_path, bad, exc):
    output = tmp_path / "tokens/val.bin"
    pack_jsonl_to_bin(corpus, source, output)
    previous = {p.name: p.read_bytes() for p in output.parent.iterdir()}
    corpus.write_bytes(corpus.read_bytes() + bad)
    with pytest.raises(exc):
        pack_jsonl_to_bin(corpus, source, output)
    assert {p.name: p.read_bytes() for p in output.parent.iterdir()} == previous


def test_cli_and_skip_freeze(source, corpus, tmp_path):
    dest = tmp_path / "frozen"
    output = tmp_path / "tokens"
    cmd = [
        sys.executable, "scripts/prepare_tokens.py", "--train", corpus, "--val", corpus,
        "--output-dir", output, "--frozen-dir", dest,
    ]
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    subprocess.run([*cmd, "--source-tokenizer", source], env=env, check=True)
    for split in ("train", "val"):
        assert (output / f"{split}.bin").is_file()
        meta = json.loads((output / f"{split}.meta.json").read_bytes())
        assert meta["tokenizer_sha256"] == _sha(dest / "tokenizer.json")
    subprocess.run([*cmd, "--skip-freeze", "--source-tokenizer", tmp_path / "missing",
                    "--output-dir", tmp_path / "second"], env=env, check=True)
    for path in output.iterdir():
        assert path.read_bytes() == (tmp_path / "second" / path.name).read_bytes()


@pytest.mark.parametrize("stride,count", [(None, 4), (1, 14), (3, 5), (7, 2), (20, 1)])
def test_windows_and_bounds(tmp_path, stride, count):
    path = tmp_path / "train.bin"
    np.arange(18, dtype="<u2").tofile(path)
    data = TokenMemmap(str(path), seq_len=4, stride=stride)
    assert isinstance(data.tokens, np.memmap)
    assert len(data) == data.n_samples == count
    assert data.total_tokens == 18
    for i in range(count):
        x, y = data[i]
        pos = i * (stride or 4)
        assert x.dtype == y.dtype == np.uint16
        assert not x.flags.writeable and not y.flags.writeable
        assert np.shares_memory(x, data.tokens) and np.shares_memory(y, data.tokens)
        np.testing.assert_array_equal(x, np.arange(pos, pos + 4))
        np.testing.assert_array_equal(y, np.arange(pos + 1, pos + 5))
        np.testing.assert_array_equal(y[:-1], x[1:])
    for idx in (-1, count, count + 1):
        with pytest.raises(IndexError):
            data[idx]


@pytest.mark.parametrize("size", [0, 3, 4, 5])
def test_minimum_window(tmp_path, size):
    path = tmp_path / "tokens.bin"
    np.arange(size, dtype="<u2").tofile(path)
    if size == 5:
        assert len(TokenMemmap(path, 4)) == 1
    else:
        with pytest.raises(ValueError, match="seq_len"):
            TokenMemmap(path, 4)


def test_invalid_window_and_truncated_file(tmp_path):
    path = tmp_path / "tokens.bin"
    path.write_bytes(b"12345")
    for seq_len, stride in [(0, None), (-1, 1), (1, 0), (1, -1)]:
        with pytest.raises(ValueError, match="正整数"):
            TokenMemmap(path, seq_len, stride)
    with pytest.raises(ValueError, match="uint16"):
        TokenMemmap(path, 1)
