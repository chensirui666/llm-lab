"""阶段 2 离线验收。仅在临时目录使用微型合成语料。"""

import hashlib
import itertools
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

from llm_lab.tokenizer import EOS_TOKEN, EOS_TOKEN_ID, SPECIAL_TOKEN_TO_ID, SPECIAL_TOKENS
from llm_lab.tokenizer import eval as ev


def test_special_token_contract():
    expected = (
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<|reserved_0|>", "<|reserved_1|>", "<|reserved_2|>",
    )
    assert SPECIAL_TOKENS == expected
    assert SPECIAL_TOKEN_TO_ID == dict(zip(expected, range(12)))
    assert EOS_TOKEN == expected[0] and EOS_TOKEN_ID == 0


def test_common_hanzi(tmp_path):
    chars = ev.load_common_hanzi()
    assert len(chars) == len(set(chars)) == 3500
    assert all("\u4e00" <= c <= "\u9fff" for c in chars)
    assert set("的一国学模型") <= set(chars)
    # Unicode 17.0 kTGH 2013:1–3500，按序拼接后的 UTF-8 摘要。
    assert hashlib.sha256(chars.encode()).hexdigest() == (
        "be6a1aa43b1cf5234b42c8187ca6d568c54ff5cda9c44600ce653a4b20d8dc9d"
    )
    path = tmp_path / "chars.txt"
    path.write_text(" # 注释\n\n" + " \t".join(chars), encoding="utf-8")
    assert ev.load_common_hanzi(path) == chars
    for invalid in (chars[1:], chars + "龘", chars[1:] + chars[1], chars[1:] + "A"):
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError, match="3500"):
            ev.load_common_hanzi(path)


def test_boundary_set():
    categories, texts = zip(*ev.BOUNDARY_CASES)
    assert len(set(texts)) == len(texts) == 30
    assert Counter(categories) == dict.fromkeys(
        ["生僻字与繁体", "Emoji 与数学符号", "数字与算术", "代码缩进与转义",
         "Special Tokens", "极端空白与边界"], 5
    )
    assert {"", "    ", "\n\n\n", "2026", "20261223", "".join(SPECIAL_TOKENS)} <= set(texts)
    assert any("\n    " in text and "\n        " in text for text in texts)
    assert any("\n\t" in text for text in texts)
    assert len(ev.INSPECTION_SAMPLES) == 4


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("qk_norm", [True, False])
@pytest.mark.parametrize(
    "model,embedding,backbone,qk_params",
    [
        # 8 × (1,769,472 + 4,718,592 + 1,536) + 768，再选配 8 × 192。
        ("base_64m", 4_915_200, 51_917_568, 1_536),
        # 6 × (393,216 + 1,179,648 + 768) + 384，再选配 6 × 128。
        ("tiny_15m", 2_457_600, 9_442_176, 768),
    ],
)
def test_model_params(model, embedding, backbone, qk_params, tied, qk_norm):
    cfg = yaml.safe_load(Path(f"configs/model/{model}.yaml").read_text(encoding="utf-8"))
    cfg.update(tie_word_embeddings=tied, use_qk_norm=qk_norm)
    transformer = backbone + (qk_params if qk_norm else 0)
    head = 0 if tied else embedding
    total = embedding + head + transformer
    assert ev.estimate_dense_model_params(cfg, 6400) == {
        "embedding_params": embedding, "lm_head_params": head,
        "transformer_params": transformer, "total_params": total,
        "embedding_ratio": 100 * embedding / total,
    }


@pytest.mark.parametrize(
    "vocab,total,percent",
    [(6400, 56_834_304, 8.65), (8192, 58_210_560, 10.81), (16384, 64_502_016, 19.51)],
)
def test_base_cost_preview(vocab, total, percent):
    config = yaml.safe_load(ev.DEFAULT_MODEL_CONFIG.read_text(encoding="utf-8"))
    result = ev.estimate_dense_model_params(config, vocab)
    assert result["total_params"] == total
    assert round(result["embedding_ratio"], 2) == percent


def _train_tiny():
    corpus = ["中"] * 6 + ["ab"] * 3 + ["2026"]
    split = pre_tokenizers.Split(Regex(r"\p{N}"), behavior="isolated")
    if hasattr(Tokenizer, "train_from_iterator"):
        from tokenizers.trainers import BpeTrainer

        tok = Tokenizer(models.BPE())
        byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tok.pre_tokenizer = pre_tokenizers.Sequence([split, byte_level])
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(corpus, trainer=BpeTrainer(
            vocab_size=271, special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=byte_level.alphabet(), show_progress=False,
        ))
        return tok

    # HF 1.0 将 ByteLevel 移到 BPE 模型内部，未提供 Python trainer。
    # 只在测试中用真实编码结果学习三次最高频相邻对，数字各自隔离。
    alphabet = [chr(i) for i in range(256) if chr(i).isprintable() and i != 32]
    alphabet += [chr(256 + i) for i in range(256 - len(alphabet))]
    vocab = {s: i for i, s in enumerate((*SPECIAL_TOKENS, *alphabet))}
    tok = Tokenizer(models.BPE(vocab, [], byte_level=True))
    tok.pre_tokenizer = split
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(list(SPECIAL_TOKENS))
    merges = []
    for _ in range(3):
        compiled = tok.compile()
        pairs = Counter()
        for word in corpus:
            if not word.isdigit():
                tokens = compiled.tokenize(word)
                pairs.update(itertools.pairwise(tokens))
        pair = pairs.most_common(1)[0][0]
        merges.append(pair)
        vocab["".join(pair)] = len(vocab)
        tok.model = models.BPE(vocab, merges, byte_level=True)
    return tok


@pytest.fixture
def tiny(tmp_path):
    tok = _train_tiny()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return tok, path


def test_tiny_training(tiny):
    tok, _ = tiny
    codec = tok.compile() if hasattr(tok, "compile") else tok
    for text, count in [("中", 1), ("ab", 1), ("2026", 4), ("🚀", 4)]:
        ids = codec.encode(text, add_special_tokens=False).ids
        assert len(ids) == count
        assert codec.decode(ids, skip_special_tokens=False) == text


@pytest.fixture
def corpus(tmp_path):
    val = tmp_path / "val.jsonl"
    train = tmp_path / "train.jsonl"
    rows = [
        ("zh_general", "中A"), ("zh_general", "中中"), ("zh_wiki", "𠮷!"),
        ("code", "ab\n"), ("en_general", "A"), ("math", "20🚀"),
    ]
    val.write_text("".join(json.dumps({"category": k, "text": v}) + "\n" for k, v in rows))
    train.write_text("".join(json.dumps({"text": v}) + "\n" for v in ["中中中", "中中", "AAAA", EOS_TOKEN]))
    return val, train


def test_evaluate_complete(tiny, corpus):
    tok, path = tiny
    val, train = corpus
    result = ev.evaluate_tokenizer(tok, val, train_path=train, name="tiny")
    assert result == ev.evaluate_tokenizer(path, val, train_path=train, name="tiny")
    assert result["vocab_size"] == 271
    buckets = result["compression"]
    assert set(buckets) == {"zh_general", "zh_wiki", "code", "en_general", "math", "overall"}
    assert buckets["zh_general"] == {
        "docs": 2, "utf8_bytes": 10, "tokens": 4, "bytes_per_token": 2.5,
        "hanzi_chars": 3, "hanzi_per_token": 0.75,
    }
    assert buckets["zh_wiki"]["hanzi_chars"] == 1
    assert buckets["zh_wiki"]["hanzi_per_token"] == 1 / 5
    assert buckets["overall"] == {
        "docs": 6, "utf8_bytes": 25, "tokens": 18, "bytes_per_token": 25 / 18,
    }
    cov = result["coverage"]
    assert cov["hanzi_3500_single_token_count"] == 1
    assert cov["hanzi_3500_single_token_rate"] == 1 / 3500
    dist = cov["hanzi_3500_split_distribution"]
    assert dist["1"] == 1 and dist["2"] > 0 and dist["3"] > 0 and dist[">=4"] == 0
    assert sum(dist.values()) == 3500 and cov["hanzi_3500_zero_token_count"] == 0
    assert len(cov["hanzi_3500_split_examples"]) == 10
    assert cov["raw_byte_token_rate"] == 14 / 18
    assert cov["non_ascii_fallback_byte_rate"] == 8 / 18
    util = result["utilization"]
    assert util["val_vocab_hit_count"] == 14
    assert util["val_vocab_hit_rate"] == 14 / 271
    assert util["train_vocab_size"] == 259
    assert util["train_zero_count"] == 257
    assert util["train_zero_rate"] == 257 / 259
    assert util["train_lt5_count"] == 258
    assert util["undertrained_lt5_rate"] == 258 / 259
    assert result["model"]["total_params"] == 51_919_104 + 271 * 768
    assert result["correctness"] == {
        "passed": True, "val_roundtrip_failures": 0, "first_val_failure": None,
        "val_merged_digit_ids": [], "val_special_failure_docs": 0,
        "boundary_total": 30, "boundary_failures": [], "special_token_failures": [],
    }
    assert "↵ | · | · | · | ·" in result["inspection"]["Python"]
    assert "<think> | " in result["inspection"]["工具对话"]


def test_digit_merges_fail_even_when_lossless(tiny, corpus):
    tok, _ = tiny
    tok.add_tokens(["2026"])
    result = ev.evaluate_tokenizer(tok, corpus[0])
    checks = result["correctness"]
    assert not checks["passed"] and checks["val_roundtrip_failures"] == 0
    assert {f["text"] for f in checks["boundary_failures"]} == {"2026", "20261223"}
    assert all(f["errors"] == ["数字未逐位切分"] for f in checks["boundary_failures"])
    assert "数字未逐位切分" in ev.render_markdown_report([result])


def test_digit_merge_only_seen_in_val(tiny, tmp_path):
    tok, _ = tiny
    tok.add_tokens(["99"])
    val = tmp_path / "val.jsonl"
    val.write_text(json.dumps({"category": "math", "text": "99<|reserved_0|>"}))
    result = ev.evaluate_tokenizer(tok, val)
    checks = result["correctness"]
    assert not checks["passed"] and not checks["boundary_failures"]
    assert checks["val_merged_digit_ids"] == [271]
    assert "涉及 1 个词表项" in ev.render_markdown_report([result])


def test_missing_special_token(tiny, corpus):
    _, path = tiny
    path.write_text(path.read_text().replace("<|reserved_2|>", "<|replaced|>"))
    checks = ev.evaluate_tokenizer(path, corpus[0])["correctness"]
    assert not checks["passed"]
    failure, = checks["special_token_failures"]
    assert failure["expected_id"] == 11 and len(failure["ids"]) > 1
    assert not failure["registered"]
    assert all(f["errors"] == ["控制符拆分或 ID 不符"] for f in checks["boundary_failures"])
    assert len(checks["boundary_failures"]) == 2


def test_swapped_special_ids(tiny, tmp_path):
    _, path = tiny
    source = path.read_text().replace("<think>", "SWAP").replace("</think>", "<think>")
    path.write_text(source.replace("SWAP", "</think>"))
    val = tmp_path / "val.jsonl"
    val.write_text(json.dumps({"category": "code", "text": "<think>中</think>"}))
    checks = ev.evaluate_tokenizer(path, val)["correctness"]
    assert not checks["passed"] and checks["val_roundtrip_failures"] == 0
    assert checks["val_special_failure_docs"] == 1
    assert [x["ids"] for x in checks["special_token_failures"]] == [[4], [3]]


def test_non_bytelevel_tokenizer(corpus):
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "A": 1}, unk_token="[UNK]"))
    result = ev.evaluate_tokenizer(tok, corpus[0])
    assert result["coverage"]["raw_byte_token_count"] == 1
    assert result["coverage"]["non_ascii_fallback_byte_count"] == 0
    assert not result["correctness"]["passed"]
    assert len(result["correctness"]["special_token_failures"]) == 12


def test_val_first_failure_and_full_scan(tiny, corpus):
    tok, _ = tiny
    tok.normalizer = normalizers.Lowercase()
    result = ev.evaluate_tokenizer(tok, corpus[0])
    checks = result["correctness"]
    assert not checks["passed"] and checks["val_roundtrip_failures"] == 2
    assert checks["first_val_failure"] == {
        "line": 1, "category": "zh_general", "text": "中A", "decoded": "中a",
    }
    assert result["compression"]["overall"]["docs"] == 6
    assert "val 第 1 行" in ev.render_markdown_report([result])


def test_special_in_val_and_optional_train(tiny, tmp_path):
    val = tmp_path / "val.jsonl"
    val.write_text(json.dumps({"category": "code", "text": "<think>中</think>"}))
    result = ev.evaluate_tokenizer(tiny[0], val)
    assert result["correctness"]["passed"]
    assert result["utilization"]["val_vocab_hit_count"] == 3
    assert result["coverage"]["raw_byte_token_rate"] == 0
    assert result["utilization"]["train_lt5_count"] is None
    assert result["compression"]["math"]["bytes_per_token"] is None
    assert "| — | — |" in ev.render_markdown_report([result])


@pytest.mark.parametrize("bad", ["", '{"category":"other","text":"a"}'])
def test_invalid_val_cannot_pass(tiny, tmp_path, bad):
    val = tmp_path / "val.jsonl"
    val.write_text(bad)
    with pytest.raises(ValueError, match="没有文档|未知领域"):
        ev.evaluate_tokenizer(tiny[0], val)


def _cli(*args):
    return subprocess.run(
        [sys.executable, "scripts/eval_tokenizers.py", *args],
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
        capture_output=True, text=True, check=False,
    )


def test_cli_comparison_and_markdown(tmp_path, tiny, corpus):
    _, path = tiny
    val, train = corpus
    output = tmp_path / "reports" / "eval.json"
    md = output.with_suffix(".md")
    run = _cli(
        "--tokenizer", f"样本={path}", "--tokenizer", path,
        "--val", val, "--train", train, "--model-config", "configs/model/tiny_15m.yaml",
        "--output-json", output, "--output-md", md,
    )
    assert run.returncode == 0, run.stderr
    results = json.loads(output.read_text(encoding="utf-8"))
    assert [r["name"] for r in results] == ["样本", path.parent.name]
    assert all(r["model"]["total_params"] == 9_442_944 + 271 * 384 for r in results)
    assert all(r["utilization"]["train_lt5_count"] == 258 for r in results)
    report = md.read_text(encoding="utf-8")
    assert report == ev.render_markdown_report(results)
    for label in ("核心总表", "分领域压缩效率", "常用汉字覆盖与字节退化", "词表利用率与死词风险",
                  "正确性硬红线", "肉眼切词抽检", "0/30", "0/12", "77.78%", "44.44%"):
        assert label in report
    for title, text in ev.INSPECTION_SAMPLES.items():
        assert f"### {title}" in report and text in report
        assert report.count(results[0]["inspection"][title]) == 2


def test_cli_red_line_saves_diagnostics(tiny, corpus, tmp_path):
    tok, path = tiny
    tok.add_tokens(["2026"])
    tok.save(str(path))
    output = tmp_path / "failed.json"
    run = _cli("--tokenizer", path, "--val", corpus[0], "--output-json", output)
    assert run.returncode == 1, run.stderr
    assert "**失败**" in run.stdout and "数字未逐位切分" in run.stdout
    assert not json.loads(output.read_text())[0]["correctness"]["passed"]


def test_cli_protects_inputs(tiny, corpus):
    _, path = tiny
    before = path.read_bytes()
    run = _cli("--tokenizer", path, "--val", corpus[0], "--output-md", path)
    assert run.returncode == 2 and "冲突" in run.stderr
    assert path.read_bytes() == before
