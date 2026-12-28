"""M6 停靠点 3：临时词表、微型配方和模拟上游，不读写本机训练资产。"""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import yaml

from llm_lab.data import download
from llm_lab.data.pack import (
    pack_jsonl_files_to_bin,
    pack_jsonl_to_bin,
    verify_packed_bin_samples,
)
from llm_lab.tokenizer import EOS_TOKEN, save_tokenizer, train_bpe_tokenizer
from llm_lab.tokenizer.eval import TokenizerAdapter

CLI = Path("scripts/prepare_v1_data.py").resolve()
RECIPE = Path("configs/data/pretrain_v1_mix.yaml").resolve()
GENERAL = "opencsg/Fineweb-Edu-Chinese-V2.2"
WIKI = "wikimedia/wikipedia"
BAIKE = "lars1234/baidu-baike-dataset"
BODY = "".join(f"第{i}组实验证明，温度与材料的导电性存在关联。" for i in range(7))
DOCS = [f"梦境{i}{BODY}" for i in range(10)]
SIZE = len(DOCS[0].encode())
TEXTS = ["世界你好，龘🚀", " \t\r\n　", "def f():\n    return 3\n", "<think>推理</think>", ""]


def _write(path, *rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(download, "_get", lambda *a, **kw: pytest.fail("测试不应发起网络请求"))


@pytest.fixture
def tokenizer(tmp_path):
    directory = tmp_path / "bpe"
    save_tokenizer(train_bpe_tokenizer(iter(TEXTS), vocab_size=280), directory)
    return directory / "tokenizer.json"


@pytest.fixture
def pipeline(tmp_path, monkeypatch, tokenizer):
    monkeypatch.chdir(tmp_path)
    main = runpy.run_path(str(CLI))["main"]
    Path("work/clean").mkdir(parents=True)
    Path("tokens").mkdir()
    _write(Path("work/clean/val.jsonl"), {"text": DOCS[9], "kind": "zh"})
    sources, calls = {}, []

    def texts(info, seed):
        repo = info["repo"]
        calls.append(repo)
        info["field"] = "text"
        if repo not in sources:
            pytest.fail(f"意外访问 {repo}")
        yield from sources[repo]

    monkeypatch.setattr(download, "_texts", texts)

    def run(*args, docs=1, general=False, backup=False, default_exclude=False):
        cfg = yaml.safe_load(RECIPE.read_bytes())
        names = ["zh_general", "zh_wiki"] if general else ["zh_wiki"]
        cfg["categories"] = {name: cfg["categories"][name] for name in names}
        for name, spec in cfg["categories"].items():
            spec["ratio"] = 1 / len(names)
            if not (backup and name == "zh_wiki"):
                spec["sources"] = spec["sources"][:1]
        cfg.update(target_total_mb=SIZE * docs * len(names) / 1_000_000, shuffle_buffer_size=1)
        Path("recipe.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        flags = [
            "--config", "recipe.yaml", "--work-dir", "work", "--output-dir", "tokens",
            "--tokenizer", str(tokenizer), "--batch-size", "2",
        ]
        if not default_exclude and "--allow-no-exclude" not in args and "--exclude-jsonl" not in args:
            flags.extend(["--exclude-jsonl", "work/clean/val.jsonl"])
        return main([*flags, *args])

    return run, sources, calls


def test_v1_recipe_keeps_m1_sources():
    m1 = runpy.run_path("scripts/prepare_data.py")["load_recipe"]
    original = m1(Path("configs/data/pretrain_mix.yaml"))
    cfg = runpy.run_path(str(CLI))["load_recipe"](RECIPE)
    assert cfg == m1(RECIPE) == {
        **original, "target_total_mb": 3900.0, "val_ratio": 0.0, "shuffle_buffer_size": 4000,
    }
    assert list(cfg["categories"]) == list(original["categories"])


def test_excludes_fingerprint_raw_and_clean_text_without_mutating_val(pipeline):
    run, sources, _ = pipeline
    val = Path("work/clean/val.jsonl")
    raw = f"<div>{DOCS[0]}</div>"
    _write(val, {"fingerprint": _fingerprint(raw)}, {"text": DOCS[1]})
    extra = Path("extra.jsonl")
    _write(extra, {"kind": "zh", "text": "<p>" + DOCS[2].replace("梦", "夢") + "</p>"})
    Path("tokens/val.bin").write_bytes(b"\x01\x00\x00\x00")
    Path("tokens/val.meta.json").write_bytes(b'{"docs":1}\n')
    frozen = {p: p.read_bytes() for p in [val, extra, *Path("tokens").iterdir()]}
    sources[WIKI] = [raw, DOCS[1].replace("梦", "夢"), DOCS[2], DOCS[3]]
    result = run("--exclude-jsonl", str(val), str(extra))
    stats = result["categories"]["zh_wiki"]
    assert stats["rejected"] == {"val_overlap": 3}
    assert stats["kept"]["bytes"] == SIZE
    rows = _read(Path("work/clean/zh_wiki.jsonl"))
    assert [row["text"] for row in rows] == [DOCS[3]]
    assert {row["fingerprint"] for row in rows}.isdisjoint(map(_fingerprint, DOCS[:3]))
    assert all(path.read_bytes() == data for path, data in frozen.items())


def test_exclusion_required_before_download(pipeline):
    run, sources, calls = pipeline
    with pytest.raises(FileNotFoundError):
        run(default_exclude=True)
    Path("empty.jsonl").touch()
    with pytest.raises(ValueError):
        run("--exclude-jsonl", "empty.jsonl")
    assert not calls
    sources[WIKI] = [DOCS[9]]
    assert run("--allow-no-exclude")["pack"]["docs"] == 1


def test_default_exclusion_and_skip_verification(pipeline):
    run, sources, _ = pipeline
    val = Path("data/clean/val.jsonl")
    val.parent.mkdir(parents=True)
    _write(val, {"text": DOCS[0]})
    sources[WIKI] = DOCS[:2]
    result = run("--verify-samples", "0", default_exclude=True)
    assert result["categories"]["zh_wiki"]["rejected"] == {"val_overlap": 1}
    assert result["pack"]["docs"] == 1 and result["verification"] is None


def test_v1_shuffle_skips_failed_probe_and_preserves_source_priority(monkeypatch):
    names = [WIKI, "unavailable", BAIKE]
    spec = {"sources": [{"repo": name, "path": "part"} for name in names]}
    config = {"categories": {"zh_wiki": spec}, "seed": 42}

    def texts(info, seed):
        if info["repo"] == "unavailable":
            raise OSError("探活失败")
        info["field"] = "text"
        yield from DOCS

    monkeypatch.setattr(download, "_texts", texts)
    probes, streams = download.probe_category_sources(config)
    records = probes["zh_wiki"]
    assert [p["status"] for p in records] == ["ok", "failed", "ok"]
    rows = list(download.iter_category_texts(records, streams["zh_wiki"], 42, 3))
    shuffled = list(download.sample_stream(iter(DOCS), 42, 3, SIZE * len(DOCS)))
    assert shuffled != DOCS and sorted(shuffled) == sorted(DOCS)
    assert rows == [(repo, text) for repo in (WIKI, BAIKE) for text in shuffled]


def test_wiki_uses_backup_until_net_budget_even_after_many_rejections(pipeline, capsys):
    run, sources, _ = pipeline
    sources[WIKI] = [DOCS[9]] * 8 + DOCS[:2]
    sources[BAIKE] = DOCS[2:5]
    result = run(docs=5, backup=True)
    stats = result["categories"]["zh_wiki"]
    assert stats["rejected"]["val_overlap"] == 8
    assert stats["kept"]["bytes"] == 5 * SIZE
    for repo, count in [(WIKI, 2), (BAIKE, 3)]:
        kept = stats["by_source"][repo]["kept"]
        assert (kept["docs"], kept["bytes"]) == (count, count * SIZE)
    assert "备源" in capsys.readouterr().out
    assert json.loads(Path("work/prepare_report.json").read_bytes())["categories"] == result["categories"]


def test_probe_only_and_limited_prefetch(pipeline):
    run, sources, calls = pipeline

    def stream(limit):
        yield from DOCS[:limit]
        pytest.fail("超出探活或打乱缓冲的预读范围")

    sources.update({WIKI: stream(1), BAIKE: stream(1)})
    run("--probe-only", backup=True)
    assert sorted(calls) == sorted([WIKI, BAIKE])
    assert not Path("work/clean/zh_wiki.jsonl").exists()
    assert not Path("tokens/train.bin").exists()
    sources.update({WIKI: stream(1), BAIKE: stream(1)})
    assert run(backup=True)["pack"]["docs"] == 1


def test_resume_after_interruption_and_refresh_one_category(pipeline):
    run, sources, calls = pipeline

    def broken():
        yield DOCS[2]
        raise OSError("断网")

    sources.update({GENERAL: DOCS[:2], WIKI: broken()})
    with pytest.raises((OSError, RuntimeError), match="断网"):
        run(docs=2, general=True)
    first = Path("work/clean/zh_general.jsonl")
    assert first.with_suffix(".done.json").is_file()
    assert not Path("work/clean/zh_wiki.done.json").exists()
    assert not Path("tokens/train.bin").exists()
    previous = first.read_bytes()
    calls.clear()
    sources[WIKI] = DOCS[1:4]
    result = run("--resume", docs=2, general=True)
    assert calls == [WIKI] and first.read_bytes() == previous
    assert result["categories"]["zh_wiki"]["rejected"]["duplicate"] == 1
    assert result["pack"]["docs"] == 4
    assert result["verification"] == {"checked": 4, "passed": True}
    train = Path("tokens/train.bin")
    previous = train.read_bytes()
    calls.clear()
    sources[GENERAL] = DOCS[3:6]
    run("--categories", "zh_general", docs=2, general=True)
    assert calls == [GENERAL] and train.read_bytes() == previous
    assert [r["text"] for r in _read(first)] == DOCS[4:6]


def test_shortfall_requires_opt_in(pipeline):
    run, sources, _ = pipeline
    sources[WIKI] = DOCS[:1]
    with pytest.raises(RuntimeError, match=str(SIZE)):
        run(docs=2)
    assert not Path("tokens/train.bin").exists()
    assert run("--allow-shortfall", docs=2)["pack"]["docs"] == 1


def test_pack_only_offline_and_rejects_tampered_shard(pipeline):
    run, sources, calls = pipeline
    sources[WIKI] = DOCS[:2]
    run(docs=2)
    train = Path("tokens/train.bin")
    expected = train.read_bytes()
    train.unlink()
    calls.clear()
    run("--pack-only", docs=2)
    assert train.read_bytes() == expected
    shard = Path("work/clean/zh_wiki.jsonl")
    shard.write_bytes(shard.read_bytes().replace(DOCS[0].encode(), DOCS[5].encode()))
    with pytest.raises(ValueError):
        run("--pack-only", docs=2)
    assert not calls and train.read_bytes() == expected


def test_new_exclusions_invalidate_completed_shards(pipeline):
    run, sources, calls = pipeline
    sources[WIKI] = DOCS[:1]
    run()
    _write(Path("work/clean/val.jsonl"), {"text": DOCS[0]})
    calls.clear()
    with pytest.raises(ValueError):
        run("--pack-only")
    assert not calls
    sources[WIKI] = DOCS[:2]
    run("--resume")
    assert calls == [WIKI]
    assert [r["text"] for r in _read(Path("work/clean/zh_wiki.jsonl"))] == [DOCS[1]]


def test_batched_pack_matches_document_encoding_and_detects_corruption(tmp_path, tokenizer):
    sources = [tmp_path / "zh.jsonl", tmp_path / "code.jsonl"]
    for path, texts in zip(sources, [TEXTS[:1], TEXTS[1:]], strict=True):
        _write(path, *({"category": path.stem, "text": text} for text in texts))
    merged = tmp_path / "merged.jsonl"
    merged.write_bytes(b"".join(p.read_bytes() for p in sources))
    single, output = tmp_path / "single.bin", tmp_path / "multi.bin"
    legacy = pack_jsonl_to_bin(merged, tokenizer, single)
    meta = pack_jsonl_files_to_bin(sources, tokenizer, output, batch_size=2)
    tok = TokenizerAdapter(tokenizer)
    assert tok.encode_batch(TEXTS) == [tok.encode(s) for s in TEXTS]
    expected = b"".join(np.asarray([*tok.encode(s), 0], dtype="<u2").tobytes() for s in TEXTS)
    assert output.read_bytes() == single.read_bytes() == expected
    assert meta == {
        **legacy, "source_jsonl": list(map(str, sources)),
        "source_sha256": hashlib.sha256(merged.read_bytes()).hexdigest(),
        "bin_sha256": hashlib.sha256(expected).hexdigest(),
    }
    assert json.loads(output.with_suffix(".meta.json").read_bytes()) == meta
    assert verify_packed_bin_samples(output, sources, tokenizer) == {
        "checked": len(TEXTS), "passed": True,
    }
    output.write_bytes(bytes([expected[0] ^ 1]) + expected[1:])
    with pytest.raises(ValueError):
        verify_packed_bin_samples(output, sources, tokenizer)


def test_batched_pack_rejects_embedded_eos(tmp_path, tokenizer):
    path = tmp_path / "source.jsonl"
    _write(path, {"text": "正常文档"}, {"text": f"前{EOS_TOKEN}后"})
    with pytest.raises(ValueError, match="EOS"):
        pack_jsonl_files_to_bin([path], tokenizer, tmp_path / "train.bin", batch_size=2)


def test_failed_bin_publish_preserves_existing_pair(tmp_path, tokenizer, monkeypatch):
    path, output = tmp_path / "source.jsonl", tmp_path / "train.bin"
    _write(path, {"text": "旧文档"})
    pack_jsonl_files_to_bin([path], tokenizer, output)
    previous = {p: p.read_bytes() for p in (output, output.with_suffix(".meta.json"))}
    replace = Path.replace

    def fail_bin(self, target):
        if target == output:
            raise OSError("写入中断")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_bin)
    _write(path, {"text": "新文档"})
    with pytest.raises(OSError, match="写入中断"):
        pack_jsonl_files_to_bin([path], tokenizer, output)
    assert all(path.read_bytes() == data for path, data in previous.items())
