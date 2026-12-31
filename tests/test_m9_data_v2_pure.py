"""M9 离线合成语料、真实 M8 考卷和纯调度契约。"""

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from runpy import run_path

import pytest
import yaml

from llm_lab.data import download, pack
from llm_lab.data.clean import assign_split, clean_document, contains_special_token
from llm_lab.eval.contamination import EvalContaminationIndex
from llm_lab.eval.manifest import iter_jsonl, sha256_file
from llm_lab.tokenizer import save_tokenizer, train_bpe_tokenizer
from llm_lab.tokenizer.special_tokens import SPECIAL_TOKENS
from llm_lab.train import DeterministicSampleCursor, PretrainConfig, compute_swa_save_steps

ROOT = Path(__file__).resolve().parents[1]
ABLATION = run_path(str(ROOT / "scripts/run_m9_local_ablation.py"))
# 上面的脚本已将仓库根目录加入 sys.path，子进程需要可按模块名导入的 worker。
prep = import_module("scripts.prepare_v2_data")
load_seen = prep.load_seen_fingerprints
write_seen = prep.write_seen_fingerprints


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def short(text):
    return bytes.fromhex(fingerprint(text))[:16]


def write_docs(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({"text": text, "fingerprint": fingerprint(text)}) + "\n" for text in texts
        ),
        encoding="utf-8",
    )


def read_docs(path):
    return [row["text"] for _, row in iter_jsonl(path)]


@pytest.fixture
def tokenizer(tmp_path):
    directory = tmp_path / "bpe"
    save_tokenizer(
        train_bpe_tokenizer(iter(["普通语料", "a document", "answer"]), vocab_size=280), directory
    )
    return directory / "tokenizer.json"


def test_official_recipes():
    smoke = PretrainConfig.from_yaml(ROOT / "configs/train/pretrain_v2_smoke_15m.yaml")
    assert (smoke.seq_len, smoke.max_steps, smoke.batch_warmup_steps, smoke.swa_save_count) == (
        256,
        24,
        6,
        3,
    )
    assert not any((smoke.compile, smoke.export_hf, smoke.use_wandb, smoke.use_swanlab))
    previous = None
    for stage, seed, budget, ratios in (
        (1, 1042, 4800, [48, 18, 14, 12, 8]),
        (2, 142, 1900, [30, 20, 22, 18, 10]),
        (3, 242, 950, [23, 12, 25, 22, 10, 8]),
    ):
        name = f"pretrain_v2_stage{stage}"
        recipe = prep.load_v2_recipe(ROOT / f"configs/data/{name}.yaml")
        assert recipe["stage"] == stage and recipe["seed"] == seed
        assert recipe["target_total_mb"] == budget
        categories = recipe["categories"]
        assert [spec["ratio"] for spec in categories.values()] == [ratio / 100 for ratio in ratios]
        assert (recipe["diag_val_ratio"], recipe["diag_val_max_mb"]) == (
            (0, 0) if stage == 1 else (0.01, 3.5)
        )
        assert "python-edu" not in str(categories)
        assert "project-numina/NuminaMath-1.5" in str(categories)
        suffix = "_anneal" if stage == 3 else ""
        cfg = PretrainConfig.from_yaml(ROOT / f"configs/train/{name}{suffix}_64m.yaml")
        assert (
            cfg.document_masking and cfg.mask_cross_doc_targets and cfg.compile and cfg.fused_adamw
        )
        assert (cfg.lr_schedule, cfg.lr, cfg.min_lr, cfg.z_loss_weight) == ("wsd", 8e-4, 1e-5, 1e-4)
        assert cfg.max_steps == (12444, 4580, 2290)[stage - 1]
        assert cfg.wsd_decay_steps == ("all" if stage == 3 else 0)
        assert cfg.export_hf == (stage == 3)
        if stage == 1:
            assert cfg.batch_warmup_steps == 1600 and cfg.milestone_tokens == 1060000000
        else:
            assert previous is not None
            assert cfg.init_optimizer and not cfg.warmup_steps and not cfg.batch_warmup_steps
            assert (
                Path(cfg.init_from)
                == Path(previous.output_dir) / f"checkpoints/step_{previous.max_steps:07d}.pt"
            )
            assert Path(cfg.diag_val_bin) == Path(cfg.train_bin).with_name("val_diag.bin")
            for spec in categories.values():
                if spec["kind"] == "zh":
                    assert spec["min_chars"] == (250 if stage == 2 else 300)
                if spec["kind"] == "en":
                    assert spec["sources"][0]["text_field"] == "text"
        previous = cfg
    assert categories["zh_qa_knowledge"]["fallback_category"] == "zh_edu_elite"
    assert cfg.swa_save_count == 5 and cfg.swa_save_dtype == "fp32"


def sample_stream(cfg):
    schedule = cfg.build_batch_schedule()
    cursor = DeterministicSampleCursor(37, schedule, seed=cfg.seed)
    return [
        index
        for step in range(1, cfg.max_steps + 1)
        for micro in range(schedule.grad_accum_for_step(step))
        for index in cursor.micro_batch_indices(step, micro)
    ]


def test_ablation_cli_same_stream_and_exact_budget():
    check_import = (
        "import runpy, sys; "
        "api = runpy.run_path('scripts/run_m9_local_ablation.py'); "
        "api['build_configs'](api['parse_args'](['--quick'])); assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", check_import], cwd=ROOT, check=True)
    parse = ABLATION["parse_args"]
    for flags, budget, steps in (
        ([], 1048576, 256),
        (["--quick"], 65536, 16),
        (["--total-tokens", "32768", "--seed", "5"], 32768, 8),
    ):
        args = parse(flags)
        baseline, full = ABLATION["build_configs"](args)
        assert baseline.seed == full.seed == args.seed
        assert baseline.train_bin == full.train_bin and baseline.val_bin == full.val_bin
        assert (
            not baseline.document_masking
            and not baseline.z_loss_weight
            and not baseline.batch_warmup_steps
        )
        assert baseline.lr_schedule == "cosine" and baseline.min_lr == baseline.lr * 0.1
        assert full.document_masking and full.mask_cross_doc_targets and full.z_loss_weight == 1e-4
        assert baseline.max_steps == steps and full.max_steps == steps + 5
        samples = sample_stream(baseline)
        assert len(samples) * 256 == budget and samples == sample_stream(full)
        saves = compute_swa_save_steps(full.max_steps, full.swa_save_count, full.swa_start_fraction)
        assert len(set(saves)) == 5 and saves[0] > full.max_steps - full.wsd_decay_steps
    with pytest.raises(ValueError):
        ABLATION["build_configs"](parse(["--total-tokens", "65537"]))
    with pytest.raises(ValueError, match="冻结目录"):
        ABLATION["main"](["--output-dir", "data/eval/smoke"])


def test_recursive_jsonl_and_gzip(monkeypatch):
    root = "https://huggingface.co/api/datasets/demo/qa/tree/v1"
    pages = {
        root + "?limit=1000": (
            [{"type": "directory", "path": "dir"}],
            f'<{root}?cursor=2>; rel="next"',
        ),
        root + "?cursor=2": ([{"path": "ignore.parquet"}, {"path": "file.jsonl"}], ""),
        root + "/dir?limit=1000": ([{"type": "directory", "path": "dir/sub"}], ""),
        root + "/dir/sub?limit=1000": (
            [{"path": "dir/sub/nested.jsonl.gz"}, {"path": "ignore.json"}],
            "",
        ),
    }
    files = {
        "file.jsonl": '{"question":"甲","answer":"乙"}\n{"question":"错","answer":[]}'.encode(),
        "dir/sub/nested.jsonl.gz": gzip.compress('{"instruction":"丙",'.encode())
        + gzip.compress('"output":"丁"}'.encode()),
        "book.json": b'{"prompt":"IGNORE","text":"book","content":"wrong"}',
        "math.json.gz": gzip.compress(b'{"text":"ignore","problem":"one","solution":"two"}'),
    }

    def get(url, start=0, length=0):
        if not length:
            items, link = pages[url]
            return json.dumps(items).encode(), link
        data = files[url.split("/resolve/v1/")[1]]
        return data[start : start + min(7, length)], str(len(data))

    monkeypatch.setattr(download, "_get", get)
    source = {"repo": "demo/qa", "revision": "v1", "path": ""}
    info = dict(source, glob="*.jsonl*", format="jsonl", extractor="qa")
    assert list(download._texts(info, 42)) == ["问题：甲\n\n解答：乙", "问题：丙\n\n解答：丁"]
    assert info["shards"] == ["file.jsonl", "dir/sub/nested.jsonl.gz"]
    assert info["rejected"] == {"invalid_qa": 1}
    assert (
        next(download._shards(dict(source, glob="*.jsonl*"), 0))["path"]
        == "dir/sub/nested.jsonl.gz"
    )
    book = dict(source, path="book.json", extractor="text", text_field="text")
    assert list(download._texts(book, 42)) == ["book"]
    assert list(download._texts(dict(source, path="book.json"), 42)) == ["wrong"]
    math = dict(source, path="math.json.gz", extractor="problem_solution")
    assert list(download._texts(math, 42)) == ["one\ntwo"]


def test_shards_shuffle_across_pages_in_canonical_order(monkeypatch):
    root = "https://huggingface.co/api/datasets/demo/books/tree/main/data"
    paths = [f"data/{i}.parquet" for i in range(6)]
    pages = {
        root + "?limit=1000": (paths[:2], f'<{root}?cursor=2>; rel="next"'),
        root + "?cursor=2": (paths[2:4], f'<{root}?cursor=3>; rel="next"'),
        root + "?cursor=3": (paths[4:], ""),
    }

    def get(url):
        items, link = pages[url]
        return json.dumps([{"path": path} for path in items]).encode(), link

    monkeypatch.setattr(download, "_get", get)
    source = {"repo": "demo/books", "path": "data"}

    def order(seed):
        return [item["path"] for item in download._shards(source, seed)]

    first = order(1042)
    assert sorted(first) == paths
    assert first[0] == paths[3] and order(3026)[0] == paths[2]
    assert order(2026)[0] == paths[4]
    for items, _ in pages.values():
        items.reverse()
    assert order(1042) == first


def test_cosmopedia_parquet_reads_only_text(monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    stream = arrow.BufferOutputStream()
    parquet.write_table(arrow.table({"prompt": ["ignore me"], "text": ["only body"]}), stream)
    data = stream.getvalue().to_pybytes()

    def get(url, start=0, length=0):
        assert url.endswith("/resolve/main/cosmopedia-v2/book.parquet")
        return data[start : start + length], str(len(data))

    monkeypatch.setattr(download, "_get", get)
    source = {
        "repo": "demo/books",
        "path": "cosmopedia-v2/book.parquet",
        "format": "parquet",
        "text_field": "text",
    }
    assert list(download._texts(source, 42)) == ["only body"]


def test_qa_extraction_and_rejection():
    extract = download.format_qa_record
    assert (
        extract({"instruction": " 算 ", "input": "1+1", "output": "2"})
        == "问题：算\n1+1\n\n解答：2"
    )
    assert extract({"question": "A", "answer": "B"}) == "问题：A\n\n解答：B"
    turns = [
        {"role": role, "content": text}
        for role, text in (
            ("system", "ignore"),
            ("user", "A"),
            ("assistant", "B"),
            ("user", "C"),
            ("assistant", "D"),
        )
    ]
    assert extract({"messages": turns}) == "问题：A\n\n解答：B\n\n问题：C\n\n解答：D"
    assert (
        extract({"conversations": [{"from": "human", "value": "A"}, {"from": "gpt", "value": "B"}]})
        == "问题：A\n\n解答：B"
    )
    for invalid in (
        {"instruction": "A", "input": {}, "output": "B"},
        {"instruction": "A", "output": [1]},
        {"question": "  ", "answer": "B"},
        {"question": "A", "answer": ""},
        {"question": "A", "answer": "<|im_start|>"},
        {"messages": turns[:-1]},
        {"messages": turns[2:]},
        {"messages": [turns[1], turns[3]]},
        {"messages": [turns[1], {"role": "tool", "content": "B"}]},
        {"messages": [turns[1], {"role": "assistant", "content": {}}]},
    ):
        assert extract(invalid) is None


def test_special_tokens_all_layers_and_minimum(tmp_path, tokenizer):
    assert clean_document("學習", "qa") == (None, "too_short")
    assert clean_document("學習", "qa", min_chars=2) == ("学习", "ok")
    assert clean_document("word", "en", min_chars=5) == (None, "too_short")
    for invalid in (0, False, -1, 1.5):
        with pytest.raises(ValueError):
            clean_document("word", "en", min_chars=invalid)
    for token in SPECIAL_TOKENS:
        assert contains_special_token(token)
        for text in (token, token.replace("<", "&lt;"), token[:2] + "\x00" + token[2:]):
            assert clean_document(text, "qa", reject_special_tokens=True) == (None, "special_token")
    source = tmp_path / "docs.jsonl"
    write_docs(source, ["text<|im_start|>test"])
    for encoder, paths in (
        (pack.pack_jsonl_to_bin, source),
        (pack.pack_jsonl_files_to_bin, [source]),
    ):
        output = tmp_path / "data.bin"
        assert encoder(paths, tokenizer, output)["docs"] == 1
        digest = sha256_file(output)
        with pytest.raises(ValueError, match="special_token"):
            encoder(paths, tokenizer, output, forbid_all_special_tokens=True)
        assert sha256_file(output) == digest


def test_seen_binary_integrity(tmp_path):
    path = tmp_path / "seen_fps.bin"
    records = {short("first"), short("第二篇")}
    meta = write_seen(path, records)
    assert path.read_bytes() == b"".join(sorted(records)) and path.stat().st_size == 32
    assert meta == {"count": 2, "record_bytes": 16, "sha256": sha256_file(path)}
    assert load_seen([path]) == records
    with pytest.raises(ValueError):
        write_seen(path, {b"short"})
    assert load_seen([path]) == records
    for corrupt, match in ((b"bad", "16"), (bytes(16), "count"), (bytes(32), "SHA-256")):
        path.write_bytes(corrupt)
        with pytest.raises(ValueError, match=match):
            load_seen([path])


def recipe(stage, size, ratios, cap=0):
    return {
        "stage": stage,
        "seed": 42,
        "shuffle_buffer_size": 1,
        "target_total_mb": size / 1_000_000,
        "diag_val_ratio": 0.01 if cap else 0,
        "diag_val_max_mb": cap / 1_000_000,
        "categories": {
            name: {
                "kind": "en",
                "min_chars": 1,
                "ratio": ratio,
                "sources": [{"repo": name, "path": "data"}],
            }
            for name, ratio in ratios.items()
        },
    }


@pytest.fixture
def pipeline(tmp_path, monkeypatch, tokenizer):
    remote, calls = {}, []
    exclusion = tmp_path / "val.jsonl"
    write_docs(exclusion, ["excluded"])

    def texts(info, seed):
        calls.append(info["repo"])
        yield from remote[info["repo"]]

    monkeypatch.setattr(download, "_texts", texts)

    def run(config, *extra, default_exclusion=False):
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        output = tmp_path / f"stage{config['stage']}"
        options = [] if default_exclusion else ["--exclude-jsonl", str(exclusion)]
        return prep.main(
            [
                "--config",
                str(path),
                "--output-dir",
                str(output),
                "--tokenizer",
                str(tokenizer),
                "--batch-size",
                "2",
                *options,
                *extra,
            ]
        )

    return run, remote, calls


def test_recipe_errors_and_frozen_guards(tmp_path):
    path = tmp_path / "bad.yaml"
    config = recipe(1, 120, {"alpha": 1})
    for override in (
        {"target_total_mb": 0},
        {"diag_val_ratio": 0.1},
        {"unknown": 1},
        {"diag_val_max_mb": 1},
        {"stage": True},
        {"seed": -1},
    ):
        path.write_text(yaml.safe_dump(config | override))
        with pytest.raises(ValueError):
            prep.load_v2_recipe(path)
    for field in (
        {"ratio": 0.9},
        {"min_chars": True},
        {"kind": "invalid"},
        {"fallback_category": "alpha"},
        {"fallback_category": "unknown"},
        {"sources": [{"repo": "test", "path": "", "extractor": "unknown"}]},
    ):
        path.write_text(
            yaml.safe_dump(
                config | {"categories": {"alpha": config["categories"]["alpha"] | field}}
            )
        )
        with pytest.raises(ValueError):
            prep.load_v2_recipe(path)
    for frozen in ("data/clean", "data/tokens", "outputs/tokenizer", "data/eval"):
        alias = tmp_path / Path(frozen).name
        alias.symlink_to(ROOT / frozen, target_is_directory=True)
        with pytest.raises(ValueError, match="冻结"):
            prep._check_directories(alias / "nested")


def test_real_eval_and_cheap_filters_first(pipeline, tmp_path, monkeypatch):
    run, remote, _ = pipeline
    question = next(iter_jsonl(ROOT / "data/eval/choices_v1.jsonl"))[1]["question_raw"]
    clean = "ordinary document about flowers"
    remote["books"] = [
        "<think>",
        "&lt;|im_start|&gt;",
        " excluded ",
        question,
        clean,
        clean,
        "next",
    ]
    checked = []
    check = EvalContaminationIndex.check_text

    def spy(index, text):
        checked.append(text)
        return check(index, text)

    monkeypatch.setattr(EvalContaminationIndex, "check_text", spy)
    report = run(recipe(1, len(clean) + 4, {"books": 1}))
    assert checked == [question, clean, "next", clean, "next"]
    assert report["eval_total_items"] == 1160 and report["eval_indexed_items"] == 1106
    assert report["eval_indexed_by_method"] == {"13-gram": 983, "short": 123}
    assert report["eval_exempt_items"] == 54
    assert report["eval_exempt_by_suite"]["arithmetic_v1"] == {"count": 40, "reason": "arithmetic"}
    assert report["eval_contamination_hits_by_suite"]["ceval"] == 1
    assert report["categories"]["books"]["rejected"] == {
        "special_token": 2,
        "val_overlap": 1,
        "duplicate": 1,
        "eval_contamination": 1,
    }
    assert report["splits"]["train"]["eval_hits"] == 0
    assert load_seen([tmp_path / "stage1/seen_fps.bin"]) == {short(clean), short("next")}


def test_invalid_manifest_and_second_scan_block_publication(pipeline, tmp_path, monkeypatch):
    run, remote, calls = pipeline
    remote["books"] = ["valid"]
    config = recipe(1, 5, {"books": 1})
    copied = shutil.copytree(ROOT / "data/eval", tmp_path / "eval")
    with (copied / "choices_v1.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        run(config, "--eval-dir", str(copied))
    assert not calls
    scans = iter([[], ["unexpected hit"]])
    monkeypatch.setattr(EvalContaminationIndex, "check_text", lambda index, text: next(scans))
    with pytest.raises(ValueError, match="二次污染"):
        run(config)
    output = tmp_path / "stage1"
    assert json.loads((output / "stage_audit.json").read_text())["status"] == "failed"
    assert not (output / "train.bin").exists() and not (output / "seen_fps.bin").exists()


def test_probe_and_eval_required_unless_explicit(pipeline, tmp_path, monkeypatch):
    run, remote, calls = pipeline
    remote["books"] = ["valid"]
    config = recipe(1, 5, {"books": 1})
    missing = ("--eval-dir", str(tmp_path / "missing"))
    assert run(config, *missing, "--probe-only")["probes"]["books"][0]["status"] == "ok"
    assert not (tmp_path / "stage1").exists()
    with pytest.raises((FileNotFoundError, ValueError)):
        run(config, *missing)
    assert calls == ["books"]
    monkeypatch.chdir(tmp_path)
    write_docs(tmp_path / "data/clean/val.jsonl", [f"frozen {number}" for number in range(525)])
    report = run(config, *missing, "--no-eval-filter", default_exclusion=True)
    assert report["excluded_docs"] == 525 and not report["eval_filter_enabled"]
    assert report["splits"]["train"]["eval_hits"] is None


def test_reuse_top_up_by_category_and_resume(pipeline, tmp_path, monkeypatch):
    run, remote, calls = pipeline
    reuse = tmp_path / "m6"
    surplus = [f"{number}&amp;" for number in range(8)]
    write_docs(reuse / "large.jsonl", surplus)
    write_docs(reuse / "small.jsonl", ["kept01", "excluded", "<think>"])
    remote.update(small=["kept01", "more02"], missing=["kept01", "more03", "more04"])
    cleaned = []

    def spy(raw, *args, **kwargs):
        cleaned.append(raw)
        return clean_document(raw, *args, **kwargs)

    monkeypatch.setattr(prep, "clean_document", spy)
    config = recipe(1, 36, dict.fromkeys(("large", "small", "missing"), 1 / 3))
    config["shuffle_buffer_size"] = 10
    flags = ("--reuse-clean-dir", str(reuse), "--no-eval-filter")
    report = run(config, *flags)
    assert calls == ["small", "missing"]
    assert not set(cleaned).intersection(surplus + ["excluded", "<think>"])
    stats = report["categories"]
    assert stats["large"]["reused"] == {"docs": 2, "bytes": 12}
    assert stats["small"]["reused"]["bytes"] == stats["small"]["supplemented"]["bytes"] == 6
    assert stats["missing"]["supplemented"]["bytes"] == 12
    assert report["splits"]["train"]["utf8_bytes"] == 36
    large = tmp_path / "stage1/work/clean/large.jsonl"
    selected = read_docs(large)
    assert len(selected) == 2 and set(selected) <= set(surplus)
    assert run(config, *flags)["seen_fps"] == report["seen_fps"] and read_docs(large) == selected
    calls.clear()
    assert run(config, *flags, "--resume")["splits"] == report["splits"] and not calls
    large.write_text("{}\n")
    with pytest.raises(ValueError, match="SHA-256"):
        run(config, *flags, "--resume")


def test_fallback_transfers_and_uncovered_shortfall(pipeline, tmp_path):
    run, remote, _ = pipeline
    config = recipe(1, 20, {"education": 0.5, "qa": 0.5})
    remote.update(education=["abcde", "fghij", "klmno"], qa=["12345"])
    config["categories"]["qa"]["fallback_category"] = "education"
    report = run(config, "--no-eval-filter")
    assert report["fallback_transfers"] == [{"from": "qa", "to": "education", "bytes": 5}]
    assert report["categories"]["education"]["train"]["bytes"] == 15
    assert report["splits"]["train"]["utf8_bytes"] == 20
    remote["education"] = []
    with pytest.raises(RuntimeError, match="缺口"):
        run(config, "--no-eval-filter")
    audit = json.loads((tmp_path / "stage1/stage_audit.json").read_text())
    assert audit["status"] == "failed" and audit["categories"]["education"]["shortfall_bytes"] == 15


def split_documents():
    buckets = {"train": [], "val": []}
    for number in range(4000):
        text = f"ordinary corpus {number:04d}"
        buckets[assign_split(fingerprint(text), val_ratio=0.01)].append(text)
    return buckets["train"], buckets["val"]


@pytest.mark.parametrize("workers", ["0", "-1"])
def test_prepare_v2_rejects_invalid_workers(pipeline, workers):
    run, _, calls = pipeline
    with pytest.raises(ValueError, match="workers"):
        run(recipe(1, 10, {"books": 1}), "--workers", workers)
    assert not calls


class FailingIndex(EvalContaminationIndex):
    def check_text(self, text):
        raise ValueError(f"扫描失败 {text}")


def test_workers_report_buffered_error_before_stream_error(pipeline, monkeypatch):
    run, remote, _ = pipeline

    def broken_stream():
        yield "first"
        raise OSError("后续读取失败")

    monkeypatch.setattr(EvalContaminationIndex, "from_eval_dir", lambda path: FailingIndex())
    remote["books"] = broken_stream()
    with pytest.raises(ValueError, match="扫描失败 first"):
        run(recipe(1, 100, {"books": 1}), "--workers", "2")


class RecordingIndex(EvalContaminationIndex):
    """spawn 启动的子进程也能记录真实扫描调用。"""

    def check_text(self, text):
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps([os.getpid(), text]) + "\n")
        return super().check_text(text)


def test_workers_scan_only_unique_survivors(pipeline, tmp_path, monkeypatch):
    run, remote, _ = pipeline
    index = RecordingIndex.from_eval_dir(ROOT / "data/eval")
    index.log = tmp_path / "scans.jsonl"
    monkeypatch.setattr(EvalContaminationIndex, "from_eval_dir", lambda path: index)
    write_seen(tmp_path / "stage1/seen_fps.bin", {short("previous")})
    question = next(iter_jsonl(ROOT / "data/eval/choices_v1.jsonl"))[1]["question_raw"]
    first, clean = "first", "clean"
    last = " ".join(f"word{n}" for n in range(100))
    remote["alpha"] = [first]
    remote["books"] = [
        first,
        "previous",
        " excluded ",
        "<think>",
        question,
        question,
        f" {clean} ",
        clean,
        last,
    ]
    config = recipe(2, 500, {"alpha": 0.01, "books": 0.99})
    report = run(config, "--workers", "2")
    stats = report["categories"]["books"]
    assert stats["rejected"] == {
        "duplicate": 2,
        "previous_stage": 1,
        "val_overlap": 1,
        "special_token": 1,
        "eval_contamination": 2,
    }
    assert stats["eval_contamination_hits_by_suite"] == {"ceval": 2}
    scans = [json.loads(line) for line in index.log.read_text().splitlines()]
    assert all(pid != os.getpid() for pid, _ in scans)
    # 接纳的正文各采集、打包一次，污染正文只扫一次，廉价拒绝不增加调用。
    assert Counter(text for _, text in scans) == {first: 2, clean: 2, last: 2, question: 1}


def test_prepare_v2_workers_matches_single_process(pipeline, tmp_path):
    run, remote, calls = pipeline
    train, val = split_documents()
    question = next(iter_jsonl(ROOT / "data/eval/choices_v1.jsonl"))[1]["question_raw"]
    size = len(train[0])
    n = 4 * prep.WORKER_BATCH_SIZE + 1
    large, small = train[:n], train[n : 2 * n + 1]
    config = recipe(1, 2 * (n * size + 1), {"large": 0.5, "small": 0.5}, cap=2 * size)
    reuse = tmp_path / "m6"
    # large 剩 1 字节，放不下的整篇仍应能被 small 收录。
    write_docs(reuse / "large.jsonl", [*large, val[0], small[1]])
    write_docs(reuse / "small.jsonl", small[:1])

    def supplement():
        yield from [
            large[0],
            small[0],
            question,
            question,
            val[1],
            val[2],
            f" {small[1]} ",
            small[1],
        ]
        yield from small[2:]
        pytest.fail("达标后不应再拉取远程正文")

    def collect(workers):
        calls.clear()
        remote["small"] = supplement()
        run(config, "--reuse-clean-dir", str(reuse), "--workers", str(workers))
        assert calls == ["small"]
        output = tmp_path / "stage1"
        audit = json.loads((output / "stage_audit.json").read_text())
        stats = audit["categories"]
        assert stats["large"]["whole_document_gap_bytes"] == 1
        assert stats["large"]["boundary_skips"] == 1
        assert stats["small"]["reused"]["docs"] == 1
        assert stats["small"]["supplemented"]["docs"] == n + 2
        assert stats["small"]["rejected"] == {"duplicate": 3, "eval_contamination": 2}
        assert audit["eval_contamination_hits_by_suite"]["ceval"] == 2
        assert read_docs(output / "work/clean/small.jsonl") == small
        assert load_seen([output / "seen_fps.bin"]) == {short(t) for t in large + small + val[:3]}
        artifacts = {
            name: (output / name).read_bytes()
            for name in ("train.bin", "val_diag.bin", "seen_fps.bin", "stage_audit.json")
        }
        shards = {p.relative_to(output): p.read_bytes() for p in output.rglob("*.jsonl")}
        output.rename(tmp_path / f"workers-{workers}")
        return artifacts, shards

    assert collect(1) == collect(2)


def test_three_stages_stratified_diag_no_leaks(pipeline, tmp_path):
    run, remote, _ = pipeline
    train, val = split_documents()
    size = len(train[0])
    remote["books"] = train[:1]
    run(recipe(1, size, {"books": 1}))
    prior, train = train[:1], train[1:]
    all_paths = [tmp_path / "stage1/seen_fps.bin"]
    for stage in (2, 3):
        output = tmp_path / f"stage{stage}"
        candidates, val = val[:7], val[7:]
        accepted, train = train[:3], train[3:]
        remote["alpha"] = prior + candidates[:4] + accepted[:2]
        remote["beta"] = candidates[:1] + candidates[4:] + accepted[2:]
        report = run(recipe(stage, 3 * size, {"alpha": 2 / 3, "beta": 1 / 3}, cap=3 * size))
        assert report["categories"]["alpha"]["rejected"]["previous_stage"] == len(prior)
        assert report["categories"]["beta"]["rejected"]["duplicate"] == 1
        chosen = (
            sorted(candidates[:4], key=fingerprint)[:2]
            + sorted(candidates[4:], key=fingerprint)[:1]
        )
        assert read_docs(output / "val_diag.jsonl") == chosen
        training = [
            text
            for name in ("alpha", "beta")
            for text in read_docs(output / f"work/clean/{name}.jsonl")
        ]
        assert training == accepted and set(training).isdisjoint(candidates)
        for split in ("train", "val_diag"):
            meta = report["splits"][split]
            assert meta["utf8_bytes"] == 3 * size and meta["eval_checked_docs"] == 3
            assert meta["verification"] == {"passed": True, "checked": 3}
            assert meta["bin_sha256"] == sha256_file(output / f"{split}.bin")
            assert (
                json.loads((output / f"{split}.meta.json").read_text())["bin_sha256"]
                == meta["bin_sha256"]
            )
        current = output / "seen_fps.bin"
        assert load_seen([current]) == {short(text) for text in accepted + candidates}
        all_paths.append(current)
        prior += accepted + candidates
        assert len(load_seen(all_paths)) == len(prior)
