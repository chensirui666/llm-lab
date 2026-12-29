import io
import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_lab.eval import (
    CHECKERS,
    EVAL_FILES,
    FORMAT_V1_REFERENCE_EXAMPLES,
    EvalContaminationIndex,
    build_arithmetic_v1_items,
    build_format_v1_items,
    build_manifest,
    extract_final_number,
    extract_record_text,
    is_math_equivalent,
    load_jsonl,
    parse_numeric_value,
    scan_jsonl_files,
    select_quick_subset,
    sha256_file,
    verify_eval_manifest,
    verify_format_item,
    verify_math_item,
    write_jsonl_atomic,
)

ROOT = Path(__file__).resolve().parents[1]
CHINESE = "请问图书馆的管理员每天几点钟开始工作"
ENGLISH = "which of these animals can live in the coldest parts of the ocean during winter"
SHORT = "春天适合栽种哪些花"


def _run(directory, script, *args):
    result = subprocess.run(
        [sys.executable, ROOT / "scripts" / script, *args], cwd=directory,
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_lazy_exports():
    subprocess.run(
        [sys.executable, "-c", """
import sys
import llm_lab.eval as evaluation
assert 'llm_lab.eval.math_rules' not in sys.modules
for name in evaluation.__all__:
    assert getattr(evaluation, name) is not None
    assert 'torch' not in sys.modules
"""], cwd=ROOT / "src", check=True,
    )


@pytest.fixture
def paper(tmp_path):
    directory = tmp_path / "eval"
    for filename, suite, question in zip(EVAL_FILES, ("ceval", "format_v1", "cmath"),
                                         (CHINESE, SHORT, ENGLISH), strict=True):
        rows = [{"id": f"{suite}_{number}", "suite": suite, "prompt": question} for number in (1, 2)]
        assert write_jsonl_atomic(directory / filename, rows) == sha256_file(directory / filename)
    manifest = build_manifest(directory, {"seed": 42})
    assert verify_eval_manifest(directory) == manifest
    return directory


def test_manifest_locks_bytes_and_counts(paper):
    path = paper / EVAL_FILES[0]
    original = path.read_bytes()
    path.write_bytes(original.replace(b"_1", b"_3", 1))
    with pytest.raises(ValueError, match="SHA-256"):
        verify_eval_manifest(paper)
    verify_eval_manifest(paper, EVAL_FILES[1:])
    path.write_bytes(original)
    manifest_path = paper / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][path.name]["count"] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="行数"):
        verify_eval_manifest(paper)
    path.unlink()
    with pytest.raises(ValueError):
        verify_eval_manifest(paper)
    manifest_path.unlink()
    with pytest.raises(ValueError):
        verify_eval_manifest(paper)


def test_frozen_eval_manifest():
    directory = ROOT / "data/eval"
    if not (directory / "manifest.json").exists():
        pytest.skip("本地缺少 data/eval/manifest.json")
    manifest = verify_eval_manifest(directory)
    counts = [manifest["files"][name]["count"] for name in EVAL_FILES]
    assert sum(counts) == 1160
    assert counts == [1000, 80, 80]


def test_write_jsonl_atomic_permissions(tmp_path):
    path = tmp_path / "new.jsonl"
    write_jsonl_atomic(path, [{"ok": True}])
    assert path.stat().st_mode & 0o644 == 0o644


def test_atomic_failure_preserves_existing_file(paper):
    path = paper / EVAL_FILES[0]
    with pytest.raises(ValueError):
        write_jsonl_atomic(path, [{"ok": True}, {"not_json": float("nan")}])
    verify_eval_manifest(paper)


def test_quick_subset():
    rows = [{"id": number, "suite": number % 5} for number in range(300)]
    sample = select_quick_subset(rows, 100, "suite")
    assert sample == select_quick_subset(rows, 100, "suite", 42)
    assert sample != select_quick_subset(rows, 100, "suite", 43)
    assert Counter(row["suite"] for row in sample) == dict.fromkeys(range(5), 20)
    assert len({row["id"] for row in sample}) == 100
    assert select_quick_subset(rows, 0, "suite") == []
    assert len(select_quick_subset(rows + [{"suite": 6}], 400, "suite")) == 301


@pytest.mark.parametrize(("kind", "params", "good", "bad"), [
    ("json_object", {}, ' {"甲":1} ', ['[1]', '```json\n{}\n```', '答：{}', '{}说明']),
    ("json_object", {"allow_code_fence": True}, '```json\n{}\n```', ['```\n[]\n```']),
    ("json_keys", {"required_keys": ["甲"]}, '{"甲":1,"乙":2}', ['{"乙":{"甲":1}}']),
    ("json_keys", {"required_keys": ["甲"], "exact": True}, '{"甲":0}', ['{"甲":0,"乙":1}']),
    ("kv_lines", {"keys": ["甲", "乙"]}, '甲：鱼\n\n乙: 鸟', ['乙：鸟\n甲：鱼', '甲：鱼\n乙: ']),
    ("numbered_list_count", {"count": 3}, '1. 山\n2、河\n3)海', ['1.山\n3.河\n2.海', '1.山\n2.河\n3.海\n完']),
    ("numbered_list_count", {"count": 1, "strict_lines": False}, '清单\n1. 茶', ['清单\n2. 茶']),
    ("bullet_list_count", {"count": 3}, '- 茶\n* 酒\n• 水', ['-茶\n- 酒\n- 水', '- 茶\n- 酒\n- ']),
    ("paragraph_count", {"count": 2}, '甲\n乙\n \n丙', ['甲\n乙', '甲\n\n乙\n\n丙']),
    ("sentence_count", {"count": 2}, '下雨了！？走吧!', ['甲，乙', '甲？乙！丙。']),
    ("sentence_count", {"min_count": 2, "max_count": 3}, '甲。乙？丙!', ['甲', '甲。乙。丙。丁']),
    ("max_chars", {"limit": 2}, ' 春天 ', ['春 天']),
    ("max_chars", {"limit": 2, "exclude_whitespace": True}, '春 天', ['春天啊']),
    ("min_chars", {"limit": 2}, '春天', [' 春 ']),
    ("char_range", {"min_chars": 2, "max_chars": 3}, '春天到', ['春', '春天到了']),
    ("starts_with", {"prefix": "早"}, ' 早安', ['说早安']),
    ("ends_with", {"suffix": "安"}, '早安 ', ['早安。']),
    ("must_contain", {"keywords": ["书", "花"]}, '花与书', ['只有花']),
    ("must_contain", {"keywords": ["雨"], "min_count": 2}, '雨后又下雨', ['雨后']),
    ("forbid_words", {"words": ["风", "雨"]}, '天晴', ['起风', '下雨']),
    ("forbid_chars", {"chars": [",", "，"]}, '你好。', ['你,好', '你，好']),
    ("exact_choice", {"choices": ["是", "否"]}, ' 是 ', ['是。', '是的', '是否']),
    ("exact_choice", {"choices": ["是"], "allow_punctuation": True}, '是。', ['是！！']),
    ("single_line", {}, '今天很好', ['今天\n很好', '好\n']),
])
def test_format_rules(kind, params, good, bad):
    item = {"checks": [{"type": kind, **params}]}
    assert verify_format_item(good, item) == {
        "passed": True, "checks_total": 1, "checks_passed": 1,
        "details": [{"type": kind, "passed": True}],
    }
    for response in [*bad, "  "]:
        assert not verify_format_item(response, item)["passed"], response


def test_format_paper():
    items = build_format_v1_items()
    assert [row["id"] for row in items] == [f"fmt_{number:04d}" for number in range(1, 81)]
    assert len({row["prompt"] for row in items}) == len(FORMAT_V1_REFERENCE_EXAMPLES) == 80
    assert Counter(row["category"] for row in items) == {
        "structured": 16, "list_count": 16, "length": 12, "anchor": 12, "keyword": 12, "exact_combo": 12,
    }
    assert {rule["type"] for row in items for rule in row["checks"]} == set(CHECKERS)
    for row in items:
        assert set(row) == {"id", "suite", "category", "lang", "prompt", "checks", "source"}
        result = verify_format_item(FORMAT_V1_REFERENCE_EXAMPLES[row["id"]], row)
        assert result["passed"], (row, result)
    combo = {"checks": [{"type": "single_line"}, {"type": "max_chars", "limit": 1}]}
    result = verify_format_item("过长", combo)
    assert not result["passed"] and result["checks_passed"] == 1


@pytest.mark.parametrize(("text", "raw", "expected"), [
    (r"\boxed{1} \boxed{-3/4} \boxed{错} 答案：9", "-3/4", -0.75),
    ("答案：11，最终答案是：-1,234.5。后验：2=2", "-1,234.5", -1234.5),
    ("结果为 3 / 4", None, None), ("答：25%", "25%", 25),
    ("132 / 6 = ?", None, None), ("132/6 = ?", None, None), ("132/6 = 22", "22", 22),
    ("答案：14.", "14", 14.0), ("14.\n完毕。", "14", 14.0), ("14.5", "14.5", 14.5),
    ("  14、 正文\n完毕。", None, None), ("14) 共有 8 个", "8", 8),
    ("2=2，3+4=7，共做了2题", "7", 7), ("计算 4\n取 5 或 -6。\n", "-6", -6),
    ("可能 2 或 3\n完毕。", "3", 3), ("无解", None, None), ("答案：1/0", None, None),
])
def test_final_number(text, raw, expected):
    assert extract_final_number(text) == (raw, expected)


def test_math_not_any_match():
    for invalid in ["1/0", "2,34", "3/4/5", "NaN", "12元", "", "1.2.3"]:
        assert parse_numeric_value(invalid) is None
    assert is_math_equivalent(3.0000005, 3) and not is_math_equivalent(3.000002, 3)
    assert not is_math_equivalent(None, 0)
    item = {"answer": "42", "answer_value": 42.0}
    for response in [
        "中间值42，答案：41", "答案：42，结果是43", "42\n43", "42%", "42=43", "猜42，最终答案：1/0",
        "6×7=42\n答案：1,23", "答案：42e3", "答案：42 + 1", "答案：42，最终答案：3/4/5",
    ]:
        assert not verify_math_item(response, item)["passed"], response
    assert not verify_math_item("结果为84/2", item)["passed"]
    assert verify_math_item("42％", {"answer": "42%"})["passed"]
    assert not verify_math_item("0.42", {"answer": "42%"})["passed"]


@pytest.mark.parametrize(("response", "question", "answer", "passed"), [
    ("132 / 6 = ? 请直接写出计算结果，并在最后一行写“答案：数字”。", "132 / 6", "22", False),
    ("132/6 = ?", "132 / 6", "22", False),
    ("答案：132/6", "132 / 6", "22", False),
    ("132.0/6", "", "22", False),
    ("22/1", "", "22.0", False),
    ("3/4", "3 / 4", "0.75", False),
    ("3/4", "", "0.75", True),
    ("6/8", "", "0.75", False),
    ("6/8", "", "3/4", True),
    ("1. 数字是怎么来的？\n14. 数字是怎么来的？", "", "14", False),
    ("数字是糖水中糖的含量，糖的含量是15000克。", "", "15000", True),
])
def test_math_final_answer(response, question, answer, passed):
    item = {"question_raw": question, "answer": answer}
    assert verify_math_item(response, item)["passed"] is passed


def test_arithmetic_paper():
    items = build_arithmetic_v1_items()
    assert items == build_arithmetic_v1_items(42) != build_arithmetic_v1_items(43)
    assert [row["id"] for row in items] == [f"arith_{number:04d}" for number in range(1, 41)]
    assert Counter(row["subtask"] for row in items) == {"add_sub": 14, "mul_div": 14, "two_step": 12}
    assert len({row["question_raw"] for row in items}) == 40
    assert sum("/" in row["question_raw"] for row in items if row["subtask"] == "mul_div") == 7
    for row in items:
        result = eval(row["question_raw"], {"__builtins__": {}})
        assert result == int(row["answer"]) == row["answer_value"] >= 0
        assert verify_math_item(f"答案：{row['answer']}", row)["passed"]


def test_grams_and_short_guard():
    index = EvalContaminationIndex.from_items([
        {"id": "zh", "question_raw": CHINESE, "prompt": "不应索引这句话作为题目内容"},
        {"id": "en", "prompt": ENGLISH}, {"id": "short", "prompt": f"问题：{SHORT}\n答案："},
        {"id": "tiny", "prompt": "今天几号"}, {"id": "calc", "prompt": "12345 + 67890"},
        {"id": "short_en", "prompt": "What is a comet?"},
    ])
    assert index.check_text("，".join(CHINESE[1:14])) == ["zh"]
    assert not index.check_text(CHINESE[1:13])
    assert index.check_text("請問圖書館的管\u200b理員每天幾點鐘開始工作") == ["zh"]
    words = ENGLISH.split()
    assert index.check_text("! ".join(words[1:14]).upper()) == ["en"]
    assert not index.check_text(" ".join(words[1:13]))
    assert index.is_contaminated("请教：春天 适合，栽种哪些花？") == (True, ["short"])
    assert index.check_text("Ｗhat is a COMET?") == ["short_en"]
    for text in ["今天几号", "春天适合栽种哪些树", "12345+67890", "不应索引这句话作为题目内容"]:
        assert index.is_contaminated(text) == (False, [])
    assert extract_record_text({"conversations": [{"value": "你好"}, {"value": "好"}]}) == "你好\n好"
    assert extract_record_text({"instruction": "写", "input": "诗", "output": "好"}) == "写\n诗\n好"


def test_scan_and_cli(tmp_path, paper):
    train, sft = tmp_path / "train.jsonl", tmp_path / "sft.jsonl"
    write_jsonl_atomic(train, [{"text": CHINESE + SHORT}, {"text": "日出"}])
    clean = {"messages": [{"role": "assistant", "content": "请进"}]}
    write_jsonl_atomic(sft, [{"messages": [{"role": "user", "content": ENGLISH}]}, clean])
    index = EvalContaminationIndex.from_eval_dir(paper)
    report = scan_jsonl_files([train, sft], index, max_examples=1)
    assert len(report["examples"]) == 1 and len(report["examples"][0]["item_ids"]) == 4
    assert report["total"] == 4 and report["hits"] == 2 and report["hit_rate"] == 0.5
    assert report["files"][str(sft)]["hit_rate"] == 0.5
    assert all(stats["hits"] == 1 for stats in report["by_suite"].values())
    with pytest.raises(ValueError):
        scan_jsonl_files([train], index, tmp_path)
    output, cleaned = tmp_path / "report.json", tmp_path / "clean"
    stdout = _run(tmp_path, "check_eval_contamination.py", "--eval-dir", paper, "--input", train, sft,
                  "--out", output, "--write-clean-dir", cleaned, "--ngram-size", "13")
    assert "50.00%" in stdout and "cmath" in stdout
    assert json.loads(output.read_text()) == scan_jsonl_files([train, sft], index)
    assert load_jsonl(cleaned / train.name) == [{"text": "日出"}]
    assert load_jsonl(cleaned / sft.name) == [clean]


def _raw_sources(directory):
    import pyarrow as arrow
    from pyarrow import parquet

    directory.mkdir()
    with zipfile.ZipFile(directory / "ceval-exam.zip", "w") as archive:
        for subject in range(52):
            rows = [f"{seat},校内第{subject:02d}排第{seat}座应该放哪本书,甲,乙,丙,丁,B" for seat in range(8)]
            archive.writestr(f"val/course_{subject}_val.csv", "id,question,A,B,C,D,answer\n" + "\n".join(rows))
        archive.writestr("test/ignored_test.csv", "question,A,B,C,D,answer\n错题,甲,乙,丙,丁,A")
    write_jsonl_atomic(directory / "cmmlu.jsonl", [
        {"subject": f"subject_{subject}", "Question": f"第{subject}科第{seat}题选哪个？",
         "A": "甲", "B": "乙", "C": "丙", "D": "丁", "Answer": "D"}
        for subject in range(67) for seat in range(6)
    ])
    reading = [
        {"context": context, "question": "去哪？", "choice": list("甲乙丙丁"), "answer": "丙"}
        for number in range(102) for context in ([f"小李去{number}号楼。"], ["女：去哪？", f"男：{number}号楼。"])
    ]
    (directory / "c3.json").write_text(json.dumps(reading))
    science = [
        {"question": f"Which planet is number {number}?", "choices": {"text": list("abcd"), "label": list("1234")},
         "answerKey": "3"} for number in range(100)
    ]
    parquet.write_table(arrow.Table.from_pylist(science), directory / "arc_easy.parquet")
    write_jsonl_atomic(directory / "hellaswag.jsonl", [
        {"ctx": f"Actor {number} starts to", "endings": ["read", "swim", "eat", "write"],
         "label": "0", "activity_label": str(number % 10)} for number in range(120)
    ])
    write_jsonl_atomic(directory / "cmath.jsonl", [
        {"question": f"有{grade}袋，每袋{size}颗，共几颗？", "golden": str(grade * size) if size else "零颗",
         "grade": grade, "reasoning_step": 1} for grade in range(1, 7) for size in range(10)
    ])


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import build_eval_suite

    return build_eval_suite


@pytest.mark.parametrize(("suite", "subjects", "split"), [("ceval", 52, "val"), ("cmmlu", 67, "test")])
def test_modelscope_fallback(builder, monkeypatch, suite, subjects, split):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for subject in range(subjects):
            rows = [f"哪种物品的编号是{subject:02d}{seat},甲,乙,丙,丁,B" for seat in range(6)]
            archive.writestr(f"{split}/course_{subject}.csv", "Question,A,B,C,D,Answer\n" + "\n".join(rows))

    def download(url):
        if url == builder.BACKUPS[suite]:
            return data.getvalue()
        assert url == f"https://huggingface.co/api/datasets/{builder.SOURCES[suite].repo}/parquet"
        if suite == "ceval":
            raise OSError("429")
        return b'[]'

    monkeypatch.setattr(builder, "_download", download)
    items, origin = builder._candidates(suite, None, None)
    assert origin == builder.BACKUPS[suite]
    assert len(builder._sample(suite, items)) == 300
    assert all(item["gold"] == 1 for item in items)


def test_hf_parquet_selects_config_and_split(builder, monkeypatch, tmp_path):
    raw = tmp_path / "raw"
    _raw_sources(raw)
    responses = {
        "https://huggingface.co/api/datasets/allenai/ai2_arc/parquet": json.dumps({
            "ARC-Challenge": {"test": ["wrong-config"]},
            "ARC-Easy": {"train": ["wrong-split"], "test": ["test-shard"]},
        }).encode(),
        "test-shard": (raw / "arc_easy.parquet").read_bytes(),
    }
    monkeypatch.setattr(builder, "_download", responses.__getitem__)
    items, origin = builder._candidates("arc_easy", None, None)
    assert origin == "HF Parquet" and len(items) == 100
    assert all(item["gold"] == 2 for item in items)


def test_token_budget(builder):
    tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=range(len(text))))
    row = {"ctx": "a" * 384, "endings": ["a", "b", "c", "d" * 95], "label": "0"}
    assert builder._choice_item(row, "hellaswag", tokenizer) is not None
    row["endings"][-1] += "d"
    assert builder._choice_item(row, "hellaswag", tokenizer) is None
    row["endings"][-1] = "d"
    row["ctx"] += "a"
    assert builder._choice_item(row, "hellaswag", tokenizer) is None


def test_build_offline(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "data/eval"
    _raw_sources(raw)
    command = ("build_eval_suite.py", "--local-raw-dir", raw)
    _run(tmp_path, *command)
    overlap = load_jsonl(out / EVAL_FILES[0])[0]["question_raw"]
    validation = tmp_path / "data/clean/val.jsonl"
    write_jsonl_atomic(validation, [{"text": f"复习一下：{overlap}？"}])
    _run(tmp_path, *command)
    manifest = verify_eval_manifest(out)
    assert manifest["metadata"]["excluded_count"] == 1
    assert manifest["metadata"]["exclude_sha256"] == sha256_file(validation)
    choices, formats, maths = [load_jsonl(out / name) for name in EVAL_FILES]
    assert (len(choices), len(formats), len(maths)) == (1000, 80, 80)
    assert not EvalContaminationIndex.from_eval_dir(out).check_text(overlap)
    assert Counter(row["suite"] for row in choices) == {
        "ceval": 300, "cmmlu": 300, "c3": 200, "arc_easy": 100, "hellaswag": 100,
    }
    gold = {"ceval": 1, "cmmlu": 3, "c3": 2, "arc_easy": 2, "hellaswag": 0}
    assert all(len(row["choices"]) == 4 and row["gold"] == gold[row["suite"]] for row in choices)
    for suite, subjects, minimum in [("ceval", 52, 5), ("cmmlu", 67, 4)]:
        counts = Counter(row["subtask"] for row in choices if row["suite"] == suite)
        assert len(counts) == subjects and set(counts.values()) == {minimum, minimum + 1}
    assert Counter(row["subtask"] for row in choices if row["suite"] == "c3") == {"c3-d": 100, "c3-m": 100}
    assert Counter(row["grade"] for row in maths if row["suite"] == "cmath") == {
        1: 8, 2: 8, 3: 8, 4: 6, 5: 5, 6: 5,
    }
    assert len({row["id"] for row in choices + formats + maths}) == 1160
    readme = (out / "README.md").read_text()
    assert "非商业" in readme and readme.count("https://huggingface.co/datasets/") == 6
    _run(tmp_path, *command, "--exclude-jsonl", validation, "--out-dir", out)
    assert verify_eval_manifest(out) == manifest
