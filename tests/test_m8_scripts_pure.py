"""M8 入口使用真实考卷校验、分层抽样和报表，只替换模型与推理。"""

import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import llm_lab.eval as evaluation
from llm_lab.eval import choices

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_eval.py"
CHECKPOINT = ["--checkpoint", "outputs/tiny/best_model.pt"]
TASKS = ("bpb", "choices", "format", "math")


def test_import_parse_and_help_without_torch():
    result = subprocess.run(
        [sys.executable, "-S", "-c", """
import runpy
import sys

class BlockTorch:
    def find_spec(self, fullname, *args):
        if fullname == "torch":
            raise AssertionError("解析命令行时不应导入 torch")

sys.meta_path.insert(0, BlockTorch())
from scripts import run_eval
run_eval.parse_args(["--checkpoint", "unused.pt"])
sys.argv = ["scripts/run_eval.py", "--help"]
runpy.run_path(sys.argv[0], run_name="__main__")
"""],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    assert "--checkpoint" in result.stdout and "--tasks" in result.stdout


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    script = run_path(str(SCRIPT))
    return SimpleNamespace(parse_args=script["parse_args"], run_eval=script["run_eval"])


def test_defaults_and_overrides(cli):
    args = cli.parse_args([*CHECKPOINT, "--name", "tiny"])
    assert args.checkpoint == Path(CHECKPOINT[1])
    assert args.eval_dir == Path("data/eval") and args.val_bin == Path("data/tokens/val.bin")
    assert args.out == Path("outputs/eval/tiny")
    inferred = cli.parse_args(CHECKPOINT)
    assert "tiny" in inferred.name and inferred.out == Path("outputs/eval") / inferred.name
    assert args.mode == "base" and args.resume and not args.allow_unverified_eval
    assert not args.quick and args.batch_size == 16
    assert args.tasks == TASKS and args.seq_lens == (1024, 256)
    assert cli.parse_args([*CHECKPOINT, "--tasks", "all"]).tasks == TASKS
    chat = [*CHECKPOINT, "--mode", "chat", "--quick"]
    args = cli.parse_args([
        *chat, "--tasks", "math,choices", "format", "math", "--seq-lens", "512,256,128",
    ])
    assert args.tasks == ("math", "choices", "format")
    assert args.seq_lens == (512, 256, 128)
    assert args.quick and args.also_plain_choices
    assert not cli.parse_args([*chat, "--no-also-plain-choices"]).also_plain_choices


@pytest.mark.parametrize("flag,value", [
    ("--tasks", "choices,unknown"), ("--tasks", ""),
    ("--seq-lens", "256,0"), ("--seq-lens", "-1"), ("--seq-lens", "abc"),
    ("--batch-size", "0"), ("--batch-size", "-2"),
])
def test_invalid_arguments(cli, flag, value):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args([*CHECKPOINT, flag, value])
    assert exc.value.code == 2


@pytest.fixture
def exam(tmp_path, monkeypatch, cli):
    paper = tmp_path / "papers"
    out = tmp_path / "scores"
    for task, size in (("choices", 120), ("format", 30), ("math", 40)):
        rows = [
            {"id": f"{task}-{i}", "suite": f"s{i % 2}", "category": f"c{i % 3}"}
            for i in range(size)
        ]
        evaluation.write_jsonl_atomic(paper / f"{task}_v1.jsonl", rows)
    evaluation.build_manifest(paper, {"seed": 42})
    runtime = SimpleNamespace(summary=lambda: "cpu")
    detect = Mock(return_value=runtime)
    monkeypatch.setitem(sys.modules, "llm_lab.utils", SimpleNamespace(detect_runtime=detect))
    load = Mock(return_value=SimpleNamespace(
        source_kind="native_pt", architecture="ModernLLM", num_parameters=14_160_000,
        max_seq_len=1024, vocab_size=4096,
    ))
    bpb = Mock(return_value={"primary_val_loss": 5.0, "primary_val_bpb": 2.0})

    def score(loaded, items, env, *, mode, partial_path=None, **kwargs):
        assert loaded is load.return_value and env is runtime
        if partial_path is not None:
            assert not Path(partial_path).exists(), "评分前应清理旧进度"
        overall = {
            "acc_norm": 0.3 if mode == "chat" else 0.2,
            "prompt_strict_acc": 0.5, "accuracy": 0.4,
        }
        return {"rows": items, "summary": {"overall": overall}}

    scorers = {task: Mock(side_effect=score) for task in TASKS[1:]}
    monkeypatch.setitem(vars(evaluation), "load_eval_model", load)
    monkeypatch.setitem(vars(evaluation), "evaluate_bpb", bpb)
    for task, scorer in scorers.items():
        monkeypatch.setitem(vars(evaluation), f"evaluate_{task}", scorer)

    def run(*options):
        argv = [*CHECKPOINT, "--eval-dir", str(paper), "--out", str(out), *options]
        return cli.run_eval(cli.parse_args(argv))

    return SimpleNamespace(
        run=run, paper=paper, out=out, detect=detect, load=load, bpb=bpb, **scorers,
    )


def test_quick_chat_sampling_partials_and_reports(exam):
    partials = exam.out / "partials"
    partials.mkdir(parents=True)
    tasks = ("choices", "choices_plain", "format", "math")
    for task in tasks:
        (partials / f"{task}.json").write_text("old")
    report = exam.run("--mode", "chat", "--quick", "--no-resume", "--name", "tiny")
    assert report["manifest_verified"] and set(report["manifest_files"]) == set(evaluation.EVAL_FILES)
    assert exam.bpb.call_args.kwargs["eval_batches"] == 2
    assert [call.kwargs["mode"] for call in exam.choices.call_args_list] == ["chat", "base"]
    for task, count, key in (
        ("choices", 100, "suite"), ("format", 16, "category"), ("math", 16, "suite"),
    ):
        rows = evaluation.load_jsonl(exam.paper / f"{task}_v1.jsonl")
        expected = evaluation.select_quick_subset(rows, count, key, seed=42)
        assert len(report[task]["rows"]) == count
        assert report[task]["rows"] == expected
    assert report["choices_plain"]["rows"] == report["choices"]["rows"]
    calls = [*exam.choices.call_args_list, exam.format.call_args, exam.math.call_args]
    assert [c.kwargs["partial_path"] for c in calls] == [partials / f"{t}.json" for t in tasks]

    results, summary, markdown = [
        exam.out / name for name in ("results.json", "summary.json", "benchmark_row.md")
    ]
    for path in (results, summary, markdown):
        assert path.stat().st_mode & 0o777 == 0o644
    saved = json.loads(results.read_text())
    assert all(saved[task]["rows"] == report[task]["rows"] for task in tasks)
    assert json.loads(summary.read_text()) == evaluation.summarize_eval_report(saved)
    assert '"rows"' not in summary.read_text()
    text = markdown.read_text()
    assert evaluation.format_terminal_table(saved) in text
    (line,) = [line for line in text.splitlines() if line.startswith("| `tiny`")]
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    assert len(cells) == 10 and "14.16M" in cells[1]
    assert cells[4:9] == ["5.0000", "**2.0000**", "30.0%", "50.0%", "40.0% (算术)"]


def test_verify_selected_papers_before_loading_and_no_save(exam):
    with (exam.paper / "math_v1.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="SHA-256"):
        exam.run("--tasks", "math")
    exam.detect.assert_not_called()
    exam.load.assert_not_called()

    report = exam.run("--tasks", "choices", "--no-save")
    assert report["manifest_verified"] and report["manifest_files"] == ["choices_v1.jsonl"]
    assert len(report["choices"]["rows"]) == 120 and not report.get("choices_plain")
    exam.choices.assert_called_once()
    assert exam.choices.call_args.kwargs["mode"] == "base"
    assert exam.choices.call_args.kwargs.get("partial_path") is None
    exam.bpb.assert_not_called()
    exam.format.assert_not_called()
    exam.math.assert_not_called()
    report = exam.run("--tasks", "math", "--allow-unverified-eval", "--no-save")
    assert not report["manifest_verified"]
    assert len(report["math"]["rows"]) == 40
    assert exam.math.call_args.kwargs.get("partial_path") is None
    assert not exam.out.exists()


def test_full_bpb_only_needs_no_papers(exam):
    (exam.paper / "manifest.json").unlink()
    report = exam.run("--tasks", "bpb", "--seq-lens", "512,128", "--no-save")
    assert not report["manifest_files"]
    assert exam.bpb.call_args.kwargs["seq_lens"] == (512, 128)
    assert exam.bpb.call_args.kwargs["eval_batches"] == 0
    assert not exam.out.exists()


def test_choices_resume_only_unfinished_questions(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: SimpleNamespace(ids=[ord(text)]),
    )
    loaded = SimpleNamespace(
        tokenizer=tokenizer, max_seq_len=16, source_kind="native_pt", metadata={},
    )
    runtime = SimpleNamespace(device="cpu", use_amp=False, amp_dtype="float32")
    items = [
        {"id": str(i), "prompt": str(i), "choices": ["A", "B"], "gold": i % 2}
        for i in range(3)
    ]
    scores = ([-1.0, -2.0], 1)
    batched = Mock(side_effect=[scores, InterruptedError(), scores, scores])
    single = Mock(return_value=scores)
    monkeypatch.setattr(choices, "score_choices_batched", batched)
    monkeypatch.setattr(choices, "score_choices_single", single)
    options = {"batch_size": 1, "verify_first": 2, "partial_path": tmp_path / "choices.json"}
    with pytest.raises(InterruptedError):
        choices.evaluate_choices(loaded, items, runtime, **options)
    batched.reset_mock()
    single.reset_mock()
    result = choices.evaluate_choices(loaded, items, runtime, **options)
    assert [call.args[1][0][0] for call in batched.call_args_list] == [[ord("1")], [ord("2")]]
    single.assert_called_once()
    assert [row["id"] for row in result["rows"]] == ["0", "1", "2"]
    assert [row["id"] for row in result["verification"]] == ["0", "1"]
    assert result["truncated_count"] == 3
    assert result["summary"]["overall"]["count"] == 3
    assert result["summary"]["overall"]["acc_norm"] == pytest.approx(2 / 3)
    loaded.metadata["step"] = 1
    with pytest.raises(ValueError, match="不匹配"):
        choices.evaluate_choices(loaded, items, runtime, **options)
