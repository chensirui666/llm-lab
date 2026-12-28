"""M5 擂台的任务选择、结果汇总与 Markdown 输出，纯 Python 离线验证。"""

import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[1]
runner = run_path(str(ROOT / "scripts/run_m5_arena.py"))
parse_args = runner["parse_args"]
build_arena_report = runner["build_arena_report"]
format_arena_markdown = runner["format_arena_markdown"]

ARENA_RUNS = ["modern", "ablation_no_rope", "ablation_gelu", "ablation_mha", "ablation_dropout"]
STRESS_RUNS = ["stress_qk_norm_on", "stress_qk_norm_off"]


def test_arena_defaults() -> None:
    args = parse_args([])
    assert args.runs == ARENA_RUNS + STRESS_RUNS
    assert args.model_config == "configs/model/tiny_15m.yaml"
    assert args.train_bin == "data/tokens/train.bin"
    assert args.val_bin == "data/tokens/val.bin"
    assert args.val_meta == "data/tokens/val.meta.json"
    assert args.tokenizer == "outputs/tokenizer/tokenizer.json"
    assert args.output_dir == "outputs/m5_arena"
    assert args.m4_summary == "outputs/m4_baseline/summary.json"
    assert args.run_name == "m5_modern_tiny15m"
    assert args.seq_len == 256
    assert args.batch_size == 16
    assert args.train_steps == 1000
    assert args.eval_interval == 200
    assert args.eval_batches == 0
    assert args.lr == 1e-3
    assert args.min_lr == 1e-4
    assert args.warmup_steps == 50
    assert args.weight_decay == 0.1
    assert args.grad_clip == 1.0
    assert args.sample_tokens == 50
    assert args.seed == 42
    assert args.device == args.dtype == "auto"
    assert args.stress_steps == 200
    assert args.stress_warmup_steps == 20
    assert args.stress_lr == 8e-3
    assert args.stress_probe_interval == 10
    assert not args.swanlab and not args.wandb
    assert args.swanlab_project == "llm-lab"
    assert args.swanlab_mode is None
    assert args.swanlab_scope == "modern"


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        (["all"], ARENA_RUNS + STRESS_RUNS),
        (["ablation_mha", "modern", "ablation_mha"], ["ablation_mha", "modern"]),
        (["stress_qk_norm"], STRESS_RUNS),
        (["stress_qk_norm_on"], ["stress_qk_norm_on"]),
        (["modern", "stress_qk_norm", "stress_qk_norm_off"], ["modern", *STRESS_RUNS]),
    ],
)
def test_run_selection(runs: list[str], expected: list[str]) -> None:
    assert parse_args(["--runs", *runs]).runs == expected


@pytest.mark.parametrize("scope", ["modern", "all"])
def test_swanlab_scope(scope: str) -> None:
    args = parse_args(["--swanlab", "--swanlab-scope", scope])
    assert args.swanlab and args.swanlab_scope == scope


@pytest.mark.parametrize(
    "argv",
    [
        ["--runs"],
        ["--runs", "modern", "unknown"],
        ["--runs", "all", "modern"],
        ["--swanlab", "--swanlab-scope", "ablation"],
        ["--seq-len=0"],
        ["--batch-size=-1"],
        ["--train-steps=0"],
        ["--eval-interval=0"],
        ["--eval-batches=-1"],
        ["--warmup-steps=-1"],
        ["--lr=0"],
        ["--lr=inf"],
        ["--min-lr=0.002"],
        ["--min-lr=-1"],
        ["--min-lr=nan"],
        ["--weight-decay=-1"],
        ["--weight-decay=inf"],
        ["--grad-clip=0"],
        ["--grad-clip=nan"],
        ["--sample-tokens=0"],
        ["--seed=-1"],
        ["--seed=4294967296"],
        ["--stress-steps=0"],
        ["--stress-warmup-steps=-1"],
        ["--stress-lr=0"],
        ["--stress-lr=inf"],
        ["--stress-lr=nan"],
        ["--stress-probe-interval=0"],
    ],
)
def test_arena_invalid_args(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args(argv)
    assert exc.value.code == 2


def test_import_and_parse_without_torch() -> None:
    code = """
import sys
sys.path[:0] = sys.argv[1:]
from scripts.run_m5_arena import parse_args
assert 'torch' not in sys.modules
assert parse_args(['--runs', 'modern']).runs == ['modern']
assert 'torch' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT), str(ROOT / "src")],
        check=True,
    )


@pytest.fixture
def summaries() -> tuple[dict, dict]:
    # M4 原始 summary.json 没有末步训练损失和吞吐量。
    classic = {
        "num_parameters": 15_562_752,
        "final_val_loss": 5.7315,
        "final_val_bpb": 2.555042,
        "best_val_step": 1000,
        "best_val_loss": 5.7315,
        "best_val_bpb": 2.555042,
        "elapsed_sec": 345,
        "swanlab_url": None,
    }
    modern = {
        "num_parameters": 14_161_536,
        "final_train_loss": 5.4321,
        "final_val_loss": 5.6057,
        "final_val_bpb": 2.498956,
        "best_val_step": 800,
        "best_val_loss": 5.59,
        "best_val_bpb": 2.492,
        "avg_tok_per_sec": 12_345,
        "elapsed_sec": 321,
        "swanlab_url": "https://example.org/modern",
    }
    stable = {
        "diverged": False,
        "diverged_step": None,
        "max_train_loss": 9.42,
        "max_grad_norm": 3.75,
        "max_attn_logit": 7.25,
        "final_train_loss": 6.54,
        "final_val_loss": 6.72,
        "final_val_bpb": 2.996,
        "elapsed_sec": 65,
    }
    diverged = {
        "diverged": True,
        "diverged_step": 137,
        "max_train_loss": 23.75,
        "max_grad_norm": 112.5,
        "max_attn_logit": 951.25,
        "final_train_loss": 19.25,
        "final_val_loss": None,
        "final_val_bpb": None,
        "elapsed_sec": 47,
    }
    return classic, {
        "modern": modern,
        "ablation_no_rope": {**modern, "num_parameters": 14_358_144, "final_val_bpb": 2.541234},
        "ablation_gelu": {**modern, "final_val_bpb": 2.512345},
        "ablation_mha": {**modern, "num_parameters": 15_341_184, "final_val_bpb": 2.487654},
        "ablation_dropout": {**modern, "final_val_bpb": 2.529201},
        "stress_qk_norm_on": stable,
        "stress_qk_norm_off": diverged,
    }


def test_report_uses_unrounded_final_bpb(summaries: tuple[dict, dict]) -> None:
    classic, runs = summaries
    report = build_arena_report(classic, runs)
    assert [row["run_id"] for row in report["arena"]] == ["m4_classic", *ARENA_RUNS]
    for row in report["arena"]:
        source = classic if row["run_id"] == "m4_classic" else runs[row["run_id"]]
        assert source.items() <= row.items()
        delta = source["final_val_bpb"] - runs["modern"]["final_val_bpb"]
        assert row["delta_val_bpb"] == pytest.approx(delta, abs=1e-12)
    assert [row["run_id"] for row in report["stress"]] == STRESS_RUNS
    for row in report["stress"]:
        assert runs[row["run_id"]].items() <= row.items()


def test_partial_report_without_modern(summaries: tuple[dict, dict]) -> None:
    _, runs = summaries
    report = build_arena_report(None, {"ablation_gelu": runs["ablation_gelu"]})
    assert [row["run_id"] for row in report["arena"]] == ["ablation_gelu"]
    assert report["arena"][0]["delta_val_bpb"] is None
    assert report["stress"] == []


def test_refresh_report_merges_existing_runs(tmp_path: Path, summaries: tuple[dict, dict]) -> None:
    classic, runs = summaries
    m4_path = tmp_path / "summary.json"
    m4_path.write_text(json.dumps(classic), encoding="utf-8")
    # 追加日志中，第 0 步之前的记录属于上一次训练。
    (tmp_path / "metrics.jsonl").write_text(
        '{"step": 9, "train/loss": 7, "train/tok_per_sec": 999}\n'
        '{"step": 0, "val/loss": 9.4}\n'
        '{"step": 1, "train/loss": 6, "train/tok_per_sec": 100}\n'
        '{"step": 2, "train/loss": 5.5, "train/tok_per_sec": 120}\n',
        encoding="utf-8",
    )
    root = tmp_path / "m5"
    for run in ("modern", "ablation_gelu", "stress_qk_norm_on"):
        (root / run).mkdir(parents=True)
        (root / run / "summary.json").write_text(json.dumps(runs[run]), encoding="utf-8")
    args = parse_args(["--output-dir", str(root), "--m4-summary", str(m4_path), "--runs", "modern"])
    markdown = runner["_refresh_report"](args)
    report = json.loads((root / "arena_summary.json").read_text(encoding="utf-8"))
    assert [row["run_id"] for row in report["arena"]] == ["m4_classic", "modern", "ablation_gelu"]
    assert [row["run_id"] for row in report["stress"]] == ["stress_qk_norm_on"]
    assert report["arena"][0]["final_train_loss"] == 5.5
    assert report["arena"][0]["avg_tok_per_sec"] == 110
    assert (root / "arena_summary.md").read_text(encoding="utf-8") == markdown


def test_arena_markdown(summaries: tuple[dict, dict]) -> None:
    markdown = format_arena_markdown(build_arena_report(*summaries))
    assert (
        "| 实验 | 参数量 | Train Loss | Val Loss | Val BPB | Δ Val BPB | tok/s | 耗时 (s) |"
        in markdown
    )
    # 先做差再展示四位小数，M4 的差值应为 +0.0561，不能用 2.5550 - 2.4990。
    assert "| M4-classic | 15,562,752 | — | 5.7315 | 2.5550 | +0.0561 | — | 345.0 |" in markdown
    assert (
        "| M5-modern | 14,161,536 | 5.4321 | 5.6057 | 2.4990 | +0.0000 | 12,345 | 321.0 |"
        in markdown
    )
    for label, delta in [
        ("A -RoPE", "+0.0423"),
        ("B -SwiGLU (GELU)", "+0.0134"),
        ("C -GQA (MHA)", "-0.0113"),
        ("D +Dropout 0.1", "+0.0302"),
    ]:
        row = next(line for line in markdown.splitlines() if line.startswith(f"| {label} |"))
        assert f"| {delta} |" in row


def test_stress_markdown(summaries: tuple[dict, dict]) -> None:
    markdown = format_arena_markdown(build_arena_report(*summaries))
    assert (
        "| QK-Norm | 发散 | 发散步 | Max Train Loss | Max Grad Norm | Max Attn Logit "
        "| Final Train Loss | Val Loss | Val BPB | 耗时 (s) |" in markdown
    )
    assert (
        "| 开 (on) | 否 | — | 9.4200 | 3.7500 | 7.2500 | 6.5400 | 6.7200 | 2.9960 | 65.0 |"
        in markdown
    )
    assert (
        "| 关 (off) | 是 | 137 | 23.7500 | 112.5000 | 951.2500 | 19.2500 | — | — | 47.0 |"
        in markdown
    )
