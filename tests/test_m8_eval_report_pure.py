"""M8 报表在不安装推理依赖时也应能读取、汇总和排版。"""

import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from llm_lab.eval import (
    format_benchmarks_markdown_row,
    format_terminal_table,
    summarize_eval_report,
)

LABELS = {"version": "V1", "model_spec": "64M", "changes": "SFT"}


def test_report_imports_without_model_dependencies():
    subprocess.run(
        [sys.executable, "-c", """
import sys
import llm_lab.eval as evaluation
assert 'llm_lab.eval.report' not in sys.modules
assert evaluation.summarize_eval_report({'rows': []}) == {}
from llm_lab.eval.report import (
    format_benchmarks_markdown_row,
    format_terminal_table,
    summarize_eval_report,
)
assert evaluation.summarize_eval_report is summarize_eval_report
assert evaluation.format_terminal_table is format_terminal_table
assert evaluation.format_benchmarks_markdown_row is format_benchmarks_markdown_row
assert 'llm_lab.eval.loader' not in sys.modules
assert not {'torch', 'transformers', 'tokenizers'}.intersection(sys.modules)
"""],
        cwd=Path(__file__).resolve().parents[1] / "src",
        check=True,
    )


@pytest.fixture
def report():
    return {
        "bpb": {
            "primary_seq_len": 1024, "primary_val_loss": 5.7315, "primary_val_bpb": 2.555,
            "by_seq_len": {
                "256": {"val_loss": 6.0, "val_bpb": 2.7},
                "1024": {"val_loss": 5.7315, "val_bpb": 2.555},
            },
        },
        "choices": {
            "summary": {
                "overall": {"acc_norm": 0.325, "acc_raw": 0.2, "mean_margin": -0.34},
                "by_suite": {
                    "ceval": {"acc_norm": 0.25, "mean_margin": -0.51},
                    "arc_easy": {"acc_norm": 0.55, "mean_margin": 0.17},
                },
            },
            "rows": [{"id": "a"}],
        },
        "format": {"summary": {"overall": {
            "prompt_strict_acc": 0.5, "inst_strict_acc": 0.7, "natural_stop_rate": 0.9,
        }}},
        "math": {"summary": {
            "overall": {"accuracy": 0.35},
            "by_suite": {"arithmetic_v1": {"accuracy": 0.6}, "cmath": {"accuracy": 0.1}},
        }},
    }


def test_summary_removes_only_rows_and_keeps_original(report):
    report["checks"] = [{"rows": [1], "errors": []}]
    small = summarize_eval_report(report)
    assert small["checks"] == [{"errors": []}]
    assert small["choices"] == {"summary": report["choices"]["summary"]}
    assert report["choices"]["rows"] == [{"id": "a"}]
    assert format_terminal_table(small) == format_terminal_table(report)


def test_terminal_displays_metrics_and_aligns_chinese(report):
    table = format_terminal_table(report)
    for value in (
        "1024", "256", "2.7000", "2.5550", "ceval", "arc_easy", "acc_norm", "32.5%",
        "mean_margin", "-0.5100", "0.1700", "prompt_strict_acc", "inst_strict_acc", "70.0%",
        "natural_stop_rate", "90.0%", "35.0%", "四则", "60.0%", "CMATH", "10.0%",
    ):
        assert value in table
    columns = set()
    for line in table.splitlines():
        if "|" in line:
            columns.add(tuple(
                sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in cell)
                for cell in line.split("|")[:-1]
            ))
    assert len(columns) == 1


def test_markdown_matches_benchmark_header_and_precision(report):
    line = format_benchmarks_markdown_row(report, **LABELS, train_loss=5.0053, notes="run")
    assert line == (
        "| `V1` | 64M | SFT | 5.0053 | 5.7315 | **2.5550** | 32.5% | 50.0% | 35.0% (算术) | run |"
    )
    assert len(line.strip("|").split("|")) == 10


def test_bpb_and_choices_only_with_short_context(report):
    bpb = {
        "primary_seq_len": 256, "primary_val_loss": 6.0, "primary_val_bpb": 2.7,
        "by_seq_len": {"256": report["bpb"]["by_seq_len"]["256"]},
        "skipped_seq_lens": [1024],
    }
    small = summarize_eval_report({"bpb": bpb, "choices": report["choices"]})
    assert small == {"bpb": bpb, "choices": {"summary": report["choices"]["summary"]}}
    rows = [
        [cell.strip() for cell in line.split("|")]
        for line in format_terminal_table(small).splitlines()
    ]
    assert ["BPB", "seq_len=1024", "跳过", "-"] in rows
    assert ["BPB", "seq_len=256", "val_loss", "6.0000"] in rows
    assert ["BPB", "seq_len=256", "val_bpb", "2.7000"] in rows
    assert ["选择题", "总分", "acc_norm", "32.5%"] in rows
    line = format_benchmarks_markdown_row(small, **LABELS)
    assert line == "| `V1` | 64M | SFT | - | 6.0000 | **2.7000** | 32.5% | - | - | - |"
    assert len(line.strip("|").split("|")) == 10


@pytest.mark.parametrize("nested", [False, True])
def test_chat_is_primary_and_plain_is_visible(report, nested):
    base = {"summary": {"overall": {"acc_norm": 0.125, "mean_margin": -1.5}}, "rows": []}
    if nested:
        report["choices"] = {"base": base, "chat": report["choices"]}
    else:
        report["choices_plain"] = base
    small = summarize_eval_report(report)
    table = format_terminal_table(small)
    assert all(label in table for label in ("ChatML", "纯文本", "32.5%", "12.5%"))
    line = format_benchmarks_markdown_row(small, **LABELS)
    assert "32.5%" in line and "12.5%" not in line
    assert len(line.strip("|").split("|")) == 10


def test_missing_scores_are_distinct_from_zero():
    report = {"format": {"summary": {"overall": {"prompt_strict_acc": 0.0}}}}
    line = format_benchmarks_markdown_row(report, **LABELS)
    assert line == "| `V1` | 64M | SFT | - | - | - | - | 0.0% | - | - |"
    line = format_benchmarks_markdown_row({}, **LABELS, notes="a|b\nrun")
    assert len(line.splitlines()) == 1 and len(line.strip("|").split("|")) == 10
