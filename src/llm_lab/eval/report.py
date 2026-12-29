"""将 M8 评分结果整理为轻量摘要、终端表格与跨版本榜单行。"""

import unicodedata
from typing import Any


def summarize_eval_report(report: dict[str, Any]) -> dict[str, Any]:
    """递归剔除逐题 rows，保留考卷信息、分组统计和校验结果。"""

    def strip_rows(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: strip_rows(v) for k, v in value.items() if k != "rows"}
        if isinstance(value, list):
            return [strip_rows(v) for v in value]
        return value

    return strip_rows(report)


def _summary(task: dict | None) -> dict:
    task = task or {}
    return task.get("summary", task)


def _choice_summaries(report: dict) -> tuple[dict, dict]:
    """兼容 choices/choices_plain 和 choices.chat/choices.base 两种放置方式。"""
    choices = report.get("choices") or {}
    plain = report.get("choices_plain")
    if "chat" in choices or "base" in choices:
        chat, base = choices.get("chat"), choices.get("base")
        choices = chat or base
        if chat:
            plain = plain or base
    return _summary(choices), _summary(plain)


def _number(value: float | None, spec: str = ".4f") -> str:
    return "-" if value is None else format(value, spec)


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def format_terminal_table(report: dict[str, Any]) -> str:
    """按终端显示宽度对齐。总分直接使用 overall，保留按题量加权的口径。"""
    rows = [("项目", "分组", "指标", "结果")]
    bpb = _summary(report.get("bpb"))
    for length, scores in bpb.get("by_seq_len", {}).items():
        for key in ("val_loss", "val_bpb"):
            rows.append(("BPB", f"seq_len={length}", key, _number(scores.get(key))))
    for length in bpb.get("skipped_seq_lens", []):
        rows.append(("BPB", f"seq_len={length}", "跳过", "-"))

    primary, plain = _choice_summaries(report)
    chat = plain or report.get("mode") == "chat" or "chat" in (report.get("choices") or {})
    label = "选择题 ChatML" if chat else "选择题"
    for title, summary in ((label, primary), ("选择题 纯文本", plain)):
        if summary:
            groups = {"总分": summary.get("overall", {}), **summary.get("by_suite", {})}
            for suite, scores in groups.items():
                rows.append((title, suite, "acc_norm", _number(scores.get("acc_norm"), ".1%")))
                rows.append((title, suite, "mean_margin", _number(scores.get("mean_margin"))))

    fmt = _summary(report.get("format")).get("overall", {})
    if fmt:
        for key in ("prompt_strict_acc", "inst_strict_acc", "natural_stop_rate"):
            rows.append(("格式遵循", "总分", key, _number(fmt.get(key), ".1%")))
    math = _summary(report.get("math"))
    if math:
        labels = {"arithmetic_v1": "四则 arithmetic_v1", "cmath": "CMATH"}
        groups = {"总分": math.get("overall", {}), **math.get("by_suite", {})}
        for suite, scores in groups.items():
            rows.append((
                "算术", labels.get(suite, suite), "accuracy", _number(scores.get("accuracy"), ".1%")
            ))

    widths = [max(map(_width, column)) for column in zip(*rows, strict=True)]
    lines = []
    for row in rows:
        cells = [
            text + " " * (width - _width(text)) for text, width in zip(row, widths, strict=True)
        ]
        lines.append(" | ".join(cells).rstrip())
    lines.insert(1, "-+-".join("-" * width for width in widths))
    return "\n".join(lines)


def format_benchmarks_markdown_row(
    report: dict[str, Any],
    *,
    version: str,
    model_spec: str,
    changes: str,
    train_loss: float | None = None,
    notes: str = "",
) -> str:
    """生成 docs/benchmarks.md 第一张表的十列，不写文件。"""
    bpb = _summary(report.get("bpb"))
    primary, _ = _choice_summaries(report)
    val_bpb = bpb.get("primary_val_bpb")
    fmt = _summary(report.get("format")).get("overall", {})
    accuracy = _summary(report.get("math")).get("overall", {}).get("accuracy")
    cells = [
        f"`{version}`" if version else "-",
        model_spec or "-",
        changes or "-",
        _number(train_loss),
        _number(bpb.get("primary_val_loss")),
        f"**{val_bpb:.4f}**" if val_bpb is not None else "-",
        _number(primary.get("overall", {}).get("acc_norm"), ".1%"),
        _number(fmt.get("prompt_strict_acc"), ".1%"),
        f"{accuracy:.1%} (算术)" if accuracy is not None else "-",
        notes or "-",
    ]
    # 自由文本里的竖线或换行不能让 Markdown 多出一列或一行。
    escaped = [" ".join(cell.splitlines()).replace("|", "&#124;") for cell in cells]
    return "| " + " | ".join(escaped) + " |"
