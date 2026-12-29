"""M8 冻结卷、评分引擎与报告。按需加载各模块，纯 Python 接口无需 PyTorch。"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bpb import evaluate_bpb, evaluate_bpb_single_seq_len
    from .choices import (
        choice_item_metrics,
        encode_choice_context,
        evaluate_choices,
        score_choices_batched,
        score_choices_single,
    )
    from .contamination import (
        EvalContaminationIndex,
        extract_record_text,
        normalize_for_contamination,
        scan_jsonl_files,
    )
    from .format_rules import (
        CHECKERS,
        FORMAT_V1_REFERENCE_EXAMPLES,
        build_format_v1_items,
        verify_format_item,
    )
    from .generate_eval import evaluate_format, evaluate_math, greedy_generate_one
    from .loader import LoadedEvalModel, forward_logits, load_eval_model
    from .manifest import (
        EVAL_FILES,
        EvalSuiteManifest,
        build_manifest,
        load_jsonl,
        select_quick_subset,
        sha256_file,
        verify_eval_manifest,
        write_jsonl_atomic,
    )
    from .math_rules import (
        build_arithmetic_v1_items,
        extract_final_number,
        is_math_equivalent,
        parse_numeric_value,
        verify_math_item,
    )
    from .report import (
        format_benchmarks_markdown_row,
        format_terminal_table,
        summarize_eval_report,
    )

__all__ = [
    "CHECKERS", "EVAL_FILES", "FORMAT_V1_REFERENCE_EXAMPLES", "EvalContaminationIndex",
    "EvalSuiteManifest", "LoadedEvalModel", "build_arithmetic_v1_items", "build_format_v1_items",
    "build_manifest", "choice_item_metrics", "encode_choice_context", "evaluate_bpb",
    "evaluate_bpb_single_seq_len", "evaluate_choices", "evaluate_format", "evaluate_math",
    "extract_final_number", "extract_record_text", "format_benchmarks_markdown_row",
    "format_terminal_table", "forward_logits", "greedy_generate_one", "is_math_equivalent",
    "load_eval_model", "load_jsonl", "normalize_for_contamination", "parse_numeric_value",
    "scan_jsonl_files", "score_choices_batched", "score_choices_single", "select_quick_subset",
    "sha256_file", "summarize_eval_report", "verify_eval_manifest", "verify_format_item",
    "verify_math_item", "write_jsonl_atomic",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in {"CHECKERS", "FORMAT_V1_REFERENCE_EXAMPLES", "build_format_v1_items", "verify_format_item"}:
        module = "format_rules"
    elif name in {"build_arithmetic_v1_items", "extract_final_number", "is_math_equivalent",
                  "parse_numeric_value", "verify_math_item"}:
        module = "math_rules"
    elif name in {"EvalContaminationIndex", "extract_record_text", "normalize_for_contamination",
                  "scan_jsonl_files"}:
        module = "contamination"
    elif name in {"LoadedEvalModel", "forward_logits", "load_eval_model"}:
        module = "loader"
    elif name in {"evaluate_bpb", "evaluate_bpb_single_seq_len"}:
        module = "bpb"
    elif name in {"choice_item_metrics", "encode_choice_context", "evaluate_choices",
                  "score_choices_batched", "score_choices_single"}:
        module = "choices"
    elif name in {"evaluate_format", "evaluate_math", "greedy_generate_one"}:
        module = "generate_eval"
    elif name in {"format_benchmarks_markdown_row", "format_terminal_table", "summarize_eval_report"}:
        module = "report"
    else:
        module = "manifest"
    return getattr(import_module(f".{module}", __name__), name)
