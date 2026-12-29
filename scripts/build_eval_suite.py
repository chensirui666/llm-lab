"""构建 V1 冻结卷。离线目录使用 <suite>.json[l]/parquet/zip 或 <suite>/<科目>/<split>-*.parquet。"""

import argparse
import csv
import io
import json
import random
import re
import ssl
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_lab.eval import (
    EVAL_FILES,
    EvalContaminationIndex,
    build_arithmetic_v1_items,
    build_format_v1_items,
    build_manifest,
    extract_record_text,
    load_jsonl,
    parse_numeric_value,
    select_quick_subset,
    sha256_file,
    verify_eval_manifest,
    write_jsonl_atomic,
)
from llm_lab.eval.contamination import to_simplified

_TLS = ssl.create_default_context()
if not _TLS.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
    _TLS.load_verify_locations("/etc/ssl/cert.pem")

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
SUBJECT_COUNTS = {"ceval": 52, "cmmlu": 67}
BACKUPS = {
    "ceval": "https://modelscope.oss-cn-beijing.aliyuncs.com/open_data/c-eval/ceval-exam.zip",
    "cmmlu": "https://www.modelscope.cn/api/v1/datasets/modelscope/cmmlu/repo?Revision=master&FilePath=cmmlu_v1_0_1.zip",
}


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    split: str
    count: int
    license: str
    paper: str
    config: str = ""


SOURCES = {
    "ceval": Source("C-Eval", "ceval/ceval-exam", "val", 300, "CC-BY-NC-SA-4.0", "2305.08322"),
    "cmmlu": Source("CMMLU", "haonan-li/cmmlu", "test", 300, "CC-BY-NC-4.0", "2306.09212"),
    "c3": Source("C3", "clue/clue", "validation", 200, "仅限非商业研究", "1904.09679", "c3"),
    "arc_easy": Source("ARC-Easy", "allenai/ai2_arc", "test", 100, "CC-BY-SA-4.0", "1803.05457", "ARC-Easy"),
    "hellaswag": Source("HellaSwag", "Rowan/hellaswag", "validation", 100, "MIT（项目）", "1905.07830"),
    "cmath": Source("CMATH", "weitianwen/cmath", "validation", 40, "CC-BY-4.0", "2306.16636"),
}

SUBJECTS = {
    "ceval": {
        "stem": """computer_network operating_system computer_architecture college_programming
            college_physics college_chemistry advanced_mathematics probability_and_statistics
            discrete_mathematics electrical_engineer metrology_engineer high_school_mathematics
            high_school_physics high_school_chemistry high_school_biology middle_school_mathematics
            middle_school_biology middle_school_physics middle_school_chemistry veterinary_medicine""",
        "social_science": """college_economics business_administration marxism mao_zedong_thought
            education_science teacher_qualification high_school_politics high_school_geography
            middle_school_politics middle_school_geography""",
        "humanities": """modern_chinese_history ideological_and_moral_cultivation logic law
            chinese_language_and_literature art_studies professional_tour_guide legal_professional
            high_school_chinese high_school_history middle_school_history""",
    },
    "cmmlu": {
        "china_specific": """ancient_chinese chinese_civil_service_exam chinese_driving_rule
            chinese_food_culture chinese_foreign_policy chinese_history chinese_literature
            chinese_teacher_qualification construction_project_management elementary_chinese
            elementary_commonsense ethnology high_school_politics modern_chinese traditional_chinese_medicine""",
        "stem": """anatomy astronomy college_actuarial_science college_engineering_hydrology
            college_mathematics college_medical_statistics computer_science conceptual_physics
            electrical_engineering elementary_mathematics genetics high_school_biology
            high_school_chemistry high_school_mathematics high_school_physics machine_learning virology""",
        "social_science": """business_ethics college_education economics education high_school_geography
            journalism management marketing professional_accounting professional_psychology
            public_relations security_study sociology""",
        "humanities": """arts college_law global_facts international_law jurisprudence logical
            marxist_theory philosophy professional_law world_history world_religions""",
    },
}
CATEGORIES = {
    suite: {subject: category for category, names in groups.items() for subject in names.split()}
    for suite, groups in SUBJECTS.items()
}


def _download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "llm-lab-eval/1.0"})
    with urlopen(request, context=_TLS, timeout=60) as response:
        return response.read()


def _parquet(data: bytes) -> list[dict]:
    from pyarrow import parquet

    return parquet.ParquetFile(io.BytesIO(data)).read().to_pylist()


def _zip_rows(data: bytes, split: str) -> list[dict]:
    rows = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in sorted(archive.namelist()):
            path = Path(name)
            if path.parent.name != split or path.suffix != ".csv":
                continue
            subject = path.stem.removesuffix(f"_{split}")
            with archive.open(name) as stream:
                reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
                rows.extend({**row, "subject": subject} for row in reader)
    return rows


def _local_rows(directory: Path, suite: str) -> list[dict]:
    split = SOURCES[suite].split
    rows = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if not path.is_file() or not re.match(rf"^{suite}(?:$|[./_-])", relative.as_posix(), re.IGNORECASE):
            continue
        partitions = set(re.findall(r"(?:^|[/_.-])(train|dev|test|val|validation)(?=[/_.-])", str(relative)))
        if partitions and split not in partitions:
            continue
        if path.suffix == ".zip":
            batch = _zip_rows(path.read_bytes(), split)
        elif path.suffix == ".parquet":
            batch = _parquet(path.read_bytes())
        elif path.suffix == ".jsonl":
            batch = load_jsonl(path)
        elif path.suffix == ".json":
            batch = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(batch, dict):
                batch = batch.get(split, batch.get("data", [batch]))
        else:
            continue
        if suite in SUBJECT_COUNTS and len(relative.parts) > 1:
            subject = relative.parts[1] if len(relative.parts) > 2 else path.stem.removesuffix(f"_{split}")
            for row in batch:
                if not row.get("subtask"):
                    row.setdefault("subject", subject)
        rows.extend(batch)
    if not rows:
        raise ValueError(f"{directory} 中缺少 {suite} 的 {split} 数据")
    return rows


def _hf_rows(suite: str) -> list[dict]:
    source = SOURCES[suite]
    payload = json.loads(_download(f"https://huggingface.co/api/datasets/{source.repo}/parquet"))
    rows = []
    for config, splits in sorted(payload.items()):
        if source.config and config != source.config:
            continue
        for url in sorted(splits.get(source.split, [])):
            batch = _parquet(_download(url))
            if suite in SUBJECT_COUNTS:
                for row in batch:
                    row.setdefault("subject", config)
            rows.extend(batch)
    if not rows:
        raise ValueError(f"HF 未返回 {source.repo} {source.config} {source.split} 分片")
    return rows


def _options(row: dict, suite: str) -> tuple[list[str], int] | None:
    choices = row.get("choices", row.get("choice", row.get("endings")))
    labels = list("ABCD")
    if isinstance(choices, dict):
        labels = choices.get("label", labels)
        choices = choices.get("text")
    if choices is None:
        choices = [row.get(key) for key in "abcd"]
    if not isinstance(choices, list) or len(choices) != 4 or not all(isinstance(choice, str) for choice in choices):
        return None
    choices = [choice.strip() for choice in choices]
    answer = str(row.get("answerkey", row.get("answer", row.get("label", row.get("gold"))))).strip()
    if suite == "c3" and answer in choices:
        gold = choices.index(answer)
    elif answer in labels and len(labels) == 4:
        gold = labels.index(answer)
    elif answer in ("0", "1", "2", "3") and "answerkey" not in row:
        gold = int(answer)
    else:
        return None
    return choices, gold


def _choice_item(row: dict, suite: str, tokenizer) -> dict | None:
    options = _options(row, suite)
    if not options:
        return None
    choices, gold = options
    question = (row.get("ctx") or row.get("question") or "").strip()
    if not question:
        return None
    lang = "en" if suite in ("arc_easy", "hellaswag") else "zh"
    if suite in SUBJECT_COUNTS:
        subtask = row.get("subject") or row.get("subtask")
        if not subtask:
            return None
        category = CATEGORIES[suite].get(subtask, row.get("category") or "other")
    elif suite == "c3":
        context = row.get("context") or row.get("dialogue") or ""
        passage = "\n".join(context).strip() if isinstance(context, list) else context.strip()
        if not passage or len(passage) > 300:
            return None
        subtask = row.get("subtask") or row.get("type")
        if subtask not in ("c3-d", "c3-m"):
            subtask = "c3-d" if len(passage.splitlines()) > 1 else "c3-m"
        category = "dialogue" if subtask == "c3-d" else "passage"
        question = passage + "\n" + question
    elif suite == "hellaswag":
        subtask, category = row.get("activity_label") or "unknown", "completion"
    else:
        subtask, category = "ARC-Easy", "science"
    if lang == "zh":
        question = to_simplified(question)
        choices = [to_simplified(choice) for choice in choices]
    if not all(choices) or len(set(choices)) != 4:
        return None
    if any("�" in text or "\\begin{tabular}" in text or text.count("{") != text.count("}")
           for text in [question, *choices]):
        return None
    if lang == "zh":
        prompt = f"问题：{question}\n答案："
    elif suite == "arc_easy":
        prompt = f"Question: {question}\nAnswer:"
    else:
        prompt = question
    if lang == "en":
        choices = [" " + choice if choice[0] not in ",.!?;:" else choice for choice in choices]
    if tokenizer is not None:
        prompt_length = len(tokenizer.encode(prompt).ids)
        if prompt_length > 384 or prompt_length + max(len(tokenizer.encode(choice).ids) for choice in choices) > 480:
            return None
    source = SOURCES[suite]
    return {
        "suite": suite, "subtask": subtask, "category": category, "lang": lang,
        "prompt": prompt, "question_raw": question, "choices": choices, "gold": gold,
        "source": f"{source.repo}:{source.split}",
    }


def _cmath_item(row: dict) -> dict | None:
    question = (row.get("question") or "").strip()
    answer = str(row.get("golden", row.get("answer", ""))).strip()
    value = parse_numeric_value(answer)
    grade = str(row.get("grade"))
    if not question or len(question) > 120 or value is None or grade not in list("123456"):
        return None
    question = to_simplified(question)
    return {
        "suite": "cmath", "subtask": f"grade_{grade}", "category": "word_problem", "lang": "zh",
        "prompt": f"{question}\n请在最后一行写“答案：数字”。", "question_raw": question,
        "grade": int(grade), "reasoning_step": row.get("reasoning_step"),
        "answer": answer, "answer_value": value, "source": "weitianwen/cmath:validation",
    }


def _prepare(suite: str, rows: list[dict], tokenizer) -> list[dict]:
    unique = {}
    for raw in rows:
        row = {key.lower(): value for key, value in raw.items() if key}
        item = _cmath_item(row) if suite == "cmath" else _choice_item(row, suite, tokenizer)
        if item:
            unique.setdefault(item["question_raw"], item)
    items = [unique[key] for key in sorted(unique)]
    if suite in SUBJECT_COUNTS:
        actual = len({item["subtask"] for item in items})
        if actual != SUBJECT_COUNTS[suite]:
            raise ValueError(f"{suite} 需要 {SUBJECT_COUNTS[suite]} 科，实际 {actual} 科")
    if len(items) < SOURCES[suite].count:
        raise ValueError(f"{suite} 有效题量不足：{len(items)}")
    return items


def _candidates(suite: str, directory: Path | None, tokenizer) -> tuple[list[dict], str]:
    if directory is not None:
        return _prepare(suite, _local_rows(directory, suite), tokenizer), "local"
    try:
        return _prepare(suite, _hf_rows(suite), tokenizer), "HF Parquet"
    except (OSError, HTTPException, ValueError, KeyError, AttributeError, TypeError) as exc:
        if suite not in BACKUPS:
            raise
        print(f"{suite} HF 不可用，改用 ModelScope：{exc}", file=sys.stderr)
        rows = _zip_rows(_download(BACKUPS[suite]), SOURCES[suite].split)
        return _prepare(suite, rows, tokenizer), BACKUPS[suite]


def _sample(suite: str, items: list[dict]) -> list[dict]:
    target = SOURCES[suite].count
    groups = defaultdict(list)
    for item in items:
        groups[item["subtask"]].append(item)
    rng = random.Random(SEED)
    for group in groups.values():
        rng.shuffle(group)
    if suite in SUBJECT_COUNTS:
        minimum, extra = divmod(target, SUBJECT_COUNTS[suite])
        if len(groups) != SUBJECT_COUNTS[suite]:
            raise ValueError(f"{suite} 排除重叠后学科缺失")
        eligible = [group[0] for group in groups.values() if len(group) > minimum]
        bonus = select_quick_subset(eligible, extra, "category", SEED)
        quotas = {subject: minimum for subject in groups}
        for item in bonus:
            quotas[item["subtask"]] += 1
    elif suite == "cmath":
        quotas = {f"grade_{grade}": count for grade, count in enumerate((8, 8, 8, 6, 5, 5), 1)}
        for group in groups.values():
            group.sort(key=lambda item: str(item["reasoning_step"]) not in ("1", "2"))
    elif suite == "c3":
        quotas = {"c3-d": 100, "c3-m": 100}
    else:
        return select_quick_subset(items, target, "subtask", SEED)
    selected = []
    for subject, count in sorted(quotas.items()):
        if len(groups[subject]) < count:
            raise ValueError(f"{suite}/{subject} 不足 {count} 题")
        selected.extend(groups[subject][:count])
    return selected


def _readme() -> str:
    lines = [
        "# M8 · V1 冻结考卷（1,160 题）", "",
        "**C-Eval 与 CMMLU 仅限非商业学术研究与学习评测；请保留署名并遵守各源许可。**",
        "C3 请遵守[作者原始声明](https://github.com/nlpdata/c3/blob/master/license.txt)，仅限非商业研究。",
        "", "| 子卷 | 数据源 | 配置 | Split | 题数 | 原始许可或声明 | 论文 |",
        "|---|---|---|---|---:|---|---|",
    ]
    for source in SOURCES.values():
        lines.append(
            f"| {source.name} | [{source.repo}](https://huggingface.co/datasets/{source.repo}) "
            f"| {source.config or '全部'} | {source.split} | {source.count} | {source.license} "
            f"| [论文](https://arxiv.org/abs/{source.paper}) |"
        )
    lines.extend([
        "", "另含 llm-lab 原创中文格式题 80 道与四则算式 40 道，随仓库开放。",
        "公开题经筛选、中文简化、模板化与分层抽样；CMMLU 重叠类别优先归入中国特色。",
        "C3 无子集标记时按多行对话与单段正文区分。HellaSwag 项目许可不替代原始素材授权。",
        "", "构建：`python scripts/build_eval_suite.py`，固定 seed=42；文件校验值与来源见 `manifest.json`。",
        "离线可传 `--local-raw-dir DIR`，按 ceval、cmmlu、c3、arc_easy、hellaswag、cmath 命名。",
        "支持各卷指定 split 的 JSON 数组、JSONL、Parquet 或分科目录，前两卷也支持官方 ZIP。", "",
    ])
    return "\n".join(lines)


def build_suite(out_dir: Path, local_raw_dir: Path | None, exclude: Path | None) -> None:
    tokenizer = None
    if TOKENIZER.is_file():
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(TOKENIZER))
        tokenizer.no_truncation()
        tokenizer.no_padding()
    metadata = {
        "seed": SEED, "sources": {}, "tokenizer_sha256": sha256_file(TOKENIZER) if tokenizer else None,
        "exclude_sha256": sha256_file(exclude) if exclude else None,
    }
    candidates = []
    for suite, source in SOURCES.items():
        items, origin = _candidates(suite, local_raw_dir, tokenizer)
        metadata["sources"][suite] = {
            "repo": source.repo, "config": source.config, "split": source.split, "origin": origin,
        }
        candidates.extend(items)
    formats = build_format_v1_items()
    arithmetic = build_arithmetic_v1_items(SEED)
    for number, item in enumerate(candidates):
        item["id"] = f"candidate_{number}"
    rejected = set()
    if exclude:
        index = EvalContaminationIndex.from_items(candidates + formats + arithmetic)
        for row in load_jsonl(exclude):
            rejected.update(index.check_text(extract_record_text(row)))
        if any(not key.startswith("candidate_") for key in rejected):
            raise ValueError("原创题与验证集重叠，不能冻结")
    metadata["excluded_count"] = len(rejected)
    selected = {}
    for suite, source in SOURCES.items():
        pool = [item for item in candidates if item["suite"] == suite and item["id"] not in rejected]
        selected[suite] = _sample(suite, pool)
        if len(selected[suite]) != source.count:
            raise ValueError(f"{suite} 无法抽满 {source.count} 题")
        for number, item in enumerate(selected[suite], 1):
            item["id"] = f"{suite}_{number:04d}"
    maths = arithmetic + selected.pop("cmath")
    choices = [item for group in selected.values() for item in group]
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as temporary:
        stage = Path(temporary)
        for filename, rows in zip(EVAL_FILES, (choices, formats, maths), strict=True):
            write_jsonl_atomic(stage / filename, rows)
        (stage / "README.md").write_text(_readme(), encoding="utf-8")
        build_manifest(stage, metadata)
        verify_eval_manifest(stage)
        if not out_dir.exists():
            stage.replace(out_dir)
        else:
            for filename in (*EVAL_FILES, "README.md", "manifest.json"):
                (stage / filename).replace(out_dir / filename)
    print(f"已冻结 {len(choices) + len(formats) + len(maths)} 题至 {out_dir}，排除重叠候选 {len(rejected)} 题")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", "--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--local-raw-dir", type=Path)
    validation = Path("data/clean/val.jsonl")
    parser.add_argument("--exclude-jsonl", type=Path, default=validation if validation.is_file() else None)
    args = parser.parse_args()
    build_suite(args.out_dir, args.local_raw_dir, args.exclude_jsonl)


if __name__ == "__main__":
    main()
