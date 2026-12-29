"""按题干建立倒排索引，按训练记录（而非命中窗口数）计数。"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

from .manifest import EVAL_FILES, atomic_writer, iter_jsonl, verify_eval_manifest

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U000323af]")
_WORD = re.compile(r"[a-z0-9]+")
_INVISIBLE = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_ARITHMETIC = re.compile(r"[\d\s+*/×÷=.,%?()^−-]+")


@lru_cache(maxsize=1)
def _converter():
    try:
        from opencc import OpenCC
    except ImportError:
        return None
    return OpenCC("t2s")


def to_simplified(text: str) -> str:
    converter = _converter()
    return converter.convert(text) if converter is not None else text


def normalize_for_contamination(text: str) -> str:
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text)).lower()
    if _CJK.search(text):
        text = to_simplified(text)
    return " ".join(text.split())


def _compact(text: str) -> str:
    return "".join(char for char in text if char.isalnum())


def _stem(item: dict) -> str:
    if item.get("question_raw"):
        return item["question_raw"].strip()
    text = item["prompt"].strip()
    text = re.sub(r"^(?:问题|请计算|题目|Question|Q)\s*[：:]\s*", "", text)
    return re.sub(r"(?:\s*=\s*[?？])?\s*(?:请直接写出计算结果.*|\n(?:答案|回答|Answer|A)[：:])$", "", text)


def extract_record_text(row: dict) -> str:
    if isinstance(row.get("text"), str):
        return row["text"]
    for key in ("messages", "conversations"):
        if isinstance(row.get(key), list):
            return "\n".join(
                message.get("content") or message.get("value") or "" for message in row[key]
            )
    return "\n".join(row[key] for key in ("instruction", "input", "output") if row.get(key))


class EvalContaminationIndex:
    def __init__(self, n: int = 13, min_short_chars: int = 8):
        if n < 1 or min_short_chars < 1:
            raise ValueError("窗口与短题干长度必须为正数")
        self.n = n
        self.min_short_chars = min_short_chars
        self.suites: dict[str, str] = {}
        self.categories: dict[str, str] = {}
        self._grams: dict[str, list[str]] = defaultdict(list)
        self._short: dict[str, list[str]] = defaultdict(list)

    def _windows(self, text: str, compact: str) -> Iterator[str]:
        if _CJK.search(text):
            for start in range(len(compact) - self.n + 1):
                yield "c:" + compact[start:start + self.n]
        words = _WORD.findall(text)
        for start in range(len(words) - self.n + 1):
            yield "w:" + " ".join(words[start:start + self.n])

    @classmethod
    def from_items(
        cls, items: Sequence[dict], n: int = 13, min_short_chars: int = 8
    ) -> "EvalContaminationIndex":
        index = cls(n, min_short_chars)
        for item in items:
            identifier = item["id"]
            if identifier in index.suites:
                raise ValueError(f"重复题号：{identifier}")
            index.suites[identifier] = item.get("suite", "unknown")
            index.categories[identifier] = item.get("category", "unknown")
            text = normalize_for_contamination(_stem(item))
            if _ARITHMETIC.fullmatch(text):
                continue
            compact = _compact(text)
            windows = set(index._windows(text, compact))
            for gram in windows:
                index._grams[gram].append(identifier)
            if not windows and len(compact) >= min_short_chars:
                index._short[compact].append(identifier)
        return index

    @classmethod
    def from_eval_dir(cls, eval_dir: Path, n: int = 13) -> "EvalContaminationIndex":
        verify_eval_manifest(eval_dir)
        items = [row for name in EVAL_FILES for _, row in iter_jsonl(eval_dir / name)]
        return cls.from_items(items, n)

    def check_text(self, text: str) -> list[str]:
        normalized = normalize_for_contamination(text)
        compact = _compact(normalized)
        hits = set()
        for gram in self._windows(normalized, compact):
            hits.update(self._grams.get(gram, ()))
        for stem, identifiers in self._short.items():
            if stem in compact:
                hits.update(identifiers)
        return sorted(hits)

    def is_contaminated(self, text: str) -> tuple[bool, list[str]]:
        hits = self.check_text(text)
        return bool(hits), hits


def _stats(total: int, hits: int) -> dict:
    return {"total": total, "hits": hits, "hit_rate": hits / total if total else 0.0}


def _distribution(counts: Counter, groups: dict, total: int) -> dict:
    return {key: _stats(total, counts[key]) for key in sorted(set(groups.values()))}


def scan_jsonl_files(
    paths: Sequence[Path], index: EvalContaminationIndex, write_clean_dir: Path | None = None,
    max_examples: int = 20,
) -> dict:
    if len(set(paths)) != len(paths):
        raise ValueError("请勿重复传入相同文件")
    if write_clean_dir is not None:
        destinations = {(write_clean_dir / path.name).resolve() for path in paths}
        if len(destinations) != len(paths) or destinations.intersection(path.resolve() for path in paths):
            raise ValueError("清洗输出不能覆盖输入或其他同名文件")
    files, examples = {}, []
    suites, categories = Counter(), Counter()
    total = hits = 0
    for path in paths:
        file_total = file_hits = 0
        file_suites = Counter()
        output = atomic_writer(write_clean_dir / path.name) if write_clean_dir else nullcontext()
        with output as clean:
            for line_no, row in iter_jsonl(path):
                file_total += 1
                text = extract_record_text(row)
                identifiers = index.check_text(text)
                if not identifiers:
                    if clean is not None:
                        clean.write(json.dumps(row, ensure_ascii=False) + "\n")
                    continue
                file_hits += 1
                file_suites.update({index.suites[key] for key in identifiers})
                categories.update({index.categories[key] for key in identifiers})
                if len(examples) < max_examples:
                    examples.append({
                        "path": str(path), "line": line_no, "item_ids": identifiers, "text": text[:240]
                    })
        total += file_total
        hits += file_hits
        suites.update(file_suites)
        files[str(path)] = {
            **_stats(file_total, file_hits),
            "by_suite": _distribution(file_suites, index.suites, file_total),
        }
    return {
        "ngram_size": index.n,
        **_stats(total, hits),
        "files": files,
        "by_suite": _distribution(suites, index.suites, total),
        "by_category": _distribution(categories, index.categories, total),
        "examples": examples,
    }
