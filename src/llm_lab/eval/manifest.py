"""冻结考卷的文件契约与分层抽样。"""

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO, TypedDict

EVAL_FILES = ("choices_v1.jsonl", "format_v1.jsonl", "math_v1.jsonl")


class EvalSuiteManifest(TypedDict):
    version: str
    metadata: dict
    files: dict[str, dict]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict]]:
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_no}: 需要 JSON 对象")
            yield line_no, row


def load_jsonl(path: Path) -> list[dict]:
    return [row for _, row in iter_jsonl(path)]


@contextmanager
def atomic_writer(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_jsonl_atomic(path: Path, rows: Sequence[dict]) -> str:
    with atomic_writer(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        Path(stream.name).chmod(0o644)
    return sha256_file(path)


def build_manifest(eval_dir: Path, metadata: dict) -> EvalSuiteManifest:
    manifest: EvalSuiteManifest = {"version": "v1", "metadata": metadata, "files": {}}
    for filename in EVAL_FILES:
        path = eval_dir / filename
        if not path.is_file():
            raise ValueError(f"缺少考卷：{path}")
        rows = load_jsonl(path)
        manifest["files"][filename] = {
            "sha256": sha256_file(path),
            "count": len(rows),
            "suites": dict(Counter(row["suite"] for row in rows)),
        }
    with atomic_writer(eval_dir / "manifest.json") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def verify_eval_manifest(eval_dir: Path, files: Sequence[str] | None = None) -> dict:
    path = eval_dir / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        entries = manifest["files"]
        if not isinstance(entries, dict) or entries.keys() - set(EVAL_FILES):
            raise ValueError("manifest.json 考卷列表不合法")
        for filename in EVAL_FILES if files is None else files:
            path = eval_dir / filename
            entry = entries[filename]
            if sha256_file(path) != entry["sha256"]:
                raise ValueError(f"{path}: SHA-256 不符")
            if type(entry["count"]) is not int or len(load_jsonl(path)) != entry["count"]:
                raise ValueError(f"{path}: 行数不符")
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: 清单或考卷缺失/损坏：{exc}") from exc
    return manifest


def select_quick_subset(
    rows: Sequence[dict], target_count: int, group_key: str, seed: int = 42
) -> list[dict]:
    """组内洗牌，组间轮询；小组耗尽后将余额分给其余组。"""
    if target_count < 0:
        raise ValueError("target_count 不能为负")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row[group_key]].append(row)
    active = list(groups.values())
    rng.shuffle(active)
    for group in active:
        rng.shuffle(group)
    selected = []
    while active and len(selected) < target_count:
        for group in active:
            selected.append(group.pop())
            if len(selected) == target_count:
                break
        active = [group for group in active if group]
    return selected
