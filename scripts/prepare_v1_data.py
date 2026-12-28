"""按领域准备 V1 训练语料，排除冻结验证集后打包并抽检。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT / "src"))

from llm_lab.data import download, pack
from llm_lab.data.clean import MIN_CHARS, clean_document

MB = 1_000_000


def load_recipe(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("val_ratio") != 0:
        raise ValueError("V1 只准备训练集，val_ratio 必须为 0.0")
    categories = config["categories"]
    if not math.isclose(sum(s["ratio"] for s in categories.values()), 1):
        raise ValueError("领域配比之和必须为 1")
    if config["shuffle_buffer_size"] <= 0 or not math.isfinite(config["target_total_mb"]):
        raise ValueError("无效的缓冲区或预算")
    for name, spec in categories.items():
        if (
            not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name)
            or name.lower() == "val" or spec["kind"] not in MIN_CHARS
            or spec["ratio"] <= 0 or _target(config, name) <= 0 or not spec["sources"]
        ):
            raise ValueError(f"无效的领域配置 {name}")
        for source in spec["sources"]:
            if not source.get("repo") or not isinstance(source.get("path"), str):
                raise ValueError(f"{name} 的源必须指定 repo 和字符串 path")
    return config


def _target(config, name):
    return round(config["target_total_mb"] * MB * config["categories"][name]["ratio"])


def _check_directories(*paths):
    # 同时保护从仓库外执行脚本和以其他工作目录运行的情形，包括目录软链接。
    for base in {ROOT, Path.cwd()}:
        for rel in ("data/tokens", "data/clean", "outputs/tokenizer"):
            frozen = (base / rel).resolve()
            for path in paths:
                if path.resolve().is_relative_to(frozen):
                    raise ValueError(f"禁止写入 M1 冻结目录 {path}")


def _fingerprint(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


def _load_exclusions(paths, categories) -> tuple[set[bytes], int]:
    excluded: set[bytes] = set()
    docs = 0
    for path in paths:
        before = docs
        with path.open(encoding="utf-8") as source:
            for n, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                fp, text = row.get("fingerprint"), row.get("text")
                if fp is not None:
                    if not isinstance(fp, str) or not re.fullmatch("[0-9a-fA-F]{64}", fp):
                        raise ValueError(f"{path}:{n} 无效的 SHA-256 fingerprint")
                    excluded.add(bytes.fromhex(fp))
                if isinstance(text, str) and text.strip():
                    excluded.add(_fingerprint(text))
                    kind = row.get("kind") or categories.get(row.get("category"), {}).get("kind")
                    kinds = {kind} if kind else {s["kind"] for s in categories.values()}
                    for k in kinds:
                        cleaned, _ = clean_document(text, k, row.get("source", ""))
                        if cleaned:
                            excluded.add(_fingerprint(cleaned))
                elif fp is None:
                    raise ValueError(f"{path}:{n} 缺少 fingerprint 或非空 text")
                docs += 1
        if docs == before:
            raise ValueError(f"排除集 {path} 为空")
    return excluded, docs


def _counts():
    return {"docs": 0, "bytes": 0}


def _record(counts, size):
    counts["docs"] += 1
    counts["bytes"] += size


def _clean(raw, name, kind, repo, excluded, seen):
    raw_fp = _fingerprint(raw)
    if raw_fp in excluded:
        return None, "val_overlap"
    text, reason = clean_document(raw, kind, repo)
    if text is None:
        return None, reason
    fp = _fingerprint(text) if text != raw else raw_fp
    if fp in excluded:
        return None, "val_overlap"
    if fp in seen:
        return None, "duplicate"
    seen.add(fp)
    row = {"text": text, "category": name, "kind": kind, "source": repo, "fingerprint": fp.hex()}
    if raw_fp != fp:
        # 续跑可能换用更严格的排除集，保留原文指纹才能复查原文命中。
        row["raw_fingerprint"] = raw_fp.hex()
    return row, "ok"


def _check_budget(name, target, size, allow_shortfall):
    gap = max(0, target - size)
    if gap:
        warning = f"警告：{name} 净正文不足，还差 {gap} 字节"
        print(warning, flush=True)
        if not allow_shortfall:
            raise RuntimeError(f"{warning}。允许不足请传 --allow-shortfall")
    return gap


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _pull(path, config, probes, streams, excluded, seen, allow_shortfall):
    name = path.stem
    kind = config["categories"][name]["kind"]
    target = _target(config, name)
    kept, rejected, by_source = _counts(), Counter(), {}
    digest = hashlib.sha256()
    rows = download.iter_category_texts(
        probes, streams, config["seed"], config["shuffle_buffer_size"]
    )
    started = last_log = time.monotonic()

    def progress():
        mb = kept["bytes"] / MB
        rate = mb / max(time.monotonic() - started, 1e-6)
        print(f"{name} 净正文 {mb:.3f}/{target / MB:.3f} MB，{rate:.3f} MB/s", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        previous = None
        with staged.open("wb") as out:
            for repo, raw in rows:
                if repo != previous:
                    print(f"{name} 使用数据源 {repo}", flush=True)
                    previous = repo
                    source = by_source.setdefault(repo, {"kept": _counts(), "rejected": Counter()})
                if time.monotonic() - last_log >= 10:
                    progress()
                    last_log = time.monotonic()
                row, reason = _clean(raw, name, kind, repo, excluded, seen)
                if row is None:
                    rejected[reason] += 1
                    source["rejected"][reason] += 1
                    continue
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                out.write(line)
                digest.update(line)
                size = len(row["text"].encode())
                _record(kept, size)
                _record(source["kept"], size)
                if kept["bytes"] >= target:
                    break
        progress()
        gap = _check_budget(name, target, kept["bytes"], allow_shortfall)
        stats = {
            "category": name, "target_bytes": target, "shortfall_bytes": gap,
            "kept": kept, "rejected": rejected, "by_source": by_source,
            "sha256": digest.hexdigest(),
        }
        marker = staged.with_suffix(".done.json")
        _write_json(marker, stats)
        pack.publish_pair(staged, marker, path, path.with_suffix(".done.json"))
    return stats


def _restore(path, config, excluded, seen, allow_shortfall):
    """分片整体校验成功才合并指纹，损坏分片重拉时不会把自己的正文误判成重复。"""
    stats = json.loads(path.with_suffix(".done.json").read_bytes())
    name = path.stem
    target = _target(config, name)
    if stats["category"] != name or stats["target_bytes"] != target:
        raise ValueError(f"{path} 与配方目标不符")
    digest = hashlib.sha256()
    kept = _counts()
    by_source = stats["by_source"]
    repos = {src["repo"] for src in config["categories"][name]["sources"]}
    if not isinstance(by_source, dict) or not by_source.keys() <= repos:
        raise ValueError(f"{path} 数据源与配方不符")
    rejected = Counter()
    for source in by_source.values():
        counts = source["rejected"]
        if not isinstance(counts, dict) or any(
            type(v) is not int or v < 0 for v in counts.values()
        ):
            raise ValueError(f"{path} 无效的分源拒绝计数")
        rejected.update(counts)
    if dict(rejected) != stats["rejected"]:
        raise ValueError(f"{path} 拒绝计数与分源合计不符")
    sources = {repo: _counts() for repo in by_source}
    local: set[bytes] = set()
    with path.open("rb") as source:
        for n, line in enumerate(source, 1):
            digest.update(line)
            row = json.loads(line)
            text = row["text"]
            if (
                row["category"] != name or row["kind"] != config["categories"][name]["kind"]
                or not isinstance(text, str) or not text.strip()
            ):
                raise ValueError(f"{path}:{n} 领域或正文无效")
            raw = text.encode()
            fp = hashlib.sha256(raw).digest()
            if fp.hex() != row["fingerprint"]:
                raise ValueError(f"{path}:{n} 正文 fingerprint 校验失败")
            if fp in excluded or (
                "raw_fingerprint" in row and bytes.fromhex(row["raw_fingerprint"]) in excluded
            ):
                raise ValueError(f"{path}:{n} 与排除集重叠 val_overlap")
            if fp in seen or fp in local:
                raise ValueError(f"{path}:{n} 正文重复 duplicate")
            local.add(fp)
            _record(kept, len(raw))
            _record(sources[row["source"]], len(raw))
    if (
        digest.hexdigest() != stats["sha256"] or kept != stats["kept"]
        or any(counts != by_source[repo]["kept"] for repo, counts in sources.items())
        or stats["shortfall_bytes"] != max(0, target - kept["bytes"])
    ):
        raise ValueError(f"{path} SHA-256 或计数校验失败")
    _check_budget(name, target, kept["bytes"], allow_shortfall)
    seen.update(local)
    return stats


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/pretrain_v1_mix.yaml"))
    parser.add_argument("--work-dir", type=Path, default=Path("data/v1_work"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/tokens_v1"))
    parser.add_argument("--tokenizer", type=Path, default=Path("outputs/tokenizer/tokenizer.json"))
    parser.add_argument("--exclude-jsonl", type=Path, action="extend", nargs="+")
    parser.add_argument("--allow-no-exclude", action="store_true", help="仅用于合成调试")
    parser.add_argument("--resume", action="store_true", help="校验并跳过完整分片")
    parser.add_argument("--categories", action="extend", nargs="+", help="仅重拉指定领域，不打包子集")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pack-only", action="store_true", help="离线复查并打包全部领域")
    modes.add_argument("--probe-only", action="store_true", help="仅探活，不读取语料或词表")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--verify-samples", type=int, default=64, help="抽检篇数，0 跳过")
    parser.add_argument("--allow-shortfall", action="store_true", help="允许净字节不足")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.verify_samples < 0:
        parser.error("--batch-size 必须为正，--verify-samples 不得为负")
    if not args.exclude_jsonl:
        args.exclude_jsonl = [] if args.allow_no_exclude else [Path("data/clean/val.jsonl")]
    return args


def _pack(args, paths, report):
    # 先对暂存文件抽检，失败时保留上次发布的训练集。
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as tmp:
        output = Path(tmp) / "train.bin"
        report["pack"] = pack.pack_jsonl_files_to_bin(
            paths, args.tokenizer, output, batch_size=args.batch_size
        )
        if args.verify_samples:
            report["verification"] = pack.verify_packed_bin_samples(
                output, paths, args.tokenizer, num_samples=args.verify_samples
            )
        dest = args.output_dir / output.name
        pack.publish_pair(
            output, output.with_suffix(".meta.json"), dest, dest.with_suffix(".meta.json")
        )
    print(f"打包完成 {report['pack']['total_tokens']:,} Token，回读 {report['verification']}", flush=True)


def main(argv=None) -> dict:
    args = _parse_args(argv)
    config = load_recipe(args.config)
    categories = config["categories"]
    selected = set(categories)
    if args.categories:
        selected = {name for arg in args.categories for name in arg.split(",")}
        if unknown := selected - categories.keys():
            raise ValueError(f"未知领域 {sorted(unknown)}")
    clean = args.work_dir / "clean"
    _check_directories(args.work_dir, clean, args.output_dir)
    paths = {name: clean / f"{name}.jsonl" for name in categories}
    completed = {}
    report = {"categories": completed, "probes": {}, "pack": None, "verification": None}
    if not args.probe_only:
        excluded, docs = _load_exclusions(args.exclude_jsonl, categories)
        report.update(excluded_docs=docs, excluded_fingerprints=len(excluded))
        print(f"排除集 {docs} 篇，{len(excluded)} 个不同指纹", flush=True)
        seen: set[bytes] = excluded.copy()
        for name, path in paths.items():
            refresh = name in selected and not args.resume
            if not args.pack_only and (refresh or not path.with_suffix(".done.json").exists()):
                continue
            try:
                completed[name] = _restore(path, config, excluded, seen, args.allow_shortfall)
                print(f"{name} 完整性校验通过，复用分片", flush=True)
            except (FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                if args.pack_only or name not in selected:
                    if isinstance(exc, (KeyError, TypeError)):
                        raise ValueError(f"{name} 分片或完成清单格式错误，{exc}") from exc
                    raise
                print(f"{name} 校验未通过，将重拉该领域。{exc}", flush=True)

    pending = {k: v for k, v in categories.items() if k in selected and k not in completed}
    if pending:
        probes, streams = download.probe_category_sources({**config, "categories": pending})
        report["probes"] = probes
        for name in pending:
            if not streams[name]:
                print(f"警告：{name} 所有上游源都探活失败", flush=True)
        if args.probe_only:
            print(json.dumps(probes, ensure_ascii=False, indent=2), flush=True)
        else:
            for name in pending:
                completed[name] = _pull(
                    paths[name], config, probes[name], streams[name], excluded, seen,
                    args.allow_shortfall,
                )
    if not args.probe_only and (args.pack_only or selected == categories.keys()):
        _pack(args, list(paths.values()), report)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.work_dir) as tmp:
        staged = Path(tmp) / "prepare_report.json"
        _write_json(staged, report)
        staged.replace(args.work_dir / staged.name)
    return report


if __name__ == "__main__":
    main()
