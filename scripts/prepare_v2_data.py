"""按阶段准备 V2 语料；预算只计算训练正文，诊断集另计。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from graphlib import TopologicalSorter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from llm_lab.data import download, pack
from llm_lab.data.clean import MIN_CHARS, assign_split, clean_document, contains_special_token
from llm_lab.eval.contamination import EvalContaminationIndex
from llm_lab.eval.manifest import atomic_writer, iter_jsonl, sha256_file
from scripts.prepare_v1_data import MB, _load_exclusions

RECORD_BYTES = 16
WORKER_BATCH_SIZE = 128
_WORKER_INDEX: EvalContaminationIndex | None = None
M6_CLEAN = Path("/content/drive/MyDrive/llm-lab/data/v1_1b/clean")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_source(source):
    fields = {"repo", "revision", "path", "glob", "format", "extractor", "text_field"}
    if (
        not isinstance(source, dict)
        or source.keys() - fields
        or not {"repo", "path"} <= source.keys()
        or any(
            not isinstance(value, str) or (key != "path" and not value.strip())
            for key, value in source.items()
        )
        or source["path"].startswith("/")
        or ".." in Path(source["path"]).parts
        or source.get("format", "auto") not in ("auto", "parquet", "jsonl")
        or source.get("extractor", "auto") not in ("auto", "text", "problem_solution", "qa")
        or ("text_field" in source and source.get("extractor") in ("qa", "problem_solution"))
    ):
        raise ValueError(f"无效的数据源 {source}")


def _collection_order(categories):
    order = TopologicalSorter()
    for name, spec in categories.items():
        order.add(name)
        if "fallback_category" in spec:
            recipient = spec["fallback_category"]
            if not isinstance(recipient, str) or recipient not in categories:
                raise ValueError(f"{name} 的 fallback_category 无效")
            order.add(recipient, name)
    return tuple(order.static_order())


def load_v2_recipe(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    keys = {
        "stage",
        "seed",
        "target_total_mb",
        "diag_val_ratio",
        "diag_val_max_mb",
        "shuffle_buffer_size",
        "categories",
    }
    if not isinstance(config, dict) or config.keys() != keys:
        raise ValueError("V2 配方字段不完整或未知；target_total_mb 仅计训练正文")
    total, ratio, cap = (
        config[key] for key in ("target_total_mb", "diag_val_ratio", "diag_val_max_mb")
    )
    categories = config["categories"]
    if (
        type(config["stage"]) is not int
        or config["stage"] not in (1, 2, 3)
        or type(config["seed"]) is not int
        or config["seed"] < 0
        or type(config["shuffle_buffer_size"]) is not int
        or config["shuffle_buffer_size"] < 1
        or not all(map(_number, (total, ratio, cap)))
        or total <= 0
        or not 0 <= ratio < 1
        or cap < 0
        or bool(ratio) != bool(cap)
        or (ratio and int(cap * MB) < 1)
        or not isinstance(categories, dict)
        or not categories
    ):
        raise ValueError("无效的阶段、种子、缓冲区或 train-only / diag 预算")
    fields = {"kind", "ratio", "min_chars", "sources", "fallback_category"}
    for name, spec in categories.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[\w-]+", name)
            or not isinstance(spec, dict)
            or spec.keys() - fields
            or not isinstance(spec.get("kind"), str)
            or spec["kind"] not in MIN_CHARS
            or not _number(spec.get("ratio"))
            or not 0 < spec["ratio"] <= 1
            or round(total * MB * spec["ratio"]) < 1
            or type(spec.get("min_chars", 1)) is not int
            or spec.get("min_chars", 1) <= 0
            or not isinstance(spec.get("sources"), list)
            or not spec["sources"]
        ):
            raise ValueError(f"无效的领域配置 {name}")
        for source in spec["sources"]:
            _check_source(source)
    if not math.isclose(sum(spec["ratio"] for spec in categories.values()), 1):
        raise ValueError("领域配比之和必须为 1")
    _collection_order(categories)
    return config


def _check_directories(*paths):
    for base in {ROOT, Path.cwd()}:
        for relative in ("data/tokens", "data/clean", "outputs/tokenizer", "data/eval"):
            frozen = (base / relative).resolve()
            for path in paths:
                if path.resolve().is_relative_to(frozen):
                    raise ValueError(f"禁止写入冻结目录 {path}")


def _write_json(path, value):
    with atomic_writer(path) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def _full_fp(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _short_fp(full_fp: str) -> bytes:
    return bytes.fromhex(full_fp)[:RECORD_BYTES]


def write_seen_fingerprints(path: Path, fingerprints: set[bytes]) -> dict:
    path = Path(path)
    _check_directories(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with staged.open("wb") as stream:
            for record in sorted(fingerprints):
                if not isinstance(record, bytes) or len(record) != RECORD_BYTES:
                    raise ValueError("指纹必须为 16 字节")
                stream.write(record)
                digest.update(record)
        meta = {
            "count": len(fingerprints),
            "record_bytes": RECORD_BYTES,
            "sha256": digest.hexdigest(),
        }
        staged_meta = staged.with_suffix(".meta.json")
        _write_json(staged_meta, meta)
        pack.publish_pair(staged, staged_meta, path, path.with_suffix(".meta.json"))
    return meta


def load_seen_fingerprints(paths) -> set[bytes]:
    seen = set()
    for path in map(Path, paths):
        size = path.stat().st_size
        if size % RECORD_BYTES:
            raise ValueError(f"{path} 长度不是 16 的整数倍")
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if (
            not isinstance(meta, dict)
            or meta.get("record_bytes") != RECORD_BYTES
            or type(meta.get("count")) is not int
            or meta["count"] != size // RECORD_BYTES
        ):
            raise ValueError(f"{path} 指纹记录宽度或 count 不符")
        digest = hashlib.sha256()
        before = len(seen)
        with path.open("rb") as stream:
            while block := stream.read(1024**2):
                digest.update(block)
                seen.update(
                    block[pos : pos + RECORD_BYTES] for pos in range(0, len(block), RECORD_BYTES)
                )
        if digest.hexdigest() != meta.get("sha256"):
            raise ValueError(f"{path} SHA-256 不符")
        if len(seen) - before != meta["count"]:
            raise ValueError(f"{path} 存在重复指纹")
    return seen


def eval_coverage(index: EvalContaminationIndex | None) -> dict:
    suites = index.suites if index else {}
    grams = {item for ids in index._grams.values() for item in ids} if index else set()
    short = {item for ids in index._short.values() for item in ids} if index else set()
    indexed = grams | short
    exempt = Counter(suite for item, suite in suites.items() if item not in indexed)
    return {
        "eval_filter_enabled": index is not None,
        "eval_total_items": len(suites),
        "eval_indexed_items": len(indexed),
        "eval_indexed_by_method": {"13-gram": len(grams), "short": len(short)},
        "eval_exempt_items": sum(exempt.values()),
        "eval_exempt_by_suite": {
            suite: {
                "count": count,
                "reason": "arithmetic" if suite == "arithmetic_v1" else "too_short",
            }
            for suite, count in exempt.items()
        },
    }


def _count(bucket, size):
    bucket["docs"] += 1
    bucket["bytes"] += size


def _init_worker(index):
    global _WORKER_INDEX
    _WORKER_INDEX = index


def _batches(rows, train=None, target=None):
    """按序分批。采集时预读不能越过可能达标的文档，否则会改变远程探测账本。"""
    batch = []
    upper_bound = 0
    try:
        for row in rows:
            batch.append(row)
            if train is not None:
                _, is_reuse, candidate, _ = row
                if candidate is not None:
                    size = len(candidate["text"].encode("utf-8"))
                    if not is_reuse or train["bytes"] + size <= target:
                        upper_bound += size
            if len(batch) == WORKER_BATCH_SIZE or (
                train is not None and train["bytes"] + upper_bound >= target
            ):
                yield batch
                batch = []
                upper_bound = 0
    except Exception:
        # 先结算已读行，避免后续输入的解析错误遮住更早的校验错误。
        if batch:
            yield batch
        raise
    if batch:
        yield batch


def _input_streams(name, config, reuse, stats):
    seed, buffer = config["seed"], config["shuffle_buffer_size"]
    if reuse and reuse.is_file():
        with reuse.open(encoding="utf-8-sig") as stream:
            lines = (line for line in stream if line.strip())
            sampled = download.sample_stream(lines, seed, buffer, sys.maxsize)
            yield ((row.get("source", "M6"), row["text"], row) for row in map(json.loads, sampled))
        # 整个复用流（含最后一批）结算完毕后才决定是否探活。
        if stats["boundary_skips"] and stats["train"]["docs"]:
            return
    probes, streams = download.probe_category_sources(
        {
            **config,
            "categories": {name: config["categories"][name]},
        }
    )
    stats["probes"] = probes[name]
    texts = download.iter_category_texts(probes[name], streams[name], seed, buffer)
    yield ((source, text, None) for source, text in texts)


def _filter(raw, source, reused, spec, excluded, previous, seen):
    kind = spec["kind"]
    if reused is None:
        text, reason = clean_document(
            raw, kind, source, min_chars=spec.get("min_chars"), reject_special_tokens=True
        )
        if text is None:
            return None, reason
    else:
        if contains_special_token(raw):
            return None, "special_token"
        if not raw.strip():
            return None, "empty"
        text = raw
    full_fp = _full_fp(text)
    if reused is not None and reused.get("fingerprint", full_fp) != full_fp:
        raise ValueError("M6 复用正文与 fingerprint 不符")
    raw_fp = (
        reused.get("raw_fingerprint", full_fp)
        if reused is not None
        else (full_fp if raw == text else _full_fp(raw))
    )
    if (
        reused is not None
        and raw_fp != full_fp
        and (not isinstance(raw_fp, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", raw_fp))
    ):
        raise ValueError("M6 原文 raw_fingerprint 无效")
    if bytes.fromhex(full_fp) in excluded or bytes.fromhex(raw_fp) in excluded:
        return None, "val_overlap"
    short_fp = _short_fp(full_fp)
    if short_fp in previous:
        return None, "previous_stage"
    if short_fp in seen:
        return None, "duplicate"
    row = {"text": text, "source": source, "kind": kind, "fingerprint": full_fp}
    if raw_fp != full_fp:
        row["raw_fingerprint"] = raw_fp
    return row, "ok"


def _worker_hits(text):
    return _WORKER_INDEX.check_text(text)


def _scan(rows, train, target, seen, index, pool):
    if pool is None or index is None:
        for size, is_reuse, row, reason in rows:
            hits = index.check_text(row["text"]) if index is not None and row is not None else None
            yield size, is_reuse, row, reason, hits
        return

    for batch in _batches(rows, train, target):
        jobs = {}
        for _, _, row, _ in batch:
            if row is not None and row["fingerprint"] not in jobs:
                jobs[row["fingerprint"]] = pool.submit(_worker_hits, row["text"])
        for size, is_reuse, row, reason in batch:
            hits = None
            if row is not None:
                # 同批同文共享扫描，只有前一篇实际入库后才算重复。
                if _short_fp(row["fingerprint"]) in seen:
                    row, reason = None, "duplicate"
                else:
                    hits = jobs[row["fingerprint"]].result()
            yield size, is_reuse, row, reason, hits


def _collect(name, config, target, paths, reuse, excluded, previous, seen, index, pool=None):
    stats = {
        key: {"docs": 0, "bytes": 0}
        for key in (
            "raw",
            "reuse_input",
            "remote_input",
            "reused",
            "supplemented",
            "train",
            "candidates",
            "rejected_input",
        )
    }
    stats.update(
        target_bytes=target,
        rejected=Counter(),
        eval_contamination_hits_by_suite=Counter(),
        probes=[],
        boundary_skips=0,
    )
    train = stats["train"]
    started = last = time.monotonic()
    next_log = 10 * MB

    def progress():
        speed = train["bytes"] / max(time.monotonic() - started, 1e-9)
        eta = f"{max(0, target - train['bytes']) / speed:.0f}s" if speed else "未知"
        rate = stats["rejected_input"]["docs"] / max(1, stats["raw"]["docs"])
        print(
            f"{name} {train['bytes'] / MB:.2f}/{target / MB:.2f} MB，"
            f"{speed / MB:.2f} MB/s，拒绝率 {rate:.1%}，ETA {eta}",
            flush=True,
        )

    def inputs():
        spec = config["categories"][name]
        for rows in _input_streams(name, config, reuse, stats):
            prepared = (
                (
                    len(raw.encode("utf-8")),
                    reused is not None,
                    *_filter(raw, source, reused, spec, excluded, previous, seen),
                )
                for source, raw, reused in rows
            )
            yield from _scan(prepared, train, target, seen, index, pool)

    with atomic_writer(paths[0]) as output, atomic_writer(paths[1]) as candidates:
        for size, is_reuse, row, reason, hits in inputs():
            now = time.monotonic()
            if train["bytes"] >= next_log or now - last >= 30:
                progress()
                last, next_log = now, train["bytes"] + 10 * MB
            _count(stats["raw"], size)
            _count(stats["reuse_input" if is_reuse else "remote_input"], size)
            if hits:
                suites = {index.suites[item] for item in hits}
                stats["eval_contamination_hits_by_suite"].update(sorted(suites))
                row, reason = None, "eval_contamination"
            if row is None:
                stats["rejected"][reason] += 1
                _count(stats["rejected_input"], size)
                continue
            size = len(row["text"].encode("utf-8"))
            full_fp = row["fingerprint"]
            ratio = config["diag_val_ratio"]
            diag = ratio and assign_split(full_fp, val_ratio=ratio) == "val"
            if not diag and is_reuse and train["bytes"] + size > target:
                stats["boundary_skips"] += 1
                continue
            seen.add(_short_fp(full_fp))
            row["category"] = name
            (candidates if diag else output).write(json.dumps(row, ensure_ascii=False) + "\n")
            _count(stats["candidates" if diag else "train"], size)
            _count(stats["reused" if is_reuse else "supplemented"], size)
            if train["bytes"] >= target:
                break
    extraction_rejected = Counter()
    for probe in stats["probes"]:
        extraction_rejected.update(probe.get("rejected", {}))
    stats["extraction_rejected"] = extraction_rejected
    stats["rejected"].update(extraction_rejected)
    progress()
    stats["shortfall_bytes"] = max(0, target - train["bytes"])
    stats["sha256"] = [sha256_file(path) for path in paths]
    return stats


def _restore(paths, receipt, identity, seen, previous, excluded):
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    stats = saved["stats"]
    if saved["identity"] != identity or stats["sha256"] != [sha256_file(path) for path in paths]:
        raise ValueError(f"{receipt} 续跑输入或分片 SHA-256 变化，请重新采集")
    for path, split in zip(paths, ("train", "candidates"), strict=True):
        counts = {"docs": 0, "bytes": 0}
        for _, row in iter_jsonl(path):
            full_fp = _full_fp(row["text"])
            short_fp = _short_fp(full_fp)
            if (
                row["fingerprint"] != full_fp
                or short_fp in seen
                or short_fp in previous
                or bytes.fromhex(full_fp) in excluded
                or bytes.fromhex(row.get("raw_fingerprint", full_fp)) in excluded
            ):
                raise ValueError(f"{path} 续跑指纹冲突")
            seen.add(short_fp)
            _count(counts, len(row["text"].encode("utf-8")))
        if counts != stats[split]:
            raise ValueError(f"{path} 续跑净字节或篇数变化")
    return stats


def _select_diag(path, categories, shards, stats, cap):
    with atomic_writer(path) as stream:
        for name, spec in categories.items():
            quota = int(cap * spec["ratio"])
            selected = {"docs": 0, "bytes": 0, "quota_bytes": quota}
            stats[name]["diag"] = selected
            rows = (row for _, row in iter_jsonl(shards[name][1]))
            for row in sorted(rows, key=lambda item: item["fingerprint"]):
                size = len(row["text"].encode("utf-8"))
                if selected["bytes"] + size <= quota:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    _count(selected, size)
            if not selected["docs"]:
                print(f"警告：{name} 没有可放入诊断配额的完整文档", flush=True)
        if not any(item["diag"]["docs"] for item in stats.values()):
            raise RuntimeError("诊断集为空，请检查候选容量与配额")


def _check_document(path, line, row, index):
    text = row["text"]
    if contains_special_token(text) or _full_fp(text) != row["fingerprint"]:
        raise ValueError(f"{path}:{line} 控制符或正文指纹异常")
    if index is not None:
        hits = index.check_text(text)
        if hits:
            raise ValueError(f"{path}:{line} 二次污染检查失败 {hits}")


def _worker_check(path, line, row):
    _check_document(path, line, row, _WORKER_INDEX)


def _pack_split(args, paths, output, index, pool=None):
    checked = 0
    for path in paths:
        if pool is None or index is None:
            for line, row in iter_jsonl(path):
                _check_document(path, line, row, index)
                checked += int(index is not None)
        else:
            for batch in _batches(iter_jsonl(path)):
                jobs = [pool.submit(_worker_check, path, line, row) for line, row in batch]
                for job in jobs:
                    job.result()
                    checked += 1
    meta = pack.pack_jsonl_files_to_bin(
        paths,
        args.tokenizer,
        output,
        batch_size=args.batch_size,
        forbid_all_special_tokens=True,
    )
    verification = pack.verify_packed_bin_samples(
        output,
        paths,
        args.tokenizer,
        num_samples=args.verify_samples,
        seed=args.seed,
    )
    if not verification["passed"] or sha256_file(output) != meta["bin_sha256"]:
        raise ValueError(f"{output} 回读或 SHA-256 校验失败")
    return {
        **meta,
        "verification": verification,
        "eval_checked_docs": checked,
        "eval_hits": 0 if index is not None else None,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/pretrain_v2_stage1.yaml"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=Path("outputs/tokenizer/tokenizer.json"))
    parser.add_argument("--reuse-clean-dir", type=Path)
    parser.add_argument("--exclude-jsonl", type=Path, nargs="+", action="extend")
    parser.add_argument(
        "--seen-fps",
        type=Path,
        nargs="+",
        action="extend",
        help="按顺序指定全部前序阶段的 seen_fps.bin",
    )
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--no-eval-filter", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--verify-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=1, help="污染检查进程数，默认单进程")
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers 必须至少为 1")
    return args


def main(argv=None) -> dict:
    args = parse_args(argv)
    config = load_v2_recipe(args.config)
    if args.probe_only:
        probes, _ = download.probe_category_sources(config)
        print(json.dumps(probes, ensure_ascii=False, indent=2), flush=True)
        return {"probes": probes}
    stage, categories = config["stage"], config["categories"]
    args.seed = config["seed"]
    output = args.output_dir or Path(f"data/tokens_v2/stage{stage}")
    work = args.work_dir or output / "work"
    clean, candidates = work / "clean", work / "candidates"
    _check_directories(output, work, clean, candidates)
    if args.verify_samples < 1 or args.batch_size < 1:
        raise ValueError("打包批量与回读抽样数必须为正数")
    if stage != 1 and args.reuse_clean_dir:
        raise ValueError("仅 Stage 1 可复用 M6 清洗语料")
    reuse = (args.reuse_clean_dir or M6_CLEAN) if stage == 1 else None
    if clean.resolve() == candidates.resolve() or (
        reuse and reuse.resolve() in (clean.resolve(), candidates.resolve())
    ):
        raise ValueError("复用目录、训练分片和候选目录必须不同")
    priors = args.seen_fps or [
        output.parent / f"stage{number}/seen_fps.bin" for number in range(1, stage)
    ]
    seen_path = output / "seen_fps.bin"
    prior_paths = {path.resolve() for path in priors}
    if (
        len(priors) != stage - 1
        or len(prior_paths) != len(priors)
        or seen_path.resolve() in prior_paths
    ):
        raise ValueError("须提供全部前序阶段的独立指纹文件")
    previous = load_seen_fingerprints(priors)
    exclude_paths = args.exclude_jsonl or [Path("data/clean/val.jsonl")]
    excluded, docs = _load_exclusions(exclude_paths, categories)
    index = None if args.no_eval_filter else EvalContaminationIndex.from_eval_dir(args.eval_dir)
    inputs = {
        "recipe": config,
        "exclusions": {str(path): sha256_file(path) for path in exclude_paths},
        "previous": {str(path): sha256_file(path) for path in priors},
        "eval_manifest_sha256": sha256_file(args.eval_dir / "manifest.json") if index else None,
        "reuse_clean_dir": str(reuse.resolve()) if reuse else None,
    }
    stats = {}
    hits_by_suite = Counter(dict.fromkeys(index.suites.values(), 0)) if index else Counter()
    report = {
        "stage": stage,
        "inputs": inputs,
        "categories": stats,
        "previous_count": len(previous),
        "excluded_docs": docs,
        "excluded_fingerprints": len(excluded),
        "exclusion_coverage": "仅覆盖保存的正文、可复算清洗正文和 fingerprint，不含未保存的清洗前原文指纹",
        "eval_contamination_hits_by_suite": hits_by_suite,
        **eval_coverage(index),
        "fallback_transfers": [],
        "splits": {},
    }
    print(
        f"排除集 {docs} 篇，前序 {len(previous)} 篇，M8 索引 "
        f"{report['eval_indexed_items']}/{report['eval_total_items']}",
        flush=True,
    )
    if index is None:
        print("警告：已显式关闭 M8 污染检查", flush=True)
    seen = set()
    shards = {name: (clean / f"{name}.jsonl", candidates / f"{name}.jsonl") for name in categories}
    targets = {
        name: round(config["target_total_mb"] * MB * spec["ratio"])
        for name, spec in categories.items()
    }
    report["train_targets"] = targets.copy()
    audit = output / "stage_audit.json"
    identity = _full_fp(json.dumps(inputs, ensure_ascii=False))
    report["status"] = "collecting"
    _write_json(audit, report)
    pool = None
    try:
        if args.workers > 1 and index is not None:
            pool = ProcessPoolExecutor(
                max_workers=args.workers, initializer=_init_worker, initargs=(index,)
            )
        for name in _collection_order(categories):
            paths = shards[name]
            receipt = paths[0].with_suffix(".done.json")
            cached = reuse / paths[0].name if reuse else None
            if args.resume and receipt.exists():
                result = _restore(paths, receipt, identity, seen, previous, excluded)
                print(f"{name} 续跑校验通过，跳过采集", flush=True)
            else:
                result = _collect(
                    name,
                    config,
                    targets[name],
                    paths,
                    cached,
                    excluded,
                    previous,
                    seen,
                    index,
                    pool,
                )
            stats[name] = result
            hits_by_suite.update(result["eval_contamination_hits_by_suite"])
            gap = result["shortfall_bytes"]
            if gap and result["boundary_skips"] and result["train"]["docs"]:
                result["whole_document_gap_bytes"] = gap
            elif gap:
                recipient = categories[name].get("fallback_category")
                if not recipient:
                    raise RuntimeError(f"{name} 源耗尽，训练净字节不足，缺口 {gap} B")
                targets[recipient] += gap
                report["fallback_transfers"].append({"from": name, "to": recipient, "bytes": gap})
                print(f"{name} 缺口 {gap} B，顺延给 {recipient}", flush=True)
            _write_json(receipt, {"identity": identity, "stats": result})
            identity = _full_fp(identity + name + json.dumps(result["sha256"]))
        splits = {"train": [paths[0] for paths in shards.values()]}
        if config["diag_val_ratio"]:
            diag = output / "val_diag.jsonl"
            _select_diag(diag, categories, shards, stats, int(config["diag_val_max_mb"] * MB))
            splits["val_diag"] = [diag]
        if len(seen) != sum(
            item["train"]["docs"] + item["candidates"]["docs"] for item in stats.values()
        ):
            raise ValueError("已见指纹数与训练、候选文档总数不符")
        for item in stats.values():
            item["kept"] = {
                key: value + item.get("diag", {}).get(key, 0)
                for key, value in item["train"].items()
            }
        with TemporaryDirectory(dir=output) as temporary:
            for split, paths in splits.items():
                staged = Path(temporary) / f"{split}.bin"
                meta = _pack_split(args, paths, staged, index, pool)
                report["splits"][split] = meta
                for name, item in stats.items():
                    expected = item["train" if split == "train" else "diag"]
                    packed = meta["by_category"].get(name, {})
                    if (
                        packed.get("docs", 0) != expected["docs"]
                        or packed.get("utf8_bytes", 0) != expected["bytes"]
                    ):
                        raise ValueError(f"{name} {split} 打包篇数或净字节与采集账本不符")
            for split in splits:
                staged = Path(temporary) / f"{split}.bin"
                pack.publish_pair(
                    staged,
                    staged.with_suffix(".meta.json"),
                    output / staged.name,
                    output / f"{split}.meta.json",
                )
        report["seen_fps"] = write_seen_fingerprints(seen_path, seen)
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        _write_json(audit, report)
    print(f"Stage {stage} 完成，已记录 {len(seen):,} 个指纹，审计：{audit}", flush=True)
    return report


if __name__ == "__main__":
    main()
