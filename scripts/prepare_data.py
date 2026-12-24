"""M1 阶段 1：匿名探活、流式拉取、全局去重与两桶切分。"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from llm_lab.data.clean import MIN_CHARS, assign_split, clean_unique
from llm_lab.data.download import probe_sources, sample_stream

MB = 1_000_000
SPLITS = ("train", "val")


def load_recipe(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    categories = config["categories"]
    if not math.isclose(sum(spec["ratio"] for spec in categories.values()), 1):
        raise ValueError("领域配比之和必须为 1")
    for name, spec in categories.items():
        if spec["ratio"] <= 0 or spec["kind"] not in MIN_CHARS or not spec["sources"]:
            raise ValueError(f"无效的领域配置 {name}")
        if not all(isinstance(s["path"], str) for s in spec["sources"]):
            raise ValueError(f"{name} 的分片路径必须是字符串")
    if not (
        config["target_total_mb"] > 0
        and config["raw_oversample_factor"] >= 1
        and config["shuffle_buffer_size"] > 0
        and 0 <= config["val_ratio"] <= 1
    ):
        raise ValueError("无效的预算、缓冲区或切分比例")
    return config


def _counts():
    return {"docs": 0, "bytes": 0}


def _record(counts, size):
    counts["docs"] += 1
    counts["bytes"] += size


def _write(file, row):
    file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _download(stream, output, name, kind, source, config, limit):
    rows = sample_stream(stream, config["seed"], config["shuffle_buffer_size"], limit)
    for text in rows:
        row = {"text": text, "category": name, "kind": kind, "source": source}
        _write(output, row)
        yield row


def _process(rows, outputs, seen, name, spec, config, target):
    stats = {key: _counts() for key in ("raw", "kept", *SPLITS)}
    stats.update(target_bytes=target, rejected=Counter(), samples=[])
    rng = random.Random(config["seed"])
    for row in rows:
        if row["category"] != name or row["kind"] != spec["kind"]:
            raise ValueError(f"原始数据与配方不符 {name}")
        if stats.setdefault("source", row["source"]) != row["source"]:
            raise ValueError(f"同一领域混入多个数据源 {name}")
        _record(stats["raw"], len(row["text"].encode("utf-8")))
        text, key = clean_unique(row["text"], row["kind"], row["source"], seen)
        if text is None:
            stats["rejected"][key] += 1
            continue
        split = assign_split(key, config["val_ratio"])
        _write(outputs[split], {**row, "text": text, "fingerprint": key})
        size = len(text.encode("utf-8"))
        _record(stats[split], size)
        _record(stats["kept"], size)
        # 蓄水池抽样，只保留两条短片段，不缓存整个语料。
        samples = stats["samples"]
        if len(samples) < 2:
            samples.append(text[:260])
        else:
            index = rng.randrange(stats["kept"]["docs"])
            if index < 2:
                samples[index] = text[:260]
        if stats["kept"]["bytes"] >= target:
            break
    if not stats["kept"]["docs"]:
        raise ValueError(f"{name} 无可用文档")
    return stats


def prepare(config: dict, root: Path, *, skip_download=False, probe_only=False) -> dict:
    raw, clean = root / "raw", root / "clean"
    report_path = clean / "clean_report.json"
    categories = config["categories"]
    if skip_download:
        probes = {}
        if report_path.exists():
            probes = json.loads(report_path.read_text(encoding="utf-8"))["probes"]
    else:
        probes, streams = probe_sources(config)
        missing = categories.keys() - streams.keys()
        if missing:
            raise RuntimeError(f"没有可用上游 {sorted(missing)}，探活结果 {probes}")
        if probe_only:
            return probes

    report = {"config": config, "probes": probes, "categories": {}}
    seen = set()
    raw.mkdir(parents=True, exist_ok=True)
    clean.mkdir(parents=True, exist_ok=True)
    # 全部领域成功后再替换旧产物，中途断网不会覆盖已验收的桶。
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        with ExitStack() as stack:
            outputs = {
                key: stack.enter_context((stage / f"{key}.jsonl").open("w", encoding="utf-8"))
                for key in SPLITS
            }
            for name, spec in categories.items():
                target = round(config["target_total_mb"] * MB * spec["ratio"])
                filename = f"{name}.jsonl"
                print(f"处理 {name}，净目标 {target / MB:.3f} MB", flush=True)
                if skip_download:
                    file = stack.enter_context((raw / filename).open(encoding="utf-8"))
                    rows = map(json.loads, file)
                else:
                    hit = next(p for p in probes[name] if p.get("selected"))
                    file = stack.enter_context((stage / filename).open("w", encoding="utf-8"))
                    limit = round(target * config["raw_oversample_factor"])
                    rows = _download(
                        streams[name], file, name, spec["kind"], hit["repo"], config, limit
                    )
                stats = _process(rows, outputs, seen, name, spec, config, target)
                report["categories"][name] = stats
                print(name, stats["kept"], dict(stats["rejected"]), flush=True)

        groups = list(report["categories"].values())
        totals = {
            key: {k: sum(g[key][k] for g in groups) for k in _counts()}
            for key in ("raw", "kept", *SPLITS)
        }
        report["totals"] = totals
        totals["rejected"] = sum((g["rejected"] for g in groups), Counter())
        for group in [*groups, totals]:
            group["loss_ratio"] = 1 - group["kept"]["bytes"] / group["raw"]["bytes"]
            for key in ("raw", "kept", *SPLITS):
                group[key]["mb"] = group[key]["bytes"] / MB
            group["actual_ratio"] = group["kept"]["bytes"] / totals["kept"]["bytes"]
            for split in SPLITS:
                group[split]["ratio"] = group[split]["bytes"] / group["kept"]["bytes"]
                group[split]["doc_ratio"] = group[split]["docs"] / group["kept"]["docs"]
        (stage / report_path.name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if not skip_download:
            for name in categories:
                (stage / f"{name}.jsonl").replace(raw / f"{name}.jsonl")
        for split in SPLITS:
            (stage / f"{split}.jsonl").replace(clean / f"{split}.jsonl")
        (stage / report_path.name).replace(report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/pretrain_mix.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe-only", action="store_true", help="只探测各源首条，不写入语料")
    mode.add_argument("--skip-download", action="store_true", help="离线复用 data/raw 下的语料")
    args = parser.parse_args()
    report = prepare(
        load_recipe(args.config),
        Path("data"),
        skip_download=args.skip_download,
        probe_only=args.probe_only,
    )
    print(json.dumps(report if args.probe_only else report["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
