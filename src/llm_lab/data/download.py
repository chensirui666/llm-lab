"""匿名 HTTP 分段读取 HF 数据集。只列当前目录的一页，只解码所需正文列。"""

from __future__ import annotations

import io
import json
import random
import re
import ssl
import time
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from itertools import chain
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

_HUB = "https://huggingface.co"
PARQUET_BUFFER_SIZE = 8 * 1024**2
PARQUET_BATCH_SIZE = 1024
_TLS = ssl.create_default_context()
if not _TLS.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
    _TLS.load_verify_locations("/etc/ssl/cert.pem")


def _get(url: str, start: int = 0, length: int = 0) -> tuple[bytes, str]:
    """不使用本机 HF 凭据。拒绝忽略 Range 的整片响应，临时故障重试。"""
    headers = {"Range": f"bytes={start}-{start + length - 1}"} if length else {}
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), context=_TLS, timeout=45) as response:
                if length:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(f"bytes {start}-"):
                        raise ValueError(f"服务器未按范围返回数据 ({response.status})")
                    return response.read(), content_range.split("/")[-1]
                return response.read(), response.headers.get("Link", "")
        except (OSError, HTTPException) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt == 2:
                raise
            time.sleep(2**attempt)


class _RangeFile(io.RawIOBase):
    """提供 PyArrow 所需的随机访问接口，避免缓存整个 Parquet 行组。"""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, size=-1):
        remaining = self.size - self.pos
        length = remaining if size < 0 else min(size, remaining)
        if length <= 0:
            return b""
        data, total = _get(self.url, self.pos, length)
        if len(data) != length or int(total) != self.size:
            raise OSError("分片长度变化或响应不完整")
        self.pos += length
        return data


def _shards(source: dict, seed: int) -> Iterator[dict]:
    url = f"{_HUB}/api/datasets/{source['repo']}/tree/main/{source['path']}?limit=100"
    rng = random.Random(seed)
    while url:
        body, link = _get(url)
        shards = [item for item in json.loads(body) if item["path"].endswith(".parquet")]
        rng.shuffle(shards)
        yield from shards
        next_page = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = next_page[1] if next_page else ""


def _json_lines(url: str) -> Iterator[dict]:
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if url.endswith(".gz") else None
    offset, pending = 0, b""
    while True:
        block, total = _get(url, offset, 1024**2)
        offset += len(block)
        if decoder:
            block = decoder.decompress(block)
        lines = (pending + block).split(b"\n")
        pending = lines.pop()
        if offset == int(total) and pending:
            lines.append(pending)
        for line in lines:
            if line.strip():
                yield json.loads(line)
        if offset >= int(total):
            break


def _texts(info: dict, seed: int) -> Iterator[str]:
    base = f"{_HUB}/datasets/{info['repo']}/resolve/main"
    if info["path"].endswith((".json", ".json.gz")):
        for row in _json_lines(f"{base}/{info['path']}"):
            if "sections" in row:
                info["field"] = "summary + sections[].content"
                yield "\n".join([row["summary"], *(s["content"] for s in row["sections"])])
            else:
                info["field"] = "content"
                yield row["content"]
        return

    import pyarrow.parquet as pq

    for shard in _shards(info, seed):
        info.setdefault("shards", []).append(shard["path"])
        with _RangeFile(f"{base}/{shard['path']}", shard["size"]) as stream:
            reader = pq.ParquetFile(stream, buffer_size=PARQUET_BUFFER_SIZE, pre_buffer=False)
            names = reader.schema_arrow.names
            fields = [key for key in ("text", "content", "code") if key in names]
            if not fields and {"problem", "solution"} <= set(names):
                fields = ["problem", "solution"]
            else:
                fields = fields[:1]
            if not fields:
                raise ValueError(f"找不到正文字段 {names}")
            info["field"] = " + ".join(fields)
            for batch in reader.iter_batches(
                batch_size=PARQUET_BATCH_SIZE, columns=fields, use_threads=False
            ):
                for row in batch.to_pylist():
                    yield "\n".join(row[key] or "" for key in fields)


def _probe(source: dict, seed: int) -> tuple[dict, Iterator[str] | None]:
    info = dict(source)
    try:
        rows = _texts(info, seed)
        first = next(rows, None)
        if not isinstance(first, str) or not first.strip():
            raise ValueError("未找到分片或首条正文为空")
    except (OSError, HTTPException, ValueError, KeyError, TypeError, zlib.error) as exc:
        info.update(status="failed", error=str(exc))
        print(f"探活失败 {info['repo']} {info['path']} {exc}", flush=True)
        return info, None
    info["status"] = "ok"
    print(f"探活成功 {info['repo']} {info['path']} {info.get('field', 'text')}", flush=True)
    return info, chain([first], rows)


def probe_category_sources(config: dict) -> tuple[dict, dict]:
    """并行探测全部来源。每个领域按配方顺序保留所有探测记录与所有成功流（含首篇）。"""
    categories = config["categories"]
    probes = {name: [] for name in categories}
    streams = {name: [] for name in categories}
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs = [
            (name, pool.submit(_probe, source, config["seed"]))
            for name, spec in categories.items()
            for source in spec["sources"]
        ]
        for name, job in jobs:
            info, rows = job.result()
            probes[name].append(info)
            if rows is not None:
                streams[name].append(rows)
    return probes, streams


def probe_sources(config: dict) -> tuple[dict, dict]:
    """M1 每个领域只选择首个可用源，省略无可用源的领域。"""
    probes, available = probe_category_sources(config)
    streams = {}
    for name, rows in available.items():
        if rows:
            first = next(p for p in probes[name] if p["status"] == "ok")
            first["selected"] = True
            streams[name] = rows[0]
    return probes, streams


def iter_category_texts(
    probes: list[dict], streams: list[Iterator[str]], seed: int, buffer_size: int
) -> Iterator[tuple[str, str]]:
    """逐源打乱。仅当消费方仍需要数据且上个源自然耗尽时，才继续读取备源。"""
    available = (p["repo"] for p in probes if p["status"] == "ok")
    previous = None
    for repo, rows in zip(available, streams, strict=True):
        if previous is not None:
            print(f"主用源 {previous} 已耗尽，切换备源 {repo}", flush=True)
        shuffled = rows if buffer_size == 1 else _shuffle(rows, seed, buffer_size, raw_limit=None)
        for text in shuffled:
            yield repo, text
        previous = repo


def sample_stream(
    rows: Iterator[str], seed: int, buffer_size: int, raw_limit: int
) -> Iterator[str]:
    """固定种子缓冲打乱。预读也受原始字节上限约束，不截断文档。"""
    yield from _shuffle(rows, seed, buffer_size, raw_limit)


def _shuffle(
    rows: Iterator[str], seed: int, buffer_size: int, raw_limit: int | None
) -> Iterator[str]:
    rng = random.Random(seed)
    buffer = []
    for text in rows:
        if raw_limit is not None:
            size = len(text.encode("utf-8"))
            if size > raw_limit:
                break
            raw_limit -= size
        if len(buffer) < buffer_size:
            buffer.append(text)
        else:
            index = rng.randrange(buffer_size)
            yield buffer[index]
            buffer[index] = text
        if raw_limit == 0:
            break
    rng.shuffle(buffer)
    yield from buffer
