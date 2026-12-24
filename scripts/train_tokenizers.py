"""M1 Step 5：在相同的 clean JSONL 正文上逐档训练 ByteLevel BPE。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from llm_lab.tokenizer import save_tokenizer, train_bpe_tokenizer


@dataclass
class TrainingCorpus:
    path: Path
    docs: int = 0
    utf8_bytes: int = 0
    sha256: str = ""

    def texts(self) -> Iterator[str]:
        digest = hashlib.sha256()
        with self.path.open("rb") as stream:
            for line_no, line in enumerate(stream, 1):
                digest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise TypeError(f"{self.path}:{line_no} 缺少字符串 text")
                text = row["text"]
                self.docs += 1
                self.utf8_bytes += len(text.encode("utf-8"))
                yield text
        if not self.docs:
            raise ValueError(f"{self.path} 没有文档")
        self.sha256 = digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/clean/train.jsonl"))
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[6400, 8192, 16384])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/m1_tokenizers"))
    args = parser.parse_args()
    if len(set(args.vocab_sizes)) != len(args.vocab_sizes):
        parser.error("--vocab-sizes 不可重复")

    expected_digest = None
    for size in args.vocab_sizes:
        directory = args.output_dir / f"bpe_{size}"
        corpus = TrainingCorpus(args.train)
        print(f"开始训练 bpe_{size}，输入 {args.train}", flush=True)
        start = perf_counter()
        trained = train_bpe_tokenizer(corpus.texts(), vocab_size=size)
        elapsed = perf_counter() - start
        if expected_digest is not None and corpus.sha256 != expected_digest:
            raise RuntimeError(f"{args.train} 在训练期间发生变化，停止保存 bpe_{size}")
        expected_digest = corpus.sha256
        save_tokenizer(trained, directory)
        meta = {
            "vocab_size": size,
            "trainer_version": trained.trainer_version,
            "train_path": str(args.train),
            "train_sha256": corpus.sha256,
            "docs": corpus.docs,
            "utf8_bytes": corpus.utf8_bytes,
            "elapsed_seconds": round(elapsed, 4),
        }
        (directory / "train_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"已保存 {directory}，{corpus.docs} 篇，{corpus.utf8_bytes} 字节，"
              f"耗时 {elapsed:.2f} 秒", flush=True)


if __name__ == "__main__":
    main()
