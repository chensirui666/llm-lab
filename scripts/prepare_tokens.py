"""M1 Step 6：冻结定稿词表，依次打包训练集和验证集。"""

import argparse
from pathlib import Path

from llm_lab.data.pack import freeze_tokenizer, pack_jsonl_to_bin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tokenizer", type=Path, default=Path("outputs/m1_tokenizers/bpe_12288"))
    parser.add_argument("--frozen-dir", type=Path, default=Path("outputs/tokenizer"))
    parser.add_argument("--train", type=Path, default=Path("data/clean/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/clean/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/tokens"))
    parser.add_argument("--skip-freeze", action="store_true", help="直接使用已冻结的词表")
    args = parser.parse_args()

    if not args.skip_freeze:
        freeze_tokenizer(args.source_tokenizer, args.frozen_dir)
    tokenizer = args.frozen_dir / "tokenizer.json"
    print(f"使用冻结词表 {tokenizer}", flush=True)
    for split, source in (("train", args.train), ("val", args.val)):
        output = args.output_dir / f"{split}.bin"
        meta = pack_jsonl_to_bin(source, tokenizer, output)
        print(
            f"{output}  {meta['docs']:,} 篇，{meta['total_tokens']:,} Token（含 EOS），"
            f"{output.stat().st_size:,} 字节，{meta['bytes_per_token']:.3f} B/Token\n"
            f"  vocab_size={meta['vocab_size']}  SHA-256={meta['tokenizer_sha256']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
