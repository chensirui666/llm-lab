"""M4 中文背诵实验。运行 python scripts/run_m4_memorize.py [--text-file 原文.txt]。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

DEFAULT_PASSAGE = (
    "清晨我把一段中文交给语言模型时，只给它布置了一道题：读到这里，下一个词是什么？"
    "我写下两句话。“小船靠近了岸边，船上的人准备下船。”"
    "“小船离开了岸边，船上的人回头张望。”"
    "两句都有“岸边”，可要猜船上的人接下来会做什么，就得看前面写的是“靠近”还是“离开”。"
    "分词器把原文切成小块，给每一块查出编号。相同的小块总能拿到相同的编号。"
    "模型把编号换成向量，再加上位置向量。即使同一个词出现两次，模型也能分清它们各自站在哪里。"
    "接下来，注意力让每个位置从前文挑出有用的线索。"
    "读到“人”的时候，它可以回看小船的动向，却看不到还没写出来的动作。"
    "训练时，我把这串编号抄成两行，第一行去掉末尾，第二行去掉开头。"
    "上下对齐后，每个位置的正下方就是它要猜的答案。"
    "每猜完一轮，我就根据模型给正确答案分配的概率算出损失，再让优化器根据梯度调整参数。"
    "等到损失足够低，我收起第二行，也遮住第一行的大半，只留下开头几个字。"
    "模型每次选出概率最高的编号，接到末尾，再猜下一个。"
    "最后，分词器把整串编号还原成文字。我拿出原文逐字核对，连引号和句号也不放过。"
    "每个字都对上，只能说明模型记住了这段文字。"
    "要看它能否读懂新故事，还得给它一篇从未见过的文章。"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default="configs/model/tiny_15m_classic.yaml")
    parser.add_argument("--tokenizer", default="outputs/tokenizer/tokenizer.json")
    parser.add_argument("--text-file", help="自定义 UTF-8 原文，默认使用内置 500 字短文")
    parser.add_argument("--output-dir", default="outputs/m4_memorize")
    parser.add_argument("--prompt-chars", type=int, default=16, help="提示至少包含的字符数")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--target-loss", type=float, default=0.005, help="触发早停检查的损失阈值")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    args = parser.parse_args(argv)
    for key in ("prompt_chars", "max_steps", "log_interval"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} 必须是正整数")
    for key in ("target_loss", "lr", "grad_clip"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{key.replace('_', '-')} 必须是有限正数")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 必须在 [0, 2**32 - 1] 内")
    return args


def select_prompt_token_count(
    ids: Sequence[int], decode_fn: Callable[[Sequence[int]], str], min_chars: int
) -> int:
    """取达到指定字符数的最短 Token 前缀，至少留一个 Token 给模型续写。"""
    if type(min_chars) is not int or min_chars < 1:
        raise ValueError("min_chars 必须是正整数")
    for k in range(1, len(ids)):
        if len(decode_fn(ids[:k])) >= min_chars:
            return k
    raise ValueError("原文不足以同时满足 --prompt-chars 和至少一个待续写 Token")


def _evaluate(model, runtime, x, y) -> tuple[float, bool]:
    import torch

    from scripts.run_m2_minimal_lm import _checked_loss

    model.eval()
    with torch.inference_mode(), runtime.autocast():
        output = model(x, y)
        return _checked_loss(output.loss), torch.equal(output.logits.argmax(dim=-1), y)


def _train(model, runtime, x, y, args):
    from torch.optim import AdamW

    from scripts.run_m2_minimal_lm import _checked_loss
    from scripts.run_m4_baseline import _update

    optimizer = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = runtime.create_grad_scaler()
    init_loss, _ = _evaluate(model, runtime, x, y)
    print(f"[A] 第 0 步  loss={init_loss:.6f}", flush=True)
    losses = [init_loss]
    start = time.perf_counter()
    for step in range(1, args.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with runtime.autocast():
            loss = model(x, y).loss
        value = _checked_loss(loss)
        # dropout 已关闭，本次更新前的损失对应上一步更新后的权重。
        if step > 1:
            losses.append(value)
        _update(model, loss, optimizer, scaler, args.grad_clip)

        log_due = step % args.log_interval == 0
        if log_due or value < args.target_loss or step == args.max_steps:
            # 用更新后的参数检查全部位置，平均损失很低时仍可能有个别位置猜错。
            final_loss, all_correct = _evaluate(model, runtime, x, y)
            elapsed = time.perf_counter() - start
            done = step == args.max_steps or (final_loss < args.target_loss and all_correct)
            if log_due or done:
                print(
                    f"[B] {step}/{args.max_steps}  loss={final_loss:.6f}  累计 {elapsed:.2f}s",
                    flush=True,
                )
            if done:
                losses.append(final_loss)
                return losses, elapsed


def main() -> None:
    args = parse_args()
    import torch

    from llm_lab.model import ModelConfig
    from llm_lab.utils import detect_runtime, seed_everything
    from scripts.run_m2_minimal_lm import _load_codec, render_ascii_curve
    from scripts.run_m4_baseline import _new_model

    cfg = replace(ModelConfig.from_yaml(args.model_config), dropout=0.0)
    codec, vocab_size = _load_codec(args.tokenizer)
    if cfg.vocab_size != vocab_size:
        raise ValueError("模型和 tokenizer 的 vocab_size 必须一致")
    text = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else DEFAULT_PASSAGE
    ids = codec.encode(text, add_special_tokens=False).ids
    if len(ids) < 2:
        raise ValueError("原文至少需要两个 Token")
    if len(ids) - 1 > cfg.max_seq_len:
        raise ValueError(f"训练序列长度 {len(ids) - 1} 超过 max_seq_len={cfg.max_seq_len}")

    def decode(tokens):
        return codec.decode(tokens, skip_special_tokens=False)

    def decode_prefix(tokens):
        # 字节级分词可能切在汉字中间，解码产生的替代字符不能算作提示字数。
        prefix = decode(tokens)
        return prefix if text.startswith(prefix) else ""

    if decode(ids) != text:
        raise ValueError("分词器无法无损还原原文，请检查输入和 tokenizer")
    # 从整篇编码截取前缀，避免单独编码提示时改变分词边界。
    prompt_len = select_prompt_token_count(ids, decode_prefix, args.prompt_chars)
    prompt_ids = ids[:prompt_len]
    prompt = decode(prompt_ids)
    runtime = detect_runtime(args.device, args.dtype)
    seed_everything(args.seed)
    print(f"[A] {cfg.name}  {runtime.summary()}", flush=True)
    print(f"[A] 原文 {len(text)} 字 / {len(ids)} Token，提示 {prompt!r}", flush=True)
    model = _new_model(cfg, runtime)
    sequence = torch.tensor([ids], dtype=torch.long, device=runtime.device)
    losses, elapsed = _train(model, runtime, sequence[:, :-1], sequence[:, 1:], args)

    model.eval()
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=runtime.device)
    start = time.perf_counter()
    with torch.inference_mode(), runtime.autocast():
        generated = model.generate(
            prompt_tensor, max_new_tokens=len(ids) - prompt_len, temperature=0.0
        )
    generated_ids = generated[0].tolist()
    generation_seconds = time.perf_counter() - start
    generated_text = decode(generated_ids)
    # 提示直接来自原文，准确率只统计模型自己补出的部分。
    matches = sum(a == b for a, b in zip(generated_ids[prompt_len:], ids[prompt_len:]))
    exact_token_match = generated_ids == ids
    exact_text_match = generated_text == text
    within_60s = elapsed < 60
    loss_passed = losses[-1] < 0.01
    summary = {
        "args": vars(args),
        "runtime": runtime.summary(),
        "num_parameters": model.num_parameters(),
        "dropout": cfg.dropout,
        "text_chars": len(text),
        "text_tokens": len(ids),
        "prompt": prompt,
        "prompt_chars": len(prompt),
        "prompt_tokens": prompt_len,
        "init_loss": losses[0],
        "final_loss": losses[-1],
        "train_steps": len(losses) - 1,
        "train_seconds": elapsed,
        "generation_seconds": generation_seconds,
        "exact_token_match": exact_token_match,
        "token_accuracy": matches / (len(ids) - prompt_len),
        "exact_text_match": exact_text_match,
        "within_60s": within_60s,
        "loss_passed": loss_passed,
        "passed": within_60s and loss_passed and exact_token_match and exact_text_match,
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "generated.txt").write_text(generated_text, encoding="utf-8")
    report = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(render_ascii_curve(losses, "Memorization loss"))
    print(report)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]
    main()
