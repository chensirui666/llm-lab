r"""导出 M2 共享表和默认句的离线前向结果，不训练模型。

仓库根目录执行：
  python scripts/export_m2_visualization.py
  python scripts/export_m2_visualization.py --seed 42 --update-page
  python scripts/export_m2_visualization.py --checkpoint run/minimal_lm.pt \
      --step 500 --seed 42 --source '独立重跑 · run/minimal_lm.pt' --update-page

默认使用 CPU FP32、seed=42 的第 0 步。检查点支持原始 state_dict 或含 model、
step、seed、source 的字典。缺少步数或种子时用 --step 和 --seed 补充。
默认只写 outputs/m2_visualization 中的 weights.js 与 fallback.js。换权重时传入
--update-page 同步页面内置的八列示例，否则旧页面发现权重版本不一致会退回旧示例。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import sys
from base64 import b64encode
from pathlib import Path
from tempfile import NamedTemporaryFile

TOKENIZER_SHA = "2d33f6f7a0f750582e467e49f1034d97b9efcab8ae8b8072b57465e50baeb7fe"
SENTENCE = "我喜欢猫，你喜欢狗。"
SHAPE = (12288, 768)
DEFAULT_PAGE = Path("docs/M2-minimal-lm/m2_architecture_3d.html")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--step", type=int, help="检查点训练步数")
    parser.add_argument("--seed", type=int, help="初始化默认 42，检查点优先采用文件内记录")
    parser.add_argument("--source", help="检查点的来源说明，默认为相对路径")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--update-page",
        type=Path,
        nargs="?",
        const=DEFAULT_PAGE,
        help=f"仅更新 HTML 中唯一的备用数据行，默认页面为 {DEFAULT_PAGE}",
    )
    args = parser.parse_args()
    if args.checkpoint is None and (args.step not in (None, 0) or args.source):
        parser.error("初始化模型只能标注第 0 步，不可指定检查点来源")
    return args


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fp32(tensor):
    return tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()


def script(name, data):
    """普通脚本支持 file: 离线加载，且来源说明不会提前闭合 script。"""
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return (
        b"window."
        + name.encode("ascii")
        + b"="
        + raw.replace("<", r"\u003c").encode("ascii")
        + b";\n"
    )


def write_atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            if path.exists():
                staged.chmod(stat.S_IMODE(path.stat().st_mode))
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def check_destinations(inputs, destinations):
    used = set()
    for path in destinations:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"输出路径不是普通文件：{path}")
        if path.resolve() in used or any(path.exists() and path.samefile(src) for src in inputs):
            raise ValueError(f"不得覆盖输入文件或复用输出路径：{path}")
        used.add(path.resolve())


def locate_fallback(html):
    pattern = rb"(?m)^[ \t]*(window\.M2_FALLBACK=\{[^\r\n]*\};)[ \t]*\r?$"
    match = re.search(pattern, html)
    if not match or html.count(b"window.M2_FALLBACK=") != 1:
        raise ValueError("页面需要唯一且独占一行的 window.M2_FALLBACK={...};")
    previous = json.loads(match[1].split(b"=", 1)[1][:-1])
    if not {"meta", "rowIds", "rows", "logits"} <= previous.keys():
        raise ValueError("页面备用数据格式不符")
    return match.span(1)


def make_model(args, cfg):
    import torch

    from llm_lab.model import MinimalLM

    state = None
    source = "MinimalLM · base_64m · CPU 初始化"
    step, seed, checkpoint_sha = 0, args.seed, None
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        if ckpt.get("config", cfg.to_dict()) != cfg.to_dict():
            raise ValueError("检查点与 base_64m 配置不一致")
        if ckpt.get("tokenizer_sha256", TOKENIZER_SHA) != TOKENIZER_SHA:
            raise ValueError("检查点词表与 M1 不一致")
        step = ckpt.get("step", args.step)
        seed = ckpt.get("seed", args.seed)
        if type(step) is not int or step < 0 or args.step not in (None, step):
            raise ValueError("检查点步数缺失或冲突，请核对 --step")
        if type(seed) is not int or args.seed not in (None, seed):
            raise ValueError("检查点种子缺失或冲突，请核对 --seed")
        source = args.source or ckpt.get("source") or str(args.checkpoint)
        checkpoint_sha = digest(args.checkpoint)
        E, W = state["embed_tokens.weight"], state["lm_head.weight"]
        if E.dtype != torch.float32 or W.dtype != torch.float32 or not torch.equal(E, W):
            raise ValueError("需要相同的 FP32 嵌入与输出权重")
    elif seed is None:
        seed = 42

    torch.manual_seed(seed)
    model = MinimalLM(cfg).cpu().float().eval()
    if state is not None:
        model.load_state_dict(state, strict=True)
    E = model.embed_tokens.weight
    if E is not model.lm_head.weight or tuple(E.shape) != SHAPE or not torch.isfinite(E).all():
        raise ValueError("共享权重、形状或有限性校验失败")
    meta = {
        "step": step,
        "seed": seed,
        "source": source,
        "checkpointSha256": checkpoint_sha,
        "model": "MinimalLM",
        "config": cfg.name,
        "precision": "FP32",
        "device": "cpu",
        "shape": SHAPE,
        "torchVersion": str(torch.__version__),
        "tokenizerSha256": TOKENIZER_SHA,
    }
    return model, meta


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    if not (root / "src/llm_lab").is_dir():
        root = Path.cwd()
    tok_path = root / "outputs/tokenizer/tokenizer.json"
    cfg_file = root / "configs/model/base_64m.yaml"
    output = args.output_dir or root / "outputs/m2_visualization"
    page = root / DEFAULT_PAGE if args.update_page == DEFAULT_PAGE else args.update_page
    weights, fallback_js = output / "weights.js", output / "fallback.js"
    sources = [tok_path, cfg_file, Path(__file__)]
    if args.checkpoint:
        sources.append(args.checkpoint)
    check_destinations(sources, [weights, fallback_js] + ([page] if page else []))
    if page:
        original = page.read_bytes()
        start, end = locate_fallback(original)

    sys.path.insert(0, str(root / "src"))
    import torch

    from llm_lab.model import ModelConfig
    from llm_lab.tokenizer import load_tokenizer

    if digest(tok_path) != TOKENIZER_SHA:
        raise ValueError("当前词表与页面内置的 M1 冻结词表不一致")
    tok = load_tokenizer(tok_path)
    codec = tok.compile() if hasattr(tok, "compile") else tok
    ids = codec.encode(SENTENCE, add_special_tokens=False).ids
    if list(ids) != [657, 5610, 8481, 273, 2471, 5610, 10989, 279]:
        raise ValueError("默认句编号与冻结示例不一致")

    cfg = ModelConfig.from_yaml(cfg_file)
    torch.set_float32_matmul_precision("highest")
    model, meta = make_model(args, cfg)
    E = model.embed_tokens.weight
    raw = fp32(E)
    meta.update(
        sha256=hashlib.sha256(raw).hexdigest(),
        configSha256=digest(cfg_file),
        sentence=SENTENCE,
        ids=list(ids),
    )
    with torch.inference_mode():
        logits = model(torch.tensor([ids], dtype=torch.long)).logits[0]
        if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise ValueError("默认句前向结果应为有限 FP32")
        if not torch.equal(logits[1], logits[5]):
            raise ValueError("默认句两处 5610 的 logits 不一致")
        # 稳定排序让同分候选优先采用较小的 ID，与浏览器的排序规则一致。
        top = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :10]
        row_ids = sorted(set(ids) | set(top.flatten().tolist()))
        fallback = {
            "meta": meta,
            "rowIds": row_ids,
            "rows": b64encode(fp32(E[row_ids])).decode("ascii"),
            "logits": b64encode(fp32(logits)).decode("ascii"),
        }

    output.mkdir(parents=True, exist_ok=True)
    # 分块解码，浏览器无需同时建立整张表的中间二进制字符串。
    chunk = 256 * SHAPE[1] * 4
    parts = [b64encode(raw[i : i + chunk]).decode("ascii") for i in range(0, len(raw), chunk)]
    line = script("M2_FALLBACK", fallback)
    write_atomic(weights, script("M2_WEIGHTS", {"meta": meta, "parts": parts}))
    write_atomic(fallback_js, line)
    if page:
        if page.read_bytes() != original:
            raise RuntimeError("导出过程中页面发生变化，已保留当前 HTML，请重新执行")
        write_atomic(page, original[:start] + line.rstrip(b"\n") + original[end:])
        print(f"已同步页面备用数据 {page}")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"导出至 {output}，备用数据包含 {len(row_ids)} 行权重和 {len(ids)} 列完整 logits")


if __name__ == "__main__":
    main()
