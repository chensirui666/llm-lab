"""在本机体验 V1-M6-base 续写。直接运行进入交互模式，或传入 --prompt "从前有座山"。"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# 命令行和交互调参共用字段、默认值与校验规则。
SAMPLING = {
    "/temp": ("temperature", 0.8, "温度 ≥ 0，0 为贪婪解码"),
    "/topk": ("top_k", 50, "候选数 ≥ 0，0 关闭"),
    "/topp": ("top_p", 0.9, "累积概率在 (0, 1] 内，1 关闭"),
    "/rep": ("repetition_penalty", 1.15, "重复惩罚 > 0，1 关闭"),
    "/len": ("max_new_tokens", 200, "最多生成的 token 数 ≥ 1"),
}
HELP = "\n".join(f"{cmd} <值>  {help_text}" for cmd, (_, _, help_text) in SAMPLING.items())
HELP += "\n/eos on|off  遇到文末是否停止\n/status  查看设置    /help  帮助    /quit 或 /exit  退出"


def _sampling_value(command: str, text: str) -> float | int:
    _, default, hint = SAMPLING[command]
    try:
        value = type(default)(text)
    except ValueError:
        raise argparse.ArgumentTypeError(hint) from None
    if (
        (isinstance(value, float) and not math.isfinite(value))
        or value < 0
        or (command == "/topp" and not 0 < value <= 1)
        or (command in ("/len", "/rep") and value == 0)
    ):
        raise argparse.ArgumentTypeError(hint)
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--weights", default="outputs/v1_m6_base/best_model.pt",
        help="best_model.pt、final_model.pt 或 step_*.pt",
    )
    parser.add_argument(
        "--model-config", default="configs/model/base_64m.yaml", help="权重未内嵌配置时使用"
    )
    parser.add_argument(
        "--tokenizer", default="outputs/tokenizer/tokenizer.json", help="分词器文件或目录"
    )
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--prompt", help="续写一次后退出，省略则进入交互模式")
    for cmd, (name, default, hint) in SAMPLING.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), default=default, type=partial(_sampling_value, cmd),
            help=hint,
        )
    parser.add_argument("--seed", type=int, help="固定采样随机种子")
    parser.add_argument(
        "--stop-on-eos", action=argparse.BooleanOptionalAction, default=True,
        help="遇到 <|endoftext|> 时停止",
    )
    return parser.parse_args(argv)


def apply_repl_command(line: str, args: argparse.Namespace) -> tuple[bool, str]:
    """原地更新本次会话的设置，返回 (是否退出, 提示文本)。"""
    words = line.split()
    cmd = words[0] if words else ""
    if cmd in ("/quit", "/exit", "/help", "/status"):
        if len(words) != 1:
            return False, f"用法：{cmd}"
        if cmd == "/help":
            return False, HELP
        if cmd == "/status":
            settings = [f"{name}={getattr(args, name)}" for name, _, _ in SAMPLING.values()]
            settings.append(f"eos={'on' if args.stop_on_eos else 'off'}")
            settings.append(f"seed={args.seed}")
            return False, "  ".join(settings)
        return True, ""
    if cmd == "/eos":
        if len(words) != 2 or words[1] not in ("on", "off"):
            return False, "用法：/eos on|off"
        args.stop_on_eos = words[1] == "on"
        return False, f"eos={words[1]}"
    if cmd not in SAMPLING:
        return False, f"未知指令 {cmd}，输入 /help 查看帮助"
    name, _, hint = SAMPLING[cmd]
    if len(words) != 2:
        return False, f"用法：{cmd} <值>，{hint}"
    try:
        value = _sampling_value(cmd, words[1])
    except argparse.ArgumentTypeError as exc:
        return False, f"参数无效：{exc}"
    setattr(args, name, value)
    return False, f"{name}={value}"


class IncrementalTextDecoder:
    """ByteLevel BPE 可能把一个汉字拆到多个 token，只重解码尚未收尾的片段。"""

    def __init__(self, codec):
        self.codec = codec
        self.pending: list[int] = []
        self.printed = 0

    def push(self, token_id: int) -> str:
        self.pending.append(token_id)
        text = self.codec.decode(self.pending, skip_special_tokens=False)
        complete = text.rstrip("\ufffd")
        delta = complete[self.printed:].replace("\ufffd", "")
        if complete == text:
            self.flush()
        else:
            # 一个 token 可能同时包含完整前缀和下个字的开头，前缀只打印一次。
            self.printed = len(complete)
        return delta

    def flush(self) -> str:
        """完整字符已即时输出。达到生成上限时丢弃末尾残缺的字节。"""
        self.pending = []
        self.printed = 0
        return ""


def _load(args):
    path = Path(args.weights).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到权重 {path}，请用 --weights 指定本机的 .pt 文件")
    tokenizer_path = Path(args.tokenizer).expanduser()
    if tokenizer_path.is_dir():
        tokenizer_path /= "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"找不到分词器 {tokenizer_path}，请用 --tokenizer 指定文件")

    import torch
    from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

    from llm_lab.model import ModelConfig, ModernLLM
    from llm_lab.tokenizer import EOS_TOKEN, EOS_TOKEN_ID, load_tokenizer
    from llm_lab.utils.device import detect_runtime

    # 映射到 CPU，完整断点中的优化器张量无需读进内存或搬到显存。
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = (
        ModelConfig(**payload["model_config"]) if "model_config" in payload
        else ModelConfig.from_yaml(Path(args.model_config).expanduser())
    )
    tokenizer = load_tokenizer(tokenizer_path)
    codec = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
    vocab = codec.get_vocab()
    if len(vocab) != config.vocab_size:
        raise ValueError(f"分词器词表大小 {len(vocab)} 与模型 {config.vocab_size} 不一致")
    if vocab.get(EOS_TOKEN) != EOS_TOKEN_ID:
        raise ValueError(f"分词器的 {EOS_TOKEN} 必须对应 ID {EOS_TOKEN_ID}")

    runtime = detect_runtime(args.device, args.dtype)
    state = payload["model"]
    consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
    model = ModernLLM(config)
    model.load_state_dict(state, assign=True)
    model.to(device=runtime.device, dtype=runtime.amp_dtype)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    if args.seed is not None:
        torch.manual_seed(args.seed)
    return model.eval(), codec, EOS_TOKEN_ID


def _sample(scores, seen, args) -> int:
    import torch

    if args.repetition_penalty != 1:
        indices = list(seen)
        previous = scores[indices]
        penalty = args.repetition_penalty
        scores[indices] = torch.where(previous < 0, previous * penalty, previous / penalty)
    if args.temperature == 0:
        return scores.argmax().item()

    scores = scores / args.temperature
    indices = None
    if args.top_k:
        scores, indices = scores.topk(min(args.top_k, scores.numel()))
    if args.top_p < 1:
        if indices is None:
            scores, indices = scores.sort(descending=True)
        cumulative = scores.softmax(dim=0).cumsum(dim=0)
        # 由前一项的累积概率决定是否剔除，保留首个达到或越过阈值的候选。
        scores[1:].masked_fill_(cumulative[:-1] >= args.top_p, -math.inf)
    choice = torch.multinomial(scores.softmax(dim=0), 1)
    return choice.item() if indices is None else indices[choice].item()


def _stream(model, codec, eos_id, args, prompt):
    import torch

    history = list(codec.encode(prompt, add_special_tokens=False).ids) or [eos_id]
    seen = set(history)
    decoder = IncrementalTextDecoder(codec)
    device = model.embed_tokens.weight.device
    started = time.perf_counter()
    with torch.inference_mode():
        for count in range(1, args.max_new_tokens + 1):
            window = history[-model.config.max_seq_len:]
            inputs = torch.tensor([window], dtype=torch.long, device=device)
            # 只把末位词表分数交给 CPU 采样，避免 MPS 上多次小算子调度。
            scores = model(inputs).logits[0, -1].to(device="cpu", dtype=torch.float32)
            token = _sample(scores, seen, args)
            if args.stop_on_eos and token == eos_id:
                break
            history.append(token)
            seen.add(token)
            if text := decoder.push(token):
                print(text, end="", flush=True)
    elapsed = time.perf_counter() - started
    print(decoder.flush(), flush=True)
    print(f"[生成 {count} tokens · {count / elapsed:.1f} tok/s]", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        model, codec, eos_id = _load(args)
        if args.prompt is not None:
            print(args.prompt, end="", flush=True)
            _stream(model, codec, eos_id, args, args.prompt)
            return
        weight = model.embed_tokens.weight
        print(f"V1-M6-base · {weight.device} · {weight.dtype}  输入开头续写，/help 查看指令")
        while True:
            line = input("开头> ")
            if line.startswith("/"):
                done, message = apply_repl_command(line, args)
                if done:
                    return
                print(message)
            elif line:
                _stream(model, codec, eos_id, args, line)
    except (EOFError, KeyboardInterrupt):
        print()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
