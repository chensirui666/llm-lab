"""M4 背诵、基线的命令行与训练辅助逻辑，纯 Python 离线验证。"""

import math
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
memorize = run_path(str(SCRIPTS / "run_m4_memorize.py"))
baseline = run_path(str(SCRIPTS / "run_m4_baseline.py"))
select_prompt_token_count = memorize["select_prompt_token_count"]
compute_lr = baseline["compute_lr"]


def test_common_defaults() -> None:
    for runner in (memorize, baseline):
        args = runner["parse_args"]([])
        assert args.model_config == "configs/model/tiny_15m_classic.yaml"
        assert args.tokenizer == "outputs/tokenizer/tokenizer.json"
        assert args.lr == 1e-3
        assert args.grad_clip == 1.0
        assert args.seed == 42
        assert args.device == args.dtype == "auto"


def test_memorize_defaults() -> None:
    args = memorize["parse_args"]([])
    assert args.text_file is None
    assert args.output_dir == "outputs/m4_memorize"
    assert args.prompt_chars == 16
    assert args.max_steps == 400
    assert args.target_loss == 0.005
    assert args.log_interval == 20
    passage = memorize["DEFAULT_PASSAGE"]
    assert 480 <= len(passage) <= 550
    assert any("\u4e00" <= char <= "\u9fff" for char in passage)


@pytest.mark.parametrize(
    "arg",
    [
        "--prompt-chars=0",
        "--max-steps=-1",
        "--log-interval=0",
        "--target-loss=0",
        "--target-loss=nan",
        "--lr=0",
        "--lr=inf",
        "--grad-clip=0",
        "--grad-clip=nan",
        "--seed=-1",
    ],
)
def test_memorize_invalid_args(arg: str) -> None:
    with pytest.raises(SystemExit) as exc:
        memorize["parse_args"]([arg])
    assert exc.value.code == 2


def test_prompt_uses_shortest_token_prefix() -> None:
    # 第 3 个字落在双字 Token 内，提示必须包含整个 Token，并给续写留位置。
    tokens = ["春风", "吹过", "小", "河"]
    ids = [0, 1, 2, 3]

    def decode(prefix: list[int]) -> str:
        return "".join(tokens[i] for i in prefix)

    assert select_prompt_token_count(ids, decode, 2) == 1
    assert select_prompt_token_count(ids, decode, 3) == 2
    assert select_prompt_token_count(ids, decode, 5) == 3


@pytest.mark.parametrize(
    ("ids", "min_chars"), [([], 1), ([1], 1), ([1, 2], 0), ([1, 2], -1), ([1, 2], 2)]
)
def test_prompt_rejects_invalid_or_exhausted_prefix(ids: list[int], min_chars: int) -> None:
    with pytest.raises(ValueError):
        select_prompt_token_count(ids, lambda prefix: "字" * len(prefix), min_chars)


def test_baseline_defaults() -> None:
    args = baseline["parse_args"]([])
    assert args.train_bin == "data/tokens/train.bin"
    assert args.val_bin == "data/tokens/val.bin"
    assert args.val_meta == "data/tokens/val.meta.json"
    assert args.output_dir == "outputs/m4_baseline"
    assert args.run_name == "m4_classic_tiny15m"
    assert args.seq_len == 256
    assert args.batch_size == 16
    assert args.train_steps == 1000
    assert args.eval_interval == 200
    assert args.eval_batches == 0
    assert args.min_lr == 1e-4
    assert args.warmup_steps == 50
    assert args.weight_decay == 0.1
    assert args.sample_tokens == 50
    assert not args.swanlab and not args.wandb
    assert args.swanlab_project == "llm-lab"
    assert args.swanlab_mode is None
    assert not hasattr(args, "overfit_steps") and not hasattr(args, "overfit_lr")


@pytest.mark.parametrize(
    "arg",
    [
        "--seq-len=0",
        "--batch-size=-1",
        "--train-steps=0",
        "--eval-interval=0",
        "--eval-batches=-1",
        "--warmup-steps=-1",
        "--lr=0",
        "--lr=inf",
        "--min-lr=0.002",
        "--min-lr=-1",
        "--min-lr=nan",
        "--weight-decay=-1",
        "--weight-decay=inf",
        "--grad-clip=0",
        "--grad-clip=nan",
        "--sample-tokens=0",
        "--seed=4294967296",
    ],
)
def test_baseline_invalid_args(arg: str) -> None:
    with pytest.raises(SystemExit) as exc:
        baseline["parse_args"]([arg])
    assert exc.value.code == 2


def test_warmup_and_cosine_decay() -> None:
    def lr(step: int) -> float:
        return compute_lr(step, 10, 1e-3, 1e-4, 4)

    assert lr(1) == pytest.approx(2.5e-4)
    assert lr(3) == pytest.approx(7.5e-4)
    assert lr(4) == 1e-3
    # 衰减进度 1/3 时余弦系数为 3/4，单测中点无法区分余弦和线性。
    assert lr(6) == pytest.approx(7.75e-4)
    assert lr(7) == pytest.approx(5.5e-4)
    assert lr(10) == 1e-4


def test_lr_without_warmup() -> None:
    assert compute_lr(1, 5, 1e-3, 1e-4, 0) == 1e-3
    assert compute_lr(3, 5, 1e-3, 1e-4, 0) == pytest.approx(5.5e-4)
    assert compute_lr(5, 5, 1e-3, 1e-4, 0) == 1e-4
    assert compute_lr(1, 1, 1e-3, 1e-4, 0) == 1e-4


@pytest.mark.parametrize("warmup", [3, 5])
def test_lr_only_warmup(warmup: int) -> None:
    for step in range(1, 4):
        assert compute_lr(step, 3, 1e-3, 1e-4, warmup) == pytest.approx(1e-3 * step / warmup)


@pytest.mark.parametrize(
    "args",
    [
        (0, 10, 1, 0, 2),
        (11, 10, 1, 0, 2),
        (1, 0, 1, 0, 0),
        (1, 10, 1, 0, -1),
        (1, 10, 0, 0, 2),
        (1, 10, 1, -1, 2),
        (1, 10, 1, 2, 2),
        (1, 10, math.inf, 0, 2),
        (1, 10, 1, math.nan, 2),
    ],
)
def test_lr_invalid_args(args: tuple) -> None:
    with pytest.raises(ValueError):
        compute_lr(*args)


def test_param_groups() -> None:
    # 属性相同的独立矩阵都要保留，共享的同一对象只计一次。
    tied = SimpleNamespace(ndim=2, requires_grad=True)
    other = SimpleNamespace(ndim=2, requires_grad=True)
    tensor = SimpleNamespace(ndim=3, requires_grad=True)
    bias = SimpleNamespace(ndim=1, requires_grad=True)
    frozen = SimpleNamespace(ndim=2, requires_grad=False)
    model = SimpleNamespace(parameters=lambda: iter([tied, bias, other, frozen, tensor, tied]))
    groups = baseline["build_param_groups"](model, 0.2)
    actual = [(id(p), group["weight_decay"]) for group in groups for p in group["params"]]
    expected = [(id(tied), 0.2), (id(other), 0.2), (id(tensor), 0.2), (id(bias), 0.0)]
    assert sorted(actual) == sorted(expected)


def test_baseline_bpb() -> None:
    get_bytes_per_token = baseline["get_bytes_per_token"]
    bpt = get_bytes_per_token({"utf8_bytes": 2_341_817, "total_tokens": 723_606})
    assert bpt == pytest.approx(3.236315)
    assert baseline["compute_bpb"](math.log(12288), bpt) == pytest.approx(4.1977, abs=1e-4)
    assert get_bytes_per_token({"bytes_per_token": 3.2, "utf8_bytes": 10, "total_tokens": 3}) == 3.2
    with pytest.raises(ValueError):
        baseline["compute_bpb"](1, 0)


def test_baseline_eval_indices() -> None:
    select = baseline["select_eval_indices"]
    assert select(9, 5) == [0, 2, 4, 6, 8]
    assert select(5, 1) == [2]
    assert select(3, 5) == [0, 1, 2]


def test_baseline_curve() -> None:
    points = {"train": [(1, 9.3), (2, 8.7)], "val": [(0, 9.4), (2, 8.9)]}
    chart = baseline["render_ascii_curve"](points, "Loss", ref_line=9.42)
    assert all(label in chart for label in ("Loss", "train", "val", "9.42"))
