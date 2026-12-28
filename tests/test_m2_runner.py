"""M2 指标、终端曲线与可选日志后端，纯 Python 离线验证。"""

import json
import math
import sys
from itertools import pairwise
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

ROOT = Path(__file__).resolve().parents[1]
# 避免经 utils/__init__.py 加载设备和训练依赖。
MetricLogger = run_path(str(ROOT / "src/llm_lab/utils/logger.py"))["MetricLogger"]
runner = run_path(str(ROOT / "scripts/run_m2_minimal_lm.py"))
compute_bpb = runner["compute_bpb"]
get_bytes_per_token = runner["get_bytes_per_token"]
render_ascii_curve = runner["render_ascii_curve"]
parse_args = runner["parse_args"]
select_eval_indices = runner["select_eval_indices"]


def test_eval_batches(capsys: pytest.CaptureFixture[str]) -> None:
    assert parse_args([]).eval_batches == 0
    assert parse_args(["--eval-batches", "0"]).eval_batches == 0
    assert parse_args(["--eval-batches", "32"]).eval_batches == 32
    with pytest.raises(SystemExit) as exc:
        parse_args(["--eval-batches", "-1"])
    assert exc.value.code == 2
    assert "--eval-batches 不能为负" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("total_items", "count", "expected"),
    [
        (0, 3, []),
        (5, 0, []),
        (5, 1, [2]),
        (5, 2, [0, 4]),
        (9, 5, [0, 2, 4, 6, 8]),
        (3, 3, [0, 1, 2]),
        (3, 5, [0, 1, 2]),
    ],
)
def test_select_eval_indices_boundaries(total_items: int, count: int, expected: list[int]) -> None:
    assert select_eval_indices(total_items, count) == expected


@pytest.mark.parametrize(("total_items", "count"), [(-1, 1), (5, -1)])
def test_select_eval_indices_rejects_negative(total_items: int, count: int) -> None:
    with pytest.raises(ValueError):
        select_eval_indices(total_items, count)


def test_select_eval_indices_uniform_coverage() -> None:
    total_items, count = 5653, 32 * 32
    indices = select_eval_indices(total_items, count)
    assert len(indices) == count
    assert indices[0] == 0 and indices[-1] == total_items - 1
    gaps = [right - left for left, right in pairwise(indices)]
    assert min(gaps) > 0 and max(gaps) - min(gaps) <= 1


@pytest.mark.parametrize("needs_compile", [True, False])
def test_load_codec(monkeypatch: pytest.MonkeyPatch, needs_compile: bool) -> None:
    codec = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1})
    tok = SimpleNamespace(compile=lambda: codec) if needs_compile else codec
    load = Mock(return_value=tok)
    monkeypatch.setitem(sys.modules, "llm_lab.tokenizer", SimpleNamespace(load_tokenizer=load))

    actual, vocab_size = runner["_load_codec"]("tokenizer.json")
    load.assert_called_once_with("tokenizer.json")
    assert actual is codec
    assert vocab_size == 2


def test_compute_bpb() -> None:
    # M1 val.meta.json 的 UTF-8 字节数和含 EOS 的 token 总数。
    bytes_per_token = get_bytes_per_token({"utf8_bytes": 2_341_817, "total_tokens": 723_606})
    assert bytes_per_token == pytest.approx(3.236315066486458)
    assert compute_bpb(math.log(2) * bytes_per_token, bytes_per_token) == pytest.approx(1)
    assert compute_bpb(math.log(12288), 3.236315) == pytest.approx(4.1977, abs=1e-4)


def test_explicit_bytes_per_token() -> None:
    meta = {"bytes_per_token": 3.2, "utf8_bytes": 10, "total_tokens": 3}
    assert get_bytes_per_token(meta) == 3.2
    with pytest.raises(ValueError):
        get_bytes_per_token({"bytes_per_token": 0})


@pytest.mark.parametrize(
    "points",
    [
        [(0, 9.4), (50, 8.2), (100, 7.6)],
        [(3, 8.1)],
        [(1, 7.0), (2, 7.0), (3, 7.0)],
    ],
)
def test_ascii_curve(points: list[tuple[int, float]]) -> None:
    chart = render_ascii_curve(points, "Loss", width=30, height=6)
    assert "Loss" in chart
    assert len(chart.strip().splitlines()) >= 3


def test_ascii_curve_with_validation_and_reference() -> None:
    points = {"train": [(1, 9.3), (2, 8.7), (3, 8.0)], "val": [(0, 9.4), (3, 8.2)]}
    chart = render_ascii_curve(points, "Loss", ref_line=9.42)
    assert all(label in chart for label in ("Loss", "train", "val", "9.42"))


@pytest.fixture
def swanlab(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    sdk = SimpleNamespace(init=Mock(), log=Mock(), finish=Mock(), Text=Mock())
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    return sdk


def test_swanlab_off_by_default(tmp_path: Path, swanlab: SimpleNamespace) -> None:
    logger = MetricLogger(tmp_path, "local")
    logger.log(1, {"loss": 9.4})
    logger.log_text("sample", "你好")
    logger.close()
    swanlab.init.assert_not_called()
    swanlab.log.assert_not_called()
    swanlab.finish.assert_not_called()


def test_swanlab_and_wandb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swanlab: SimpleNamespace
) -> None:
    wandb = SimpleNamespace(init=Mock())
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    swanlab.init.return_value = SimpleNamespace(url="https://example.org/m2")
    logger = MetricLogger(
        tmp_path,
        "baseline",
        config={"seed": 42},
        use_wandb=True,
        use_swanlab=True,
        swanlab_project="m2",
        swanlab_mode="cloud",
    )
    swanlab.init.assert_called_once_with(
        project="m2", experiment_name="baseline", config={"seed": 42}, mode="cloud"
    )
    assert logger.swanlab_url == "https://example.org/m2"
    logger.log(5, {"loss": 8.1})
    logger.log_text("sample", "你好", step=5)
    logger.close()
    logger.close()

    swanlab.Text.assert_called_once_with("你好")
    assert swanlab.log.call_args_list == [
        call({"loss": 8.1}, step=5),
        call({"sample": swanlab.Text.return_value}, step=5),
    ]
    swanlab.finish.assert_called_once_with()
    wandb.init.return_value.log.assert_called_once_with({"loss": 8.1}, step=5)
    wandb.init.return_value.finish.assert_called_once_with()
    assert json.loads(logger.metrics_path.read_text(encoding="utf-8"))["loss"] == 8.1


@pytest.mark.parametrize("fallback", [None, "https://example.org/fallback"])
def test_swanlab_optional_url_and_text(
    tmp_path: Path, swanlab: SimpleNamespace, fallback: str | None
) -> None:
    class Run:
        public = SimpleNamespace(cloud=SimpleNamespace(experiment_url=fallback))

        @property
        def url(self) -> str:
            raise ValueError("offline")

    swanlab.init.return_value = Run()
    logger = MetricLogger(tmp_path, "smoke", use_swanlab=True)
    swanlab.init.assert_called_once_with(project="llm-lab", experiment_name="smoke", config={})
    assert logger.swanlab_url == fallback
    swanlab.Text.side_effect = RuntimeError("unsupported")
    logger.log_text("sample", "你好")
    del swanlab.Text
    logger.log_text("sample", "你好")
    logger.log(1, {"loss": 9.4})
    logger.close()
    swanlab.log.assert_called_once_with({"loss": 9.4}, step=1)
    swanlab.finish.assert_called_once_with()


def test_swanlab_init_failure_keeps_jsonl(
    tmp_path: Path, swanlab: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    swanlab.init.side_effect = RuntimeError("offline")
    logger = MetricLogger(tmp_path, "smoke", use_swanlab=True)
    message = "[MetricLogger] SwanLab 初始化跳过（继续仅写本地 JSONL）: offline"
    assert message in capsys.readouterr().out
    assert logger.swanlab_url is None
    logger.log(2, {"loss": 8.5})
    logger.log_text("sample", "你好")
    logger.close()
    swanlab.log.assert_not_called()
    swanlab.finish.assert_not_called()
    record = json.loads(logger.metrics_path.read_text(encoding="utf-8"))
    assert record["step"] == 2 and record["loss"] == 8.5
