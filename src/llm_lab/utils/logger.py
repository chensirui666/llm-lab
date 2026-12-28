"""实验指标记录器：默认落盘 JSONL，可选同步至 WandB 和 SwanLab。"""

from __future__ import annotations

import json
import time
from contextlib import suppress
from operator import attrgetter
from pathlib import Path
from typing import Any


def _run_string(run: Any, *paths: str) -> str | None:
    # 离线模式读取 run.url 可能抛出 ValueError，不能影响已启动的实验。
    for path in paths:
        with suppress(Exception):
            value = attrgetter(path)(run)
            if isinstance(value, str) and value:
                return value
    return None


def _init_run(
    sdk: Any, service: str, run_id: str | None, resume: str | None, **options: Any
) -> Any:
    """旧 SDK 拒绝续接参数时，保留项目、名称与模式，重试普通初始化。"""
    if run_id or resume:
        try:
            identity = {"id": run_id} if run_id else {}
            return sdk.init(**options, **identity, resume=resume or "allow")
        except Exception as exc:  # noqa: BLE001 - 不同 SDK 拒绝续接时的异常类型不统一
            print(f"[MetricLogger] {service} 续接失败，重试普通初始化: {exc}")
    return sdk.init(**options)


class MetricLogger:
    """统一的训练/评测指标记录器。

    - 始终向 `<output_dir>/metrics.jsonl` 实时追加并 flush，保证 Colab 断线不丢数据。
    - 当 `use_wandb=True` 且已安装 `wandb` 时，同步上报曲线到 WandB。
    - 当 `use_swanlab=True` 时，同步上报曲线和可选文本到 SwanLab。
    """

    def __init__(
        self,
        output_dir: str | Path,
        run_name: str,
        config: dict[str, Any] | None = None,
        use_wandb: bool = False,
        wandb_project: str = "llm-lab",
        use_swanlab: bool = False,
        swanlab_project: str = "llm-lab",
        swanlab_mode: str | None = None,
        swanlab_run_id: str | None = None,
        swanlab_resume: str | None = None,
        wandb_run_id: str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.run_name = run_name
        self._start_time = time.time()
        self._wandb_run: Any = None
        self._swanlab_run: Any = None
        self.swanlab_url: str | None = None
        self.swanlab_run_id: str | None = None
        self.wandb_run_id: str | None = None

        if use_wandb:
            try:
                import wandb

                self._wandb_run = _init_run(
                    wandb,
                    "WandB",
                    wandb_run_id,
                    "allow",
                    project=wandb_project,
                    name=run_name,
                    config=config or {},
                )
                self.wandb_run_id = _run_string(self._wandb_run, "id", "run_id")
            except Exception as exc:  # noqa: BLE001 - 可选 SDK 初始化失败不应中断本地记录
                print(f"[MetricLogger] WandB 初始化跳过（继续仅写本地 JSONL）: {exc}")

        if use_swanlab:
            try:
                import swanlab

                options = {} if swanlab_mode is None else {"mode": swanlab_mode}
                self._swanlab_run = _init_run(
                    swanlab,
                    "SwanLab",
                    swanlab_run_id,
                    swanlab_resume,
                    project=swanlab_project,
                    experiment_name=run_name,
                    config=config or {},
                    **options,
                )
                self.swanlab_run_id = _run_string(self._swanlab_run, "id", "run_id")
                self.swanlab_url = _run_string(
                    self._swanlab_run, "url", "public.cloud.experiment_url"
                )
            except Exception as exc:  # noqa: BLE001 - 可选 SDK 初始化失败不应中断本地记录
                print(f"[MetricLogger] SwanLab 初始化跳过（继续仅写本地 JSONL）: {exc}")

    def log(self, step: int, metrics: dict[str, float | int]) -> None:
        """记录一步的标量指标。"""
        record: dict[str, Any] = {
            "step": int(step),
            "elapsed_sec": round(time.time() - self._start_time, 2),
            **metrics,
        }
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        if self._wandb_run is not None:
            self._wandb_run.log(metrics, step=int(step))
        if self._swanlab_run is not None:
            import swanlab

            swanlab.log(metrics, step=int(step))

    def log_text(self, key: str, text: str, step: int | None = None) -> None:
        """同步续写样本，缺少文本支持或上传失败时跳过。"""
        if self._swanlab_run is None:
            return
        with suppress(Exception):
            import swanlab

            swanlab.log({key: swanlab.Text(text)}, step=step)

    def close(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
        if self._swanlab_run is not None:
            import swanlab

            try:
                swanlab.finish()
            finally:
                self._swanlab_run = None
