"""实验指标记录器：默认落盘 JSONL（零账号依赖），可选无缝同步至 WandB。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class MetricLogger:
    """统一的训练/评测指标记录器。

    - 始终向 `<output_dir>/metrics.jsonl` 实时追加并 flush，保证 Colab 断线不丢数据。
    - 当 `use_wandb=True` 且已安装 `wandb` 时，同步上报曲线到 WandB。
    """

    def __init__(
        self,
        output_dir: str | Path,
        run_name: str,
        config: dict[str, Any] | None = None,
        use_wandb: bool = False,
        wandb_project: str = "llm-lab",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.run_name = run_name
        self._start_time = time.time()
        self._wandb_run: Any = None

        if use_wandb:
            try:
                import wandb

                self._wandb_run = wandb.init(
                    project=wandb_project,
                    name=run_name,
                    config=config or {},
                    resume="allow",
                )
            except Exception as exc:
                print(f"[MetricLogger] WandB 初始化跳过（继续仅写本地 JSONL）: {exc}")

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

    def close(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
