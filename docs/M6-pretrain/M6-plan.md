# M6 实施方案：基础预训练（产出 V1 底座模型 `V1-M6-base`）

> **文档定位**：M6 落代码、扩容 V1 预训练语料与上 Colab A100 跑通 `base_64m` 首轮完整预训练前的唯一方案蓝图。明确预训练引擎契约、三大数值与系统防坑约束、语料扩容与防泄露机制、硬核验收标尺以及五个执行停靠点。
>
> **相关资料**：承接 M5 现代稠密架构（[../M5-modern-llm/M5-plan.md](../M5-modern-llm/M5-plan.md)） · 词表与冻结验证集口径见 [../M1-tokenizer/README.md](../M1-tokenizer/README.md) · 跨版本考场总表见 [../benchmarks.md](../benchmarks.md)

---

## 0. 执行节奏与五个停靠点（Execution Gates）

M6 分 **5 个停靠点** 推进。每完成一个停靠点停下来由主 Agent 独立验收并向用户汇报真实实测结果，经确认后再推进下一停靠点：

```text
[M6-plan.md 确认]
   │
   ▼
【停靠点 1】可复用预训练核心引擎 src/llm_lab/train/ + 底座升级 + 确定性续训/梯度累积单测
   │  验收：① 连续 20 步 vs 训 10 步中断再 --resume auto 续 10 步，末步 Loss 与权重误差 < 1e-6；
   │        ② 梯度累积 (micro_bs×accum) vs 直算大 batch 梯度误差 < 1e-5；
   │        ③ torch.compile 前缀剥离、FP16/GradScaler 溢出退避、SwanLab run_id 续接与全量 pytest 全绿
   ▼
【停靠点 2】统一入口 scripts/run_pretrain.py + 预训练配方 YAML + 本地 Apple M5 端到端冒烟
   │  验收：本地 tiny_15m 跑通完整生命周期（训练 → 周期验证/续写 → 中断强杀 → --resume auto 无缝续训
   │        → 保存 best/final 轻量权重 → 导出 HF Qwen3ForCausalLM 且前向误差 < 1e-5）
   ▼
【停靠点 3】V1 语料扩容管线升级（防泄露 + 分领域断点续拉 + 备源补齐 + 批量 Rust 分词）+ Colab 备数
   │  验收：① 强制预加载 M1 冻结 val.jsonl 全部 525 篇指纹，新训练集与验证集交集严格为 0；
   │        ② 原封不动保留 M1 val.bin / val.meta.json；
   │        ③ Colab 拉取并打包约 3,900 MB 净文本（~1.21B Token，train.bin ~2.42 GB）存入 Drive 并回读校验通过
   ▼
【停靠点 4】Colab A100 跑完 base_64m（61.36M）V1 基础预训练（1 Epoch · ~9,200 步）
   │  验收：① 先跑 20 步吞吐与显存标定（确定最优 micro_batch_size × grad_accum = 128 与 compile 收益）；
   │        ② 正式全程零 NaN/Inf、无失控 Loss Spike、SwanLab 曲线连续完整；
   │        ③ 最终权重与 best_model.pt 安全落盘 Drive 并导出标准 HF Qwen3ForCausalLM 目录
   ▼
【停靠点 5】拉回本地独立验收（双口径全量 Val BPB + 多主题中文续写 + HF 校验）+ 文档收口
   │  验收：① 冻结 val.bin 上 seq_len=256 全量 Val BPB 显著击穿 M5 15M 的 2.3998（硬底线 < 1.90），
   │          同步记录 seq_len=1024 全量 Val BPB；
   │        ② 多组中文/常识/代码开头可流畅续写通顺段落；
   │        ③ 沉淀 docs/M6-pretrain/README.md、更新 docs/benchmarks.md 并勾选 docs/ROADMAP.md
```

---

## 1. 核心设计约束与防坑约定

### 1.1 严守里程碑边界（避免过度设计）
- **M6 负责落地**：通用单卡现代预训练循环、混合精度与梯度累积、Warmup + Cosine 学习率调度、真正可复现数据位置的确定性断点续训、Loss Spike / NaN 监控、V1 语料扩容与防泄露、Colab A100 完整预训练与 HF 权重导出。
- **M6 明确不做（留给后续里程碑，保证消融增量干净）**：
  - 不做序列打包的 **Document Masking**（留给 M9）；
  - 不做 **WSD 分阶段退火、Z-Loss、动态 Batch Size 与 SWA**（留给 M9，使 M9 相对 M6 有干净的量化跃升）；
  - 不做多卡分布式 DDP / FSDP（Colab 单卡训练，保持训练循环透明易读）；
  - 不做 SFT 对话模板（M7）与公开选择考场（M8）。

### 1.2 三条核心数值与系统原理（写代码前锁死）
1. **梯度累积数值等价**：
   - 全局有效批量 `global_batch_size = micro_batch_size * grad_accum_steps`（V1 主力配置为 `128` 条 × `1024` Token = **`131,072` Token/step**）。
   - 每个 micro-step 前向后必须先将 `loss` 除以 `grad_accum_steps` 再反向传播，累加所有 micro-step 的梯度；仅在最后一个 micro-step 才执行 `scaler.unscale_(optimizer) → clip_grad_norm_(..., grad_clip) → scaler.step(optimizer) → scaler.update() → optimizer.zero_grad(set_to_none=True)`。
   - 这样梯度裁剪作用在**完整全局 batch 的真实梯度范数**上，日志记录的 `train/loss` 为该步所有 micro-batch 原始 loss 的算术平均。
2. **混合精度（BF16 vs FP16 + GradScaler）与主权重**：
   - 模型参数与优化器一/二阶矩始终保持 **FP32 主权重**；前向通过 `RuntimeEnv.autocast()` 在 A100/L4 上走原生 **BF16**（指数位与 FP32 同宽，无需 `GradScaler`），在 T4 上自动回退 **FP16 + `GradScaler`**（防止小梯度下溢归零）。
   - **FP16 溢出退避区分**：使用 `GradScaler` 时，若单步出现合法的 `inf` 缩放梯度被 `GradScaler` 自动跳过更新（scale 减半），属于正常动态缩放退避，**不直接中断训练**；只有当 `loss` 本身出现 `NaN`/`Inf`、非 scaler 模式下 `grad_norm` 非有限值，或 `GradScaler` 连续跳过过多（如超过 10 步 / scale 跌破 `1.0`）时才立即安全中止，且**绝不覆盖最近一份健康断点**。
3. **确定性数据流续训（Stateful Deterministic Resume）**：
   - 预训练续训不能只恢复模型与优化器——若重新随机打乱数据，Colab 断线重连后会重复吃已看过的前半程数据。
   - 固定采用**按 `step` 唯一寻址的确定性窗口采样器**（`DeterministicWindowSampler`）：
     - 给定 `TokenMemmap` 样本总数 `N`、全局批大小 `G = global_batch_size`，每个 epoch 有效完整步数为 `steps_per_epoch = N // G`（丢弃尾部不足 1 个完整全局 batch 的残余窗口，保证每步梯度尺度严格一致）。
     - 第 `e` 个 epoch 的样本顺序由纯 NumPy 确定性置换 `np.random.default_rng(seed + e).permutation(N)[:steps_per_epoch * G]` 唯一生成。
     - 任意优化步 `step`（1-indexed）对应的微批切片直接按 `epoch, step_in_epoch = divmod(step - 1, steps_per_epoch)` 的 O(1) 下标偏移取出，无需迭代跳过前序 batch，天然做到**任意步中断再续训与连续跑完逐样本完全等价**。

### 1.3 可复用预训练引擎架构 (`src/llm_lab/train/`)
- `src/llm_lab/train/__init__.py`：遵循与 `llm_lab/model/__init__.py` 相同的 `__getattr__` **惰性导出约定**，导入纯 Python 配置/调度/采样器时绝不触发 `import torch`（确保 Codex 沙盒内纯 Python 单测可全绿运行）。
- `src/llm_lab/train/config.py`（纯 Python）：`PretrainConfig` dataclass，支持 YAML 加载 + CLI 覆写 + 全字段合法性校验（`seq_len <= model.max_seq_len`、`global_batch_size == micro_batch_size * grad_accum_steps`、`total_steps` 推导规则：若 `max_steps > 0` 则按 `max_steps`，否则按 `epochs * steps_per_epoch`）。
- `src/llm_lab/train/schedule.py`（纯 Python）：
  - `compute_cosine_lr(step, total_steps, max_lr, min_lr, warmup_steps)`（兼容 M4/M5 口径，线性预热 + 余弦衰减）；
  - `DeterministicWindowSampler`（纯 NumPy 确定性置换与按 `step` O(1) 索引定位，零 `torch` 依赖）；
  - `LossSpikeTracker`（纯 Python 滑动窗口检测：Warmup 结束后维护最近 50 步均值与标准差，记录异常尖峰次数并支持断点序列化）。
- `src/llm_lab/train/eval.py`（含 `torch`）：
  - `evaluate_val_loss(model, runtime, val_bin, seq_len, batch_size, eval_batches=0)`：支持中途均匀抽样（`eval_batches > 0`）与全量精确加权评测（`eval_batches == 0`，严格覆盖尾部残余切片全部有效目标，与 M2/M4/M5 的 `val_bpb` 口径完全一致）；
  - `generate_samples(model, codec, runtime, prompts, max_new_tokens, seed)`：固定多领域中文/代码 Prompt（含贪婪 `T=0.0` 与采样 `T=0.8, top_k=50`），定期留档 `samples/step_<N>.txt` 并上报 SwanLab。
- `src/llm_lab/train/pretrain.py`（含 `torch`）：
  - `build_adamw_optimizer(model, lr, weight_decay, betas, eps, device_type, use_fused)`：矩阵参数 `weight_decay`、1D/Norm 参数 `0.0`、共享权重自动去重；CUDA 设备默认启用 `fused=True` 提速；
  - `run_pretrain(train_cfg, model_cfg)`：完整编排模型初始化、`--resume auto|<path>` 状态恢复（模型、优化器、scaler、step、tokens_seen、best_val_bpb、spike_tracker、RNG 状态、SwanLab run_id）、可选 `torch.compile`、训练主循环、定期验证/续写/保存完整断点与 `best_model.pt`、末步导出 `final_model.pt` 与 HF `Qwen3ForCausalLM` 权重目录、落盘 `summary.json`。

### 1.4 通用底座增量升级（保持向后兼容）
- `src/llm_lab/utils/checkpoint.py`：
  - 新增 `unwrap_model(model)`：自动剥离 `torch.compile` 的 `_orig_mod` 包装（及潜在 `.module` 包装），确保保存的 `state_dict` 永不带 `_orig_mod.` 前缀；
  - `save_checkpoint` / `load_checkpoint` 保持原签名 100% 兼容，内部自动 `unwrap_model`，加载时兼容 FP16↔BF16 切卡导致的 `scaler` 状态差异，并在加载后确认 `tie_word_embeddings` 共享关系未被破坏；
  - 新增 `save_model_weights(path, model, model_config, dtype=None, extra=None)`：原子化落盘轻量推理权重（仅权重 + 配置字典，默认 `bfloat16` 约 123 MB 或 `float32` 约 245 MB），用于 `best_model.pt` 与 `final_model.pt`。
- `src/llm_lab/utils/logger.py`：
  - `MetricLogger.__init__` 新增可选参数 `swanlab_run_id: str | None = None`、`swanlab_resume: str | None = None`、`wandb_run_id: str | None = None`，并暴露 `self.swanlab_run_id` / `self.wandb_run_id` 属性；续训传入旧 `run_id` 时向同一条实验追加曲线（若 SDK 版本不支持续接则优雅降级不崩）。

### 1.5 V1 语料扩容与防泄露方案
- **保留现有 M1 资产不动**：`data/tokens/val.bin`（723,606 Token）、`data/tokens/val.meta.json` 与 `outputs/tokenizer/`（`12288` BPE，SHA-256 `2d33f6f7...`）**永久冻结，严禁覆盖**。
- **升级数据准备管线**（兼容现有 `scripts/prepare_data.py` 与 `scripts/prepare_tokens.py`，新增扩容配方 `configs/data/pretrain_v1_mix.yaml`）：
  1. **防验证集泄露**：新增 `--exclude-jsonl`（默认指向冻结 M1 `data/clean/val.jsonl`），在清洗前预加载其全部 525 篇文档指纹写入全局 `seen` 集合，新拉取的训练集若命中任意验证集指纹直接丢弃并计入 `rejected["val_overlap"]`；同时 V1 扩容模式支持 `val_ratio: 0.0`（全部清洗保留文档写入训练集，不再重切验证集）。
  2. **分领域独立落盘与断点续拉**：按领域分别写入 `<out_dir>/clean/<category>.jsonl` 与完成清单 `<category>.meta.json`，支持 `--resume` 跳过已完成领域，单领域断网不影响其他领域已落盘成果。
  3. **主源耗尽自动切备源补齐**：单个领域（尤其 `zh_wiki` 目标 `780 MB`）若主源耗尽仍未达目标净字节数，自动顺延拉取 `sources` 列表中的下一备选源（如 `baidu-baike-dataset`）补足剩余缺口，并按源分项记录统计。
  4. **高吞吐网络与批量分词**：`download.py` 调大 Parquet `_RangeFile` 缓冲（8 MB）与 `iter_batches(batch_size=1024)` 减少 HTTP 往返；`pack.py` 新增批量分词路径（调用 Rust `tokenizer.encode_batch(batch)`），将 3.9 GB 文本（~1.21B Token）打包耗时从 ~20 分钟压到 ~1～2 分钟，保持输出二进制格式（无头小端 `uint16` + 篇末 `EOS=0`）与 `meta.json` 结构 100% 一致。

### 1.6 V1 主力预训练配方与 Colab 落盘规范
- **配方文件**：
  - `configs/train/pretrain_v1_64m.yaml`（Colab A100 正式 V1 配方）：
    - `model_config: configs/model/base_64m.yaml`（8 层 / `d=768` / 61,356,288 参数）
    - `seq_len: 1024`，`micro_batch_size: 64`，`grad_accum_steps: 2`（`global_batch_size = 128` = `131,072 tok/step`，上机标定后可按显存调为 `128 × 1` 或 `32 × 4`）
    - `epochs: 1`，`max_steps: 0`（按 `~1.21B` Token 自动推导出 `~9,200` 步）
    - `lr: 8.0e-4`，`min_lr: 8.0e-5`，`warmup_steps: 300`，`weight_decay: 0.1`，`betas: [0.9, 0.95]`，`grad_clip: 1.0`
    - `dtype: auto`（A100 自动 BF16）、`compile: true`、`fused_adamw: true`
    - `eval_interval: 500`、`eval_batches: 0`（`val.bin` 仅 723K Token，A100 全量评测不到 1 秒，每次均跑全量零抽样误差）、`save_interval: 1000`、`keep_last_checkpoints: 3`、`sample_interval: 500`、`sample_tokens: 120`
  - `configs/train/pretrain_smoke_15m.yaml`（本地 Apple M5 端到端冒烟配方）：
    - `model_config: configs/model/tiny_15m.yaml`，`seq_len: 256`，`micro_batch_size: 4`，`grad_accum_steps: 2`，`max_steps: 20`，`eval_interval: 10`，`save_interval: 10`，`compile: false`，复用本地 M1 `data/tokens/train.bin` 与 `val.bin`。
- **Colab I/O 铁律**：
  - 本地仅需上传 3 个极小冻结文件（共 ~4.5 MB）至 Google Drive `/content/drive/MyDrive/llm-lab/frozen/`：`outputs/tokenizer/`、`data/tokens/val.{bin,meta.json}`、`data/clean/val.jsonl`；
  - 语料扩容与打包直接在 Colab 上执行，产物备份到 `/content/drive/MyDrive/llm-lab/data/v1_1b/`；
  - 正式训练前将 `train.bin` 拷入 Colab 本地高速盘 `/content/data/train.bin` 供 `np.memmap` 零等待读取；Checkpoint、轻量权重、HF 导出与 `metrics.jsonl` 实时写回 Google Drive `/content/drive/MyDrive/llm-lab/runs/v1_m6_base/` 防断线丢失。

---

## 2. 硬核验收标尺（先定标尺，再写代码）

| 序号 | 验收项 | 量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **确定性续训数值等价铁律** | 本地单测：连续训练 20 步 vs 训练 10 步强停后 `--resume auto` 续训 10 步，末步 `train_loss`、全部模型权重与优化器状态最大绝对误差 **`< 1e-6`**；数据样本顺序 100% 一致 |
| **2** | **梯度累积等价与底座稳健性** | `micro_bs=2, accum=4` vs `micro_bs=8, accum=1` 单步更新后权重最大绝对误差 **`< 1e-5`**；`unwrap_model` 正确剥离 `_orig_mod.`；FP16/GradScaler 溢出跳过步不误判崩溃且真实 NaN 立即止损不污染旧断点 |
| **3** | **本地 M5 端到端冒烟闭环** | `pretrain_smoke_15m.yaml` 在本地跑通 20 步（含 10 步断点续训验证）、全量 `val.bin` 双口径评测、样张生成、轻量权重落盘及 HF `Qwen3ForCausalLM` 导出前向误差 **`< 1e-5`** |
| **4** | **V1 扩容语料防泄露与完整性** | `v1_1b/train.bin` 总量落在 **`1.0B ～ 1.3B` Token**（5 领域配比偏差在允许范围内），与冻结 M1 `val.jsonl` 文档指纹交集 **`== 0`**，冻结 `val.bin` SHA-256 零变动，随机抽篇回读解码 100% 字节无损 |
| **5** | **Colab A100 训练稳定性** | `base_64m`（61,356,288 参数）跑完 1 Epoch（~9,200 步 / ~1.2B Token）：第 0 步全量 `val_loss` 落在 **`[9.30, 9.55]`**；全程 **`NaN == 0`**、无失控 Loss Spike（`spike_count` 完整审计记录）、SwanLab 曲线连续可查 |
| **6** | **冻结验证集双口径硬标尺** | 在冻结 M1 `val.bin` 上：① `seq_len=256` 同窗口径全量 `Val BPB` **显著击穿 M5 15M 的 `2.3998`，硬门槛 `< 1.90`**；② 同步记录 `seq_len=1024` 训练窗口径全量 `Val BPB` 供后续 M9/V2 纵向对比 |
| **7** | **中文续写质量与 HF 导出校验** | 固定多主题开头（常识百科、叙事段落、科技说明、Python 代码）能流畅续写通顺、语法连贯、不复读崩溃的段落；导出的 HF `Qwen3ForCausalLM` 权重在本地实测与原生 `ModernLLM` 全量 logits 最大绝对误差 **`< 1e-5`** |
| **8** | **全量回归无退化** | 全量 `.venv/bin/pytest`（覆盖 M0 ～ M6）**100% 通过**，所有新增与修改文件 `ruff check` 0 告警 |

---

## 3. 代码落点与产物清单

- **停靠点 1（预训练核心引擎、底座升级与核心单测）**
  - `src/llm_lab/utils/checkpoint.py`：`unwrap_model`、`save_model_weights`、安全切卡加载与去前缀兼容
  - `src/llm_lab/utils/logger.py`：支持 SwanLab / WandB `run_id` 持久化与续接
  - `src/llm_lab/train/__init__.py`：惰性导出核心训练符号（不提前导入 `torch`）
  - `src/llm_lab/train/config.py`：`PretrainConfig` 加载、合并与校验
  - `src/llm_lab/train/schedule.py`：`compute_cosine_lr`、`DeterministicWindowSampler`、`LossSpikeTracker`
  - `src/llm_lab/train/eval.py`：全量/抽样双口径 `evaluate_val_loss`、`compute_bpb` 与固定 Prompt 续写
  - `src/llm_lab/train/pretrain.py`：`build_adamw_optimizer`、`run_pretrain` 完整预训练闭环
  - `tests/test_m6_train_pure.py`：纯 Python 单测（配置、Cosine LR、确定性采样跨 epoch 索引、LossSpikeTracker、惰性导出，Codex 沙盒内可跑）
  - `tests/test_m6_pretrain_torch.py`：覆盖标尺 1～2 的续训数值等价、梯度累积等价、`_orig_mod.` 剥离与异常止损单测
- **停靠点 2（CLI 入口、YAML 配方与本地冒烟）**
  - `configs/train/pretrain_smoke_15m.yaml`：本地 Apple M5 端到端冒烟配方
  - `configs/train/pretrain_v1_64m.yaml`：Colab A100 V1 正式预训练配方
  - `scripts/run_pretrain.py`：极薄 CLI 入口（支持 `--config`、`--resume auto|<path>`、常用字段 CLI 覆写、以及 `--eval-only` 独立双口径评测模式）
  - `tests/test_m6_scripts.py`：纯 Python CLI 解析与配方加载单测
- **停靠点 3（V1 语料扩容与防泄露管线）**
  - `configs/data/pretrain_v1_mix.yaml`：3,900 MB 净文本扩容配方（沿用 M1 5 领域配比，`val_ratio: 0.0`）
  - `src/llm_lab/data/download.py`：增大 Parquet 流式读取缓冲与 batch 大小，支持按类别顺延切换备选源
  - `src/llm_lab/data/pack.py`：批量 `encode_batch` 高速打包 + 兼容多文件/按领域分片打包与字节回读核验
  - `scripts/prepare_v1_data.py`（或兼容扩展 `prepare_data.py`）：分领域断点续拉、预加载 M1 `val.jsonl` 指纹防泄露、主源耗尽自动备源补齐并输出 `train.bin` / `train.meta.json`
  - `tests/test_m6_data_scaling.py`：纯 Python 防泄露剔重、分领域续拉、主源耗尽切备源、批量打包与单篇打包逐字节等价单测
- **停靠点 4（Colab A100 实训运行）**
  - Colab 端完成数据拉取打包（备份至 Drive）→ 20 步 A100 吞吐标定 → 跑完 `V1-M6-base` 1 Epoch 全程，产物落盘 Google Drive
- **停靠点 5（独立验收与学习沉淀收口）**
  - `docs/M6-pretrain/README.md`：M6 复盘与学习笔记（训练架构与三大工程机制总结、A100 吞吐/显存实测、完整训练曲线与稳定性审计、双口径 BPB、多主题中文续写样张与复现命令）
  - `docs/benchmarks.md`：填入 `V1-M6-base` 实测分数与 SwanLab 链接
  - `docs/ROADMAP.md`：勾选 M6 并链接学习笔记

---

## 4. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码与单测，严禁越界提前做下一停靠点；沙盒内仅运行 `ruff` 与纯 Python 非 `torch` 测试（避开含 `torch` 的测试）。
- **主 Agent**：负责方案撰写、派单、在沙盒外运行全量 `.venv/bin/pytest` 与本地冒烟验收、协助组织 Colab 命令与独立验收拉回的权重/指标，向用户汇报真实结果后再推进下一停靠点。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
