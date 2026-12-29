# M9 实施方案：升级预训练方法与三段式数据课程（产出 V2 满血底座 `V2-M9-anneal`）

> **文档定位**：M9 落代码、构建三段式去污染语料与同分布诊断验证集、并在 Colab L4 上完成 `base_64m`（`61.36M`）满血版（`~2.40B Token`）V2 预训练前的**审核定稿蓝图**（已通过 Codex `gpt-6.3-astra / high` 独立方案审核并完成全部 P0/P1/P2 修订）。明确「1 套三段式数据策略 + 5 项预训练核心机制升级」的四份核心契约（**有效目标归一化、动态 Token 账本、断点状态继承矩阵、数据过滤与选模协议**）、Colab CPU 备数 + L4 实训流水线、可判定验收标尺与六个执行停靠点。
>
> **前置与关联**：保持 M5 现代稠密架构权重结构零改动（[../M5-modern-llm/M5-plan.md](../M5-modern-llm/M5-plan.md)） · 增量升级 M6 预训练引擎（[../M6-pretrain/M6-plan.md](../M6-pretrain/M6-plan.md) · M6 L4 实训基线见 [../M6-pretrain/README.md](../M6-pretrain/README.md)） · 接入 M8 冻结考场与 13-gram 污染审计器（[../M8-eval/M8-plan.md](../M8-eval/M8-plan.md)） · 跨版本考场总表见 [../benchmarks.md](../benchmarks.md)

---

## 0. 战略定位与六个执行停靠点（Execution Gates）

`V2-M9-anneal` 将作为 **整个 V2 世代（M10 思考与工具 SFT → M11 DPO → M12 GRPO → M13 Agent RL → M14 OPD → M15 推理部署 → M16 YaRN）的唯一母体底座**，同时作为后续 M18 MoE 擂台的 `64M Dense` 公平标杆。本期采用 **方案 C（64M 满血 `~2.40B Token` ≈ 39.1× 参数量）**，在 **Colab CPU 实例备数 + Colab L4（24 GB BF16）分三阶段实训**。

M9 分 **6 个停靠点** 推进（其中停靠点 3 内部拆为 **3A 本地消融** 与 **3B 数据管线** 分别验收汇报，保持零测试循环依赖）。每完成一个停靠点停下来由主 Agent 独立验收并向用户汇报真实实测结果，经确认后再推进下一停靠点（停靠点 1～3 完全在本地闭环验收，零 GPU 额度消耗；停靠点 4～6 上 Colab 执行并收口）：

```text
[M9-plan.md 经 Codex 审核并定稿]
   │
   ▼
【停靠点 1】模型机制最小化增强（model/minimal_lm.py + model/llm_modern.py）
   │  内容：LMOutput dataclass 向后兼容扩展、Document Masking + 篇内 RoPE 重置 + 非原地跨篇目标屏蔽
   │       + 有效目标数求和/平均口径（含全忽略防 NaN）+ 出口 Z-Loss + Flex/4D 双后端（含真实形状探针）
   │  验收：① 默认参数与 M5/M6 逐位一致，state_dict 键零变化，不依赖训练引擎；
   │        ② 固定边界关 dropout 下，∂L_后篇 / ∂H_前篇输入 == 0.0；
   │        ③ manual 4D / sdpa_4d（及 CUDA 可用时经探针通过的 flex）前向与梯度数值等价；
   │        ④ 全忽略微批零 NaN、Z-Loss 避开 ignore_index=-100、z_loss_weight=0 误差为 0.0
   ▼
【停靠点 2】预训练引擎 V2、断点契约与离线 SWA 工具（train/ + utils/checkpoint.py + scripts/）
   │  内容：WSD 调度 + 动态 Batch 预热与样本游标采样器 + 全步有效目标归一化 + 全引擎 8 处动态 Token 账本
   │       + 13 项状态继承矩阵（resume vs init_from）+ metrics.jsonl 断点截断对齐 + 双层验证副尺（独立 BPT）
   │       + 退火末段 FP32 SWA 快照采集与离线 FP64 合并工具（使用合成 bin/meta/临时配置独立验收，不依赖停靠点 3）
   │  验收：① 纯 Python 调度/配置/CLI 单测 100% 通过（不提前导入 torch）；
   │        ② 全特性开启下跨阶梯/跨 epoch/跨退火边界中断再 --resume auto 误差 < 1e-6，状态完全对齐；
   │        ③ init_from + init_optimizer=True 遇轻量权重硬报错，正常母断点无缝衔接动量且源目录只读无损；
   │        ④ 离线 SWA 校验共享权重逐元素一致、FP64 平均精度 < 1e-6（相对 FP64 参考）、HF 导出误差 < 1e-5
   ▼
【停靠点 3】本地消融闭环（3A）+ 三段式去污染语料管线（3B）（分别独立验证汇报）
   │  3A：scripts/run_m9_local_ablation.py + pretrain_v2_smoke_15m.yaml
   │      固定同原始 Token 预算、样本流、seed 与评估集，本地跑通「M6 Cosine 基线 vs M9 全套配方 + 5 点 SWA」配方对照
   │  3B：download.py 通用扩展 + clean.py 可选 min_chars + prepare_v2_data.py + 3 份数据配方 & 3 份正式训练 YAML
   │      逐类复用 M6 结算、M1 排除、M8 污染检测（check_text 规避元组陷阱）、真 16B seen_fps.bin 与副尺分域抽样
   │  验收：3A 配方对照闭环跑通；3B 纯 Python 数据单测全绿；全量本地 pytest（M0～M9）与 ruff 0 告警
   ▼
【停靠点 4】Colab CPU 备齐三段式 V2 语料（~2.40B Token）+ L4 满载 20 步标定与 Flex 探针实测
   │  验收：① 先用 100MB 真实多领域样本实测污染扫描吞吐，再完成 Stage 1/2/3 与 Stage 2/3 副尺落盘 Drive 与无损回读；
   │        ② 通过三重审计（M1 0 重叠、M8 检测器 0 命中并报告 1,106/1,160 索引覆盖、跨阶段及 train/diag 0 重复）；
   │        ③ L4 实机对比 4 组满载 20 步（M6 原路径 / M9 sdpa_4d / M9 flex / micro_bs 16 vs 32）+ 断点恢复实机验证
   ▼
【停靠点 5】Colab L4 分三阶段跑完 base_64m 满血 V2 预训练（~2.40B Token）+ 离线 5 点 SWA（每阶段间人工门禁）
   │  验收：① Stage 1（12,444 步 / 1.50B tok，第 9,088 步自动落盘只读快照 milestone_1b.pt）→ 核验母断点后进 Stage 2；
   │        ② Stage 2（~4,580 步 / 0.60B tok，继承动量，监控 M1 主尺 + Stage 2 副尺）→ 核验母断点后进 Stage 3；
   │        ③ Stage 3（~2,290 步 / 0.30B tok，1-sqrt 退火至 1e-5，最后 30% 存 5 份 FP32 快照）→ 收工离线 FP64 合并 swa_model.pt；
   │        ④ 全程 NaN == 0、spike_count 与 max_logit 满足硬阈值；按 M1 全量 val_bpb@1024 决胜锁定正式底座
   ▼
【停靠点 6】锁定正式底座后拉回本地跑 M8 全量独立大考（1,160 题 + 双口径 BPB + 续写）+ 文档收口
   │  验收：① 披露 V1-M6-base、V2-M9-anneal (raw 末步) 与 V2-M9-anneal (5 点 SWA) 全量 M8 分项（CMATH 40 题与算术 40 题分开报告）；
   │        ② HF Qwen3ForCausalLM 导出校验前向误差 < 1e-5；
   │        ③ 更新 docs/benchmarks.md、沉淀 docs/M9-pretrain-v2/README.md、勾选 docs/ROADMAP.md M9
```

---

## 1. 核心设计约束与五项机制精确契约

### 1.1 严守里程碑边界（不改骨架、向后 100% 兼容、拒绝过度设计）
- **M9 负责落地**：
  - **1 套三段式高质量数据课程 + 双层验证标尺**：Stage 1 通用泛读 → Stage 2 Mid-training 高密度精读 → Stage 3 WSD 退火冲刺，全链路强制执行三重防火墙与 Stage 2/3 同分布副尺监控；
  - **5 项现代预训练核心机制**：Document Masking（流式切分 + RoPE 重置 + 跨篇目标屏蔽 + 全步有效目标归一化 + Flex/4D 双后端）、Z-Loss、动态 Batch Size 预热（仅调 `grad_accum_steps` + 动态 Token 账本 + 样本游标确定性续训）、WSD 学习率调度（`1-sqrt` 退火至 `1e-5` + 跨阶段 13 项状态继承矩阵）、退火末段单分支离线 5 点 FP32→FP64 SWA。
- **M9 明确不做**：
  - **不改动 `ModernLLM` 任何权重参数名称、形状或 `head_dim=96`**（100% 兼容 M5/M6/M7/M8 权重与 HF `Qwen3ForCausalLM` 导出；文档隔离与 Z-Loss 仅属训练期策略，不写入 HF 推理结构）；
  - **不做**离线 Best-Fit 装箱重排格式（沿用 M1/M6 无头小端 `uint16 + EOS=0` 流式 `.bin`）；
  - **不做**专门多跑第二条退火分支的双分支 Model Soup 训练任务（合并脚本顺手支持自定义权重系数备用，正式流程只跑零额外训练成本的单分支 5 点 SWA）；
  - 不做 SFT 对话模板、`<think>` 思考模式（M10）、YaRN 长上下文（M16）或 Muon 优化器（M17）；
  - **向后兼容红线**：`PretrainConfig` 代码默认值全部保持关闭或兼容 M6 原语义（`lr_schedule="cosine"`, `document_masking=False`, `z_loss_weight=0.0`, `batch_warmup_steps=0`, `grad_accum_schedule=None`, `swa_save_count=0`, `diag_val_bin=None`, `init_from=None`），V2 配方在对应 YAML 中显式开启，保证 `configs/train/pretrain_v1_64m.yaml` 与 M6 全量单测行为 100% 不变。

---

### 1.2 契约一：Document Masking、有效目标归一化、Z-Loss 与 Flex 探针

#### 1.2.1 `LMOutput` 与 `ModernLLM.forward` 向后兼容接口
- `src/llm_lab/model/minimal_lm.py` 中的 `LMOutput`（`@dataclass`）保留原两字段顺序 `(logits, loss=None)`，在其后追加默认值为 `None` 的可选统计字段：
  - `ce_loss: torch.Tensor | None = None`（标量，按当前 `loss_reduction` 口径为均值或和）
  - `z_loss_raw: torch.Tensor | None = None`（标量，$\sum z_i^2$ 或 $\frac{1}{N}\sum z_i^2$，关闭 Z-Loss 时为 `None`）
  - `valid_tokens: int | None = None`（本 micro-batch 有效目标数 $N_{\text{mb}}$）
  - `max_logit: float | None = None`（本 micro-batch $\max |\text{logits}|$，仅在开启统计/Z-Loss 时计算，不挂载计算图）
- `ModernLLM.forward` 保持前 4 个位置参数 `(input_ids, targets=None, ignore_index=-100, use_sdpa=None)` 顺序完全不变，新增 keyword-only 参数：`*, doc_ids=None, position_ids=None, block_mask=None, doc_mask_backend="auto", z_loss_weight=0.0, loss_reduction="mean", return_loss_stats=False`。不在模型实例上挂载任何含计算图的临时属性。

#### 1.2.2 Document Masking + 篇内 RoPE 重置 + 非原地跨篇目标屏蔽
给定长度为 $T = \text{seq\_len}$ 的窗口输入 `x` 与错位目标 `y`（`eos_token_id = 0`）：
1. **`doc_ids` 与 `position_ids` 派生**（`compute_document_ids_and_positions(input_ids, eos_token_id=0)`）：
   - `<EOS>` 归属正在结束的当前文档，紧随其后的下一位才是新文档起点：`is_new_doc = pad_left((x[:, :-1] == eos_token_id), 1, value=0)`；
   - `doc_ids = is_new_doc.cumsum(dim=1)`；
   - 全向量化重置位置：将 `is_new_doc == 1` 的位置标为其绝对索引 `t`、其余置 `0`，沿序列维取 `cummax` 得到 `doc_starts`，则 `position_ids = arange(T) - doc_starts`（若某窗口从一篇长文中间切入，窗口首位自然从 `0` 起算，不回查前一个 memmap 窗口）；
   - `ModernLLM.forward` 按 `self.freqs_cos[position_ids]`、`self.freqs_sin[position_ids]` 索引出 `[B, T, head_dim]`，直接复用 M5 `apply_rotary_pos_emb` 的 3D 位置表支持。
2. **非原地跨篇目标屏蔽**（`mask_cross_document_targets(input_ids, targets, eos_token_id=0, ignore_index=-100)`）：
   - 使用非原地 `targets.masked_fill(input_ids == eos_token_id, ignore_index)`，确保**保留 `targets` 中原有的 `ignore_index`**，仅屏蔽 `x == EOS` 对应位置（正文末字预测 `EOS` 本身照常算 Loss）。
3. **验证期铁律（死守 M1～M6 老口径）**：
   - 在冻结 M1 `val.bin` 与 Stage 2/3 诊断副尺上评测时，**完整关闭 Document Masking、RoPE 重置、跨篇目标屏蔽与 Z-Loss**，100% 沿用 `train/eval.py` 原始评测路径（M1 `val.bin` 严格覆盖全部 `723,605` 个有效目标）。

#### 1.2.3 全步有效目标归一化与 Z-Loss（彻底杜绝 NaN 与梯度权重偏差）
开启跨篇目标屏蔽后，每个 micro-batch 的有效目标数 $N_k$ 互不相等，且极端窗口可能全为 `EOS`（$N_k = 0$）。若仍按 M6 对各 micro-batch 各自取 mean 再除以 `grad_accum_steps`，梯度权重在数学上错误且 $N_k = 0$ 会触发 `0/0 = NaN`。
- **严格求和归一化协议**（开启 `document_masking` 或 `z_loss_weight > 0` 时启用；两者均关闭时走 M6 原路径保证逐位兼容）：
  1. 在一个 optimizer step 内，先拉取本步全部 `accum = grad_accum_for_step(step)` 个微批（CPU 上整数张量极轻），预计算全步有效目标总数 $N_{\text{step}} = \sum_{k=1}^{\text{accum}} \sum (y_k \neq \text{ignore\_index})$；若 $N_{\text{step}} == 0$，直接抛出异常并禁止执行 `optimizer.step()`；
  2. 逐微批前向（不在显存同时保留多个计算图），调用 `model(..., loss_reduction="sum", z_loss_weight=cfg.z_loss_weight)`：
     - CE 部分：`F.cross_entropy(logits_fp32.reshape(-1, V), y.reshape(-1), ignore_index=ignore_index, reduction="sum")`；
     - Z-Loss 部分（仅 `z_loss_weight > 0` 且作用在有效位 `valid = (y != ignore_index)` 上）：
       $$z_i = \operatorname{logsumexp}(\text{logits\_fp32}_i, \text{dim}=-1), \qquad Z_{\text{sum}, k} = \sum_{i \in \mathcal{V}_k} z_i^2$$
     - 若单个微批 $N_k == 0$，令 `ce_sum = z_sum = logits.sum() * 0.0`（可反传零损失，绝不出 NaN）；
     - 该微批反传：`scaler.scale((ce_sum + z_loss_weight * z_sum) / N_step).backward()`（**不再额外除以 `grad_accum_steps`**）；
  3. **精确日志拆分**：
     - `train/ce_loss = sum(ce_sum) / N_step`（与 M6 纯交叉熵直接可比，作为 `LossSpikeTracker` 输入）
     - `train/z_loss = z_loss_weight * sum(z_sum) / N_step`
     - `train/loss = train/ce_loss + train/z_loss`
     - `train/logit_z_rms = sqrt(sum(z_sum) / N_step)`（全步精确均方根，绝不平均各微批 RMS）
     - `train/max_logit = max_k(max_logit_k)`（不挂载计算图）
     - `z_loss_weight == 0.0` 时完全跳过 `logsumexp` 计算，零额外开销。

#### 1.2.4 FlexAttention 真实探针与双后端降级策略（适配 `head_dim=96`）
`base_64m` 的真实规格为 `hidden_size=768, num_heads=8, num_kv_heads=4, head_dim=96`（非 2 的幂次；部分 PyTorch 2.5.x 版本的 FlexAttention 明确拒绝非 2 的幂次 `head_dim`，且旧版对非 128 倍数长度存在越界风险）。
- **四档后端 `doc_mask_backend: "auto" | "flex" | "sdpa_4d" | "manual"`**：
  - **`manual`**：构造 `[B, 1, T, T]` 布尔块对角因果掩码，复用 `model/attention.py` 的可广播掩码手写注意力；
  - **`sdpa_4d`**：构造 `[B, 1, T, T]` 布尔块对角因果掩码（`True` 表示允许关注），传给 `F.scaled_dot_product_attention(..., attn_mask=mask, is_causal=False)`（本地 Apple M5 / CPU / 精确参考及 CUDA 保底路径）；
  - **`flex`**：仅当在 CUDA、PyTorch 提供 `torch.nn.attention.flex_attention`、`attn_dropout_p == 0.0`、`not return_attn_weights` 且 `seq_len` 满足版本要求时执行。每次 forward 基于当前 batch 的 `doc_ids` 构建**唯一一份 `BlockMask`（`B=实际批量, H=None`，严禁广播 batch 维，严禁跨不同 batch 缓存实值掩码）**由全部 8 层共享；若构造掩码引发 `torch.compile` graph break，允许在编译模型外构造 `block_mask` 后作为参数传入；GQA 明确采用 `repeat_kv` + 普通 Flex 或不展开 KV + `enable_gqa=True` 二选一（按实测编译稳定性择一锁死），绝不在层内每次 forward 动态调用 `torch.compile()`；显式指定 `flex` 遇到不兼容时**直接报错，不允许静默回退**；
  - **`auto`（探针门禁）**：训练启动前使用真实模型的 `(head_dim, num_heads, num_kv_heads, dtype, micro_batch_size, seq_len)` 执行一次**编译前向 + 反向探针**，对比 `sdpa_4d` 确认无异常、数值误差合格、显存安全且吞吐确实优于 `sdpa_4d` 时锁定启用 `flex`，否则固定回退 `sdpa_4d` 并在日志中明确打印实际生效后端。**Flex 是性能优化，不是 M9 算法正确性的前置依赖。**

---

### 1.3 契约二：WSD 调度、动态 Batch 预热与全引擎动态 Token 账本

#### 1.3.1 WSD 学习率调度（`compute_wsd_lr`）
纯 Python 实现 `compute_wsd_lr(step, total_steps, max_lr, min_lr, warmup_steps, wsd_decay_steps, decay_style="1-sqrt")`，1-indexed `step ∈ [1, total_steps]`：
- 严格校验：`step == 0` 禁止传入；`warmup_steps + wsd_decay_steps > total_steps` 拒绝配置（推导出实际 `total_steps` 后再次复验）；
- 精确边界定义：
  - `warmup_steps == 0`：跳过预热，不发生除零；
  - `wsd_decay_steps == 0`：跳过退火，末步精确为 `max_lr`；
  - `warmup_steps + wsd_decay_steps == total_steps`：无 Stable 期，合法；
  - `warmup_steps == 0` 且 `wsd_decay_steps == total_steps`（Stage 3 配置支持 `wsd_decay_steps: "all"` 哨兵或显式整数）：第 1 步进入退火 `p = 1 / D`（2,290 步下 $lr_1 \approx 7.835 \times 10^{-4}$，下降 2.06% 平滑无奇异）；
  - `wsd_decay_steps == 1`：唯一退火步直接返回 `min_lr`；任意 `wsd_decay_steps > 0` 且 `step == total_steps` 时显式返回 `min_lr`（杜绝浮点尾差）。
- 三种退火公式（$p = \frac{\text{step} - (\text{warmup\_steps} + \text{stable\_steps})}{\text{wsd\_decay\_steps}} \in (0, 1]$）：
  - **`1-sqrt`（默认，V2 Stage 3 终点 `min_lr = 1e-5`）**：$\text{min\_lr} + (\text{max\_lr} - \text{min\_lr}) \cdot (1 - \sqrt{p})$
  - `linear`：$\text{min\_lr} + (\text{max\_lr} - \text{min\_lr}) \cdot (1 - p)$
  - `cosine`：$\text{min\_lr} + (\text{max\_lr} - \text{min\_lr}) \cdot \frac{1 + \cos(\pi p)}{2}$

#### 1.3.2 动态 Batch Size 预热与全引擎 8 处动态 Token 账本
- **核心约束**：固定 `micro_batch_size` 始终不变（防 `torch.compile` 重编译），**仅阶梯放大 `grad_accum_steps`**，**不联动跳变学习率**。
- **`BatchSizeSchedule`（纯 Python，不强求过度设计，前缀和 + 二分或固定三档闭式均可）**：
  - 配置：`grad_accum_schedule: list[int] | None = None`（CLI 支持 `--grad-accum-schedule 2 4 8`，`nargs="+" type=int`）与 `batch_warmup_steps: int = 0`；
  - 校验：启用时所有元素为正整数、非递减、末项必须严格等于满载 `grad_accum_steps`；`batch_warmup_steps` 按前 `K - 1` 档均匀切分（余数依次分摊到前几个预热档，并在单元测试锁死分配规则）；
  - **精确重算 Stage 1 步数与里程碑**（假设 L4 满载全局 `128` 窗口 = `131,072 tok/step`，例如 `micro_bs=32, grad_accum_schedule=[1, 2, 4]` 或 `micro_bs=16, [2, 4, 8]`，配 `batch_warmup_steps=1600`，即 800 步 `32K` + 800 步 `64K` + 满载 `128K`）：
    - 前 800 步累计 `26,214,400` tok；第 801～1,600 步累计至 `78,643,200` tok；
    - 当 $s \ge 1600$ 时，精确累计原始 Token 公式为 $C(s) = (s - 1000) \times 131{,}072$；
    - 吃满 **`1.50B` Token** 实际需要 **`12,444` 个完整 optimizer step**（而非粗估的 11,900 步）；
    - `milestone_tokens = 1_060_000_000` 首次命中在第 **`9,088` 步**（实际累计 `1,060,110,336` tok）；
    - 若执行与 M6（实测 `9,330 × 131,072 = 1,222,901,760` tok）的**等 Token 预算对照**，从 `milestone_1b.pt` 分叉后还应训练 **`1,242` 步（`162,791,424` tok）**。
- **全引擎 8 处同步动态化**（不再假设 `tokens_per_step` 为常量）：
  1. `config.py`：保留满载 `global_batch_size` / `tokens_per_step` 作为峰值属性，新增按 `step` 查询接口；
  2. `pretrain.py` 微批迭代器：每步按 `grad_accum_for_step(step)` 消费对应数量微批；
  3. 梯度归一化：改由契约一的 `N_step` 归一化；
  4. `train/tok_per_sec`：分子改为当前步实际消费原始 Token 数 `tokens_at_step(step)`；
  5. `max_steps == 0` 总步数推导：取满足 `samples_before_step(S + 1) <= N * epochs` 的最大完整步数 `S`（其中 `N = len(dataset) = floor((total_tokens - 1) / seq_len)`）；
  6. **双本 Token 账本**：同时记录 `raw_tokens_seen`（原始窗口 Token 累计）与 `valid_targets_seen`（实际参与 Loss 的非忽略目标数累计）；
  7. ETA 估算：按「剩余待消费原始 Token ÷ 本次启动以来的实测平均 `tok/s`」计算，不再按步数线性外推；
  8. `DeterministicSampleCursor`（纯 NumPy，保留 `DeterministicWindowSampler` 兼容 M6）：按 `samples_before_step(step) + micro * micro_bs` 定位全局样本偏移；若微批跨 epoch，先取当前 epoch 置换余部再衔接下一 epoch 置换开头（同一 epoch 内零重复；跨 epoch 交界允许出现相同索引，**严禁为去重额外跳过样本**）。

---

### 1.4 契约三：断点状态继承矩阵（`resume` vs `init_from`）与离线 FP32→FP64 SWA

#### 1.4.1 `resume` vs `init_from` 13 项状态继承矩阵
完整断点（`utils/checkpoint.py` 增量增强）新增写入 `model_config`、词表指纹、数据摘要与调度身份信息；旧 M6 断点可由同目录配置快照补验。所有身份校验必须在清空或修改 `metrics.jsonl` 之前执行；新阶段必须使用独立 `output_dir`；同一阶段若 `--resume auto` 命中已有本阶段断点，优先恢复本阶段断点而不重复触发 `init_from`。

| 状态项 | 同阶段断线 `resume` | 跨阶段接力 `init_from` |
| :--- | :--- | :--- |
| 模型权重（FP32 主权重） | 恢复 | 恢复 |
| AdamW 一/二阶矩 | 恢复 | 按 `init_optimizer`（默认 `True`） |
| AdamW 参数内部 `step` | 恢复 | `init_optimizer=True` 时必须恢复 |
| 本阶段训练 `step` | 恢复 | 重置为 `0` |
| 本阶段 `raw_tokens_seen` / `valid_targets_seen` | 恢复 | 重置为 `0` |
| 跨阶段 `cumulative_tokens_seen` | 恢复 | 继承母断点累计值 |
| 数据采样游标 | 恢复（强校验配方/seed/数据摘要/阶梯/total_steps） | 新数据集从头开始 |
| `rng_state` | 恢复 | 按新阶段 `seed` 初始化 |
| `best_val_bpb` / `best_val_step` | 恢复 | 重置为 `inf / 0` |
| `spike_tracker` | 恢复 | 重置 |
| `GradScaler` 与跳步计数 | 恢复 | 重新初始化 |
| `swanlab_run_id` / `wandb_run_id` | 恢复续接 | 创建新 run |
| `metrics.jsonl` | 截断对齐至断点步（清理残缺尾行与超前记录）后续写 | 新目录新建 |

- **四条硬保护规则**：
  1. **`init_optimizer=True` 严禁静默降级**：若 `init_from` 指向缺少 `optimizer` 字段的轻量权重（如 `final_model.pt` / `best_model.pt`），**立即报错中止**；需要冷启动时必须显式设 `init_optimizer: false`。
  2. **优化器后端与新超参对齐**：沿用 `pretrain.py` 的 `_restore_optimizer_backend` pre-hook；加载后严格校验参数组数量、顺序、参数形状与 `tie_word_embeddings` 绑定，并将新阶段的 `betas`、`eps`、`weight_decay` 覆写回参数组（防止旧阶段配置反向污染新阶段），LR 由新阶段调度器控制。
  3. **跨阶段母断点约定**：跨阶段接力一律显式指向完整末步断点（`checkpoints/step_<last>.pt`，并在末步额外写出一份 `final_checkpoint_path` 记录到 `summary.json`），绝不使用轻量 `best_model.pt` / `final_model.pt` / SWA 权重作为跨阶段母断点。
  4. **确定性续训实验铁律**：20 步连跑 vs 10+10 断线续训实验必须从头到尾固定同一个 `total_steps=20` 并在第 10 步中断，绝不能先跑 `max_steps=10` 再改成 `20`。

#### 1.4.2 退火末段离线 5 点 SWA（FP32 快照 + FP64 累加 + 共享权重防覆盖）
- **快照采集（训练期只拍照、绝不改写训练权重）**：
  - Stage 3 配置 `swa_save_count: 5`、`swa_start_fraction: 0.7`、`swa_save_dtype: "fp32"`（5 份 FP32 轻量权重共约 `1.23 GB`，杜绝先落成 BF16 丢精度导致 FP64 平均救不回来的问题）；
  - 启动时预先把 5 个步点整数化并去重（必含 `total_steps` 末步，若步数不足导致去重后少于 `swa_save_count` 直接拒绝配置），存入独立目录 `output_dir/swa_ckpts/swa_step_<N>.pt`（**严禁进入普通 `keep_last` 清理范围**）；
  - 同阶段 `--resume` 时校验 `swa_ckpts/` 下已有快照的阶段身份与预期步点，防止混入上次失败实验的残留权重。
- **离线合并严格顺序（`src/llm_lab/train/swa.py` + `scripts/merge_weights.py`）**：
  1. 在原始 `state_dict` 上剥离 `_orig_mod.` / `module.` 前缀，拒绝剥离后出现重复键；
  2. 强校验全部源文件的 `model_config` 核心架构、词表大小、键集合、张量形状、dtype 与全部数值有限性（无 NaN/Inf）；
  3. **绑定权重防静默覆盖**：当 `tie_word_embeddings=True` 时，**在加载进模型之前**先校验每个源文件的 `embed_tokens.weight` 与 `lm_head.weight` 逐元素完全相等，随后只平均一次共享矩阵，再写回两个键；
  4. 所有浮点张量统一升至 **`float64`** 做加权累加（默认等权；预留 `--weights` 自定义系数，强校验有限、非负、总和 `> 0` 且数量与源文件一致），非浮点张量要求所有源文件完全一致且不参与平均；
  5. 用原生 `ModernLLM` 严格加载合并后的 `state_dict`，复验 `embed_tokens.weight is lm_head.weight` 绑定关系，写入 `extra["merge_meta"]`（源路径、系数、SHA-256、存储精度），可选 `--export-hf` 导出标准 HF `Qwen3ForCausalLM` 目录。

---

## 2. 契约四：三段式数据课程（2.40B 满血）、去污染防火墙与双层选模协议

### 2.1 三段式体量总览（净文本预算严格为 **train-only**，沿用 M1 `12288` 词表 `~3.2 B/tok`）

| 阶段 | WSD 角色 | 净文本预算（Train-Only） | 过 M1 分词后 Token | `uint16` `.bin` 体积 | 诊断副尺（额外切出） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1：通用泛读** | Warmup + Batch Warmup + Stable 前段 | **`4,800 MB`** | **`~1.50B tok`** (62.5%) | `~3.0 GB` | 沿用冻结 M1 `val.bin` |
| **Stage 2：Mid-training 精读** | Stable 后段（继承动量，`lr=8e-4`） | **`1,900 MB`** | **`~0.60B tok`** (25.0%) | `~1.2 GB` | `val_diag.bin`（配额 **`3.5 MB`** / `~1.1M tok`） |
| **Stage 3：WSD 退火冲刺** | `1-sqrt` Decay（`8e-4 → 1e-5`）+ 5 点 FP32 SWA | **`950 MB`** | **`~0.30B tok`** (12.5%) | `~0.6 GB` | `val_diag.bin`（配额 **`3.5 MB`** / `~1.1M tok`） |
| **三阶段总计** | — | **`7,650 MB`** | **`~2.40B tok`** | **`~4.8 GB`** | 极轻量（L4 全量约 1 秒） |

### 2.2 已核实可直读数据源采购清单（已剔除无正文 `python-edu` 与未核实源）

通过 **① 数据源分档（引入 `cosmopedia-v2` 教科书、`project-numina/NuminaMath-1.5` 分步题解与 `COIG-CQIA` 纯文本知识问答）+ ② 逐段加严清洗长度门槛（Stage 2 中文/百科 `min_chars=250`，Stage 3 `min_chars=300`）+ ③ 不同分片种子（`42 / 142 / 242`）与 `seen_fps.bin` 跨阶段零重复** 拉开三阶段真实质量梯队：

#### Stage 1（`4,800 MB`，`seed=42`，标准清洗门槛；优先逐类复用 M6 `v1_1b` 过污染检测后增量补齐）
> **M6 复用路径与精确逐类缺口**：默认检查 `/content/drive/MyDrive/llm-lab/data/v1_1b/clean/`（可通过 `--reuse-clean-dir` 指定；目录缺失时自动切换从零采购）。M6 已清洗正文**不再二次调用 `clean_document`**（避免 HTML 反转义等非幂等副作用），仅重跑指纹核验、M1 排除、M8 污染检测与跨类去重；若某类超额则按固定 `seed` 确定性选取完整文档不截断，不足则逐类独立补齐（整篇文档边界允许每类净字节偏差 `±0.5%` 或单篇上限）：

| 类别 | 占比 | 目标净字节 | M6 已有（基准参考） | 至少需补 | 主用公开源（+ 备选兜底源） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `zh_general` | 48% | **2,304 MB** | 1,949.98 MB | ~354 MB | 主：`opencsg/Fineweb-Edu-Chinese-V2.1` (`4_5`) |
| `zh_wiki` | 18% | **864 MB** | 780.00 MB | ~84 MB | 主：`wikimedia/wikipedia` (`20231101.zh`) → 备：`lars1234/baidu-baike-dataset` |
| `code` | 14% | **672 MB** | 467.62 MB | ~204 MB | 主：`openbmb/UltraData-Code` (`data/UltraData-Code-L2/py`) → 备：`codeparrot/codeparrot-clean` |
| `en_general` | 12% | **576 MB** | 390.02 MB | ~186 MB | 主：`openbmb/Ultra-FineWeb` (`data/ultrafineweb_en`) → 备：`wikimedia/wikipedia` (`20231101.en`) |
| `math` | 8% | **384 MB** | 312.02 MB | ~72 MB | 主：`HuggingFaceTB/finemath` (`finemath-4plus`) → 备：`project-numina/NuminaMath-1.5` (`data`) |

#### Stage 2（`1,900 MB`，`seed=142`，排除 Stage 1 指纹；中文/百科 `min_chars=250`；数学 + 代码 = **`40%`**）
| 类别 | 占比 | 目标净字节 | 主用公开源（+ 备选兜底源）与明确提取规则 |
| :--- | :---: | :---: | :--- |
| `zh_edu_hq` | 30% | **570 MB** | 主：`opencsg/Fineweb-Edu-Chinese-V2.1` (`4_5` 新分片长文，`text`) |
| `zh_wiki_hq` | 20% | **380 MB** | 主：`wikimedia/wikipedia` (`20231101.zh`, `text`) → 备：`lars1234/baidu-baike-dataset` |
| `code_hq` | 22% | **418 MB** | 主：`openbmb/UltraData-Code` (`data/UltraData-Code-L2/py`, `content`/`text`) → 备：`codeparrot/codeparrot-clean` |
| `math_reasoning` | 18% | **342 MB** | 主：`project-numina/NuminaMath-1.5` (`data`, `problem + solution`) → 备：`HuggingFaceTB/finemath` (`finemath-4plus`, `text`) |
| `en_textbook` | 10% | **190 MB** | 主：`HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`, **明确仅提取 `text` 列**) → 备：`openbmb/Ultra-FineWeb` (`data/ultrafineweb_en`) |

#### Stage 3（`950 MB`，`seed=242`，排除 Stage 1 + 2 全量 train & diag 指纹；中文/百科 `min_chars=300`；数学 + 代码 = **`47%`** + `8%` 纯文本知识问答）
| 类别 | 占比 | 目标净字节 | 主用公开源（+ 备选兜底源）与明确提取规则 |
| :--- | :---: | :---: | :--- |
| `zh_edu_elite` | 23% | **218.5 MB** | 主：`opencsg/Fineweb-Edu-Chinese-V2.1` (`4_5` 长篇深度教育文，`text`) |
| `zh_wiki_elite` | 12% | **114.0 MB** | 主：`wikimedia/wikipedia` (`20231101.zh`, `text`) → 备：`lars1234/baidu-baike-dataset` |
| `math_elite` | 25% | **237.5 MB** | 主：`project-numina/NuminaMath-1.5` (`data`, `problem + solution`) → 备：`HuggingFaceTB/finemath` (`finemath-4plus`) |
| `code_elite` | 22% | **209.0 MB** | 主：`openbmb/UltraData-Code` (`data/UltraData-Code-L2/py`) → 备：`codeparrot/codeparrot-clean` |
| `en_textbook_elite` | 10% | **95.0 MB** | 主：`HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`, **明确仅提取 `text` 列**) → 备：`openbmb/Ultra-FineWeb` |
| `zh_qa_knowledge` | 8% | **76.0 MB** | 主：`m-a-p/COIG-CQIA`（递归扫描多子目录 `.jsonl`，按 `instruction/input/output` 严格格式化为 `问题：...\n\n解答：...` 纯文本）→ 备：停靠点 4 探活确认的中文知识问答源（若净有效容量不足 76 MB，按实落盘并由 `zh_edu_elite` 透明补足余量，严禁硬塞未核实源） |

- **`download.py` 通用化升级契约**：
  - 数据源声明扩展为 `repo + revision (默认 main) + path/glob + format (auto/parquet/jsonl) + extractor`；
  - 新增**递归目录枚举与通用 `.jsonl / .jsonl.gz` 流式读取**；
  - 问答提取器强校验字段类型为字符串、非空问题与非空答案、多轮角色交替顺序（严禁把 list/dict 直接 `str()` 后入库）；
  - **控制符三重拦截**：在**原文、清洗后、分词编码后**三处检查全部 `SPECIAL_TOKENS`（`<|endoftext|>`、`<|im_start|>`、`<|im_end|>`、`<think>` 等全部保留控制符，不仅限 EOS），命中即丢弃并记录 `rejected["special_token"]`。

### 2.3 三重防火墙、指纹双轨规范与诊断副尺抽样协议
1. **防火墙 ①（M1 冻结验证集排除）**：沿用 `prepare_v1_data.py` 的可获得指纹排除机制，预加载 `data/clean/val.jsonl` 525 篇已保存正文与 `fingerprint` 字段（如实说明不包含不存在的清洗前原文指纹），命中丢弃计入 `rejected["val_overlap"]`；严禁写入任何 M1 冻结目录。
2. **防火墙 ②（M8 污染检测器接口与真实覆盖边界）**：
   - 必须调用 **`hits = index.check_text(text)`**（或显式解包 `contaminated, hits = index.is_contaminated(text)`），**严禁裸写 `if index.is_contaminated(text):`**（因返回二元组恒为真会导致 100% 拒绝！）；
   - 如实记录并向审计报告输出 M8 检测器真实覆盖率：冻结 `data/eval/` 共 `1,160` 题，其中 **`1,106` 题进入有效匹配索引**（`983` 题走 13-gram + `123` 题走短题直接匹配；`54` 题豁免：`40` 道 `arithmetic_v1` 纯算式 + `14` 道极短题）；所有最终保留的 train 与 diag 文档对该检测器命中数严格为 **`0`**；
   - 性能纪律：先把廉价规则清洗与指纹去重放在污染检测之前，索引全程只构建一次，每处理固定净字节打印吞吐、拒绝率与 ETA；停靠点 4 先跑 100 MB 多领域样本实测吞吐后再按需决定是否开多进程池。
3. **防火墙 ③（指纹双轨与紧凑 `seen_fps.bin`）**：
   - 统一规定：`full_fp = hashlib.sha256(text.encode("utf-8")).hexdigest()`（64 字符十六进制，用于 `assign_split` 与审计），`short_fp = bytes.fromhex(full_fp)[:16]`（真正的 16 字节摘要，绝不截取十六进制字符串前 16 位）；
   - `seen_fps.bin` 加载时校验文件字节数为 16 的整数倍、记录数与配套 `seen_fps.meta.json` 中的 `sha256` 一致。
4. **Stage 2 / Stage 3 同分布诊断副尺（`val_diag.bin`）防偏斜协议**：
   - 对每类清洗并过完防火墙后的候选文档，按 `assign_split(full_fp, val_ratio=0.01)` 划入 1% 候选验证桶（剩余 99% 进入训练集，直至该类达到 train-only 净字节预算）；
   - 从候选验证桶中**按本阶段各类别目标比例分配 `3.5 MB` 配额**，每类内按 `full_fp` 确定性排序抽取完整文档构成 `val_diag.bin` + `val_diag.meta.json`（**绝不按“先到先得”截断导致偏向第一个类别**）；
   - 候选验证桶中未被选中的文档**严禁回流本阶段训练集**；本阶段全部 `train` 与 `diag`（含未中选的候选验证桶或至少全部落盘 train+diag，推荐全阶段所有已见保留文档）均写入阶段 `seen_fps.bin`，确保 Stage 3 同时排除 Stage 1 和 Stage 2 的全部 train 与 diag 文档。

### 2.4 双层验证与最终正式底座唯一选模规则（杜绝 M8 测试集泄露）

| 指标 | BPT / 口径来源 | 用途 | 是否参与选模 |
| :--- | :--- | :--- | :---: |
| **M1 全量 `val_bpb@1024`** | M1 `val.meta.json` BPT (`3.2363`)，老口径关闭 DocMask/Z-Loss | 主训练验证、更新 `best_model.pt`、**`raw 末步` vs `5 点 SWA` 唯一决胜尺** | **是（唯一）** |
| **M1 全量 `val_bpb@256`** | 同上 | 跨版本历史横向对照（M2/M4/M5/M6） | 否 |
| **Stage 2/3 `diag_val_bpb`** | 独立加载 `val_diag.meta.json` 并用**副尺自己的 BPT** 换算，老口径 | 阶段新域学习进展与偏科/过拟合预警 | 否 |
| **M8 冻结考场（1,160 题）** | 冻结 `data/eval/manifest.json` 校验 | **锁定正式底座后的最终独立测试** | **严禁参与选模** |

- **三项硬修补**：
  1. 修复 `pretrain.py`：`best_model.pt` **仅当 `val["full"] == True`（全量 M1 验证）且 `val["val_bpb"] < best_bpb` 时才允许更新**，杜绝抽样验证污染最佳模型选择；
  2. `diag_val_bin` 与 `diag_val_meta` 必须成对配置，启动时独立校验 `vocab_size`、`tokenizer_sha256`、`total_tokens` 并使用副尺自己的 `bytes_per_token` 换算 `diag_val/bpb`；
  3. **选模先后顺序**：Stage 3 训完并离线合成 `swa_model.pt` 后，先用 **M1 全量 `val_bpb@1024`** 在 `final_model.pt`（raw）与 `swa_model.pt`（5 点 SWA）之间择优（平局默认 `raw`）锁定 `V2-M9-anneal` 正式底座；锁死之后再对两者跑 M8 全量独立考场并透明披露全部结果。

---

## 3. Colab CPU 备数 + Colab L4（24 GB BF16）实训与诚实时间预算

### 3.1 端到端数据与训练 I/O 铁律
1. **本地 Mac**：只写代码、配方 YAML 与单测并推 GitHub；冻结极小资产（M1 `tokenizer/` + M1 `val.{bin,meta.json,jsonl}` + M8 `data/eval/`，合计 ~5 MB）持久存于 Drive `/content/drive/MyDrive/llm-lab/frozen/`。
2. **Colab 普通 CPU 实例跑备数（零耗 L4 GPU 额度）**：在 `/content/work/` 顺序完成 Stage 1（优先从 Drive `data/v1_1b/clean/` 逐类复用补齐）→ Stage 2 → Stage 3 的拉取、清洗、三重防火墙审计、Rust 批量 `uint16` 打包与回读校验，整文件备份至 Drive `/content/drive/MyDrive/llm-lab/data/v2_2.4b/stage{1,2,3}/`。
3. **Colab L4 GPU 实训**：每次开训前将当阶段 `train.{bin,meta.json}`、可选 `val_diag.{bin,meta.json}`、冻结 `tokenizer/` 与 `val.{bin,meta.json}`、以及所需上一阶段母断点拷入本地高速盘 `/content/data/`；Checkpoints、FP32 SWA 快照、`metrics.jsonl` 与 HF 导出实时写回 Drive `/content/drive/MyDrive/llm-lab/runs/v2_m9_stage{1,2,3}/`。

### 3.2 基于 M6 实测的诚实 L4 算力预算与标定矩阵
M6 在 Colab L4 上实测（BF16 + `torch.compile` + `micro_bs=32, accum=4`，显存 `11.4 / 23.0 GB`）吞吐为 **`~70.8K tok/s`**（`1.223B` 耗时 4h 56m / 14.71 计算单元）。M9 叠加 DocMask 与 Z-Loss 后按 **`~60K～70K tok/s`** 诚实估算，`~2.40B Token` 纯训练耗时约 **`9.5～11.0 小时 L4`（约 ~28～32 计算单元）**：
- **停靠点 4 实机 20 步标定**（**必须等 `torch.compile` 预热完成后测满载 20 个完整 optimizer step**，绝不拿 Stage 1 前 20 步小批量代表满载性能）：
  - 横向对比 4 组：`M6 原路径` vs `M9 + sdpa_4d` vs `M9 + flex`（若探针通过）以及 `micro_bs=16` vs `32`，记录实际生效后端、峰值显存、中位 `tok/s` 与重编译次数，并跑一次实机断点中断恢复验证。
- **三阶段正式配方（命名严格统一，V2 YAML 显式写全关键参数，不隐式继承 M6 默认值）**：
  - **`configs/train/pretrain_v2_stage1_64m.yaml`**：`~1.50B tok`（**`12,444` 步**），`lr_schedule: wsd`, `lr: 8.0e-4`, `min_lr: 1.0e-5`, `warmup_steps: 400`, `wsd_decay_steps: 0`, `grad_accum_schedule: [1, 2, 4]`（`micro_bs=32`）或 `[2, 4, 8]`（`micro_bs=16`，按标定锁死），`batch_warmup_steps: 1600`, `document_masking: true`, `z_loss_weight: 1.0e-4`, `milestone_tokens: 1060000000`（约 **6.0～6.8h**，支持随时 `--resume auto` 分两段跑）。
  - **`configs/train/pretrain_v2_stage2_64m.yaml`**：`~0.60B tok`（`~4,580` 步），`init_from: <stage1 末步完整断点>`, `init_optimizer: true`, `lr_schedule: wsd`, `lr: 8.0e-4`, `warmup_steps: 0`, `wsd_decay_steps: 0`, `batch_warmup_steps: 0`, `document_masking: true`, `z_loss_weight: 1.0e-4`, `diag_val_bin/meta: stage2/val_diag.*`（约 **2.3～2.8h**）。
  - **`configs/train/pretrain_v2_stage3_anneal_64m.yaml`**：`~0.30B tok`（`~2,290` 步），`init_from: <stage2 末步完整断点>`, `init_optimizer: true`, `lr_schedule: wsd`, `lr: 8.0e-4`, `min_lr: 1.0e-5`, `warmup_steps: 0`, `wsd_decay_steps: all`, `wsd_decay_style: 1-sqrt`, `document_masking: true`, `z_loss_weight: 1.0e-4`, `diag_val_bin/meta: stage3/val_diag.*`, `swa_save_count: 5`, `swa_start_fraction: 0.7`, `swa_save_dtype: fp32`（约 **1.2～1.4h**）。
  - **阶段间人工门禁**：Stage 1 → Stage 2 → Stage 3 之间必须先核验上一阶段末步完整断点完整性、BPB 与稳定性指标，再启动下一阶段。

---

## 4. 可判定硬核验收标尺（先定标尺，再写代码）

| 序号 | 验收项 | 可判定量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **Document Masking 隔离与数值等价** | ① 固定文档边界、关闭 dropout，仅对后篇位置构造标量目标 $L_{\text{后篇}}$，验证 $\max \left|\partial L_{\text{后篇}} / \partial H_{\text{前篇输入}}\right| == \mathbf{0.0}$；② 非原地屏蔽 `x == EOS` 处目标为 `-100` 且保留原有 `-100`，正文末字预测 `EOS` 正常算 Loss；③ 零有效目标微批零 NaN，全步零有效目标硬报错；④ `manual` 4D / `sdpa_4d` 在 FP32 下前向与参数梯度最大绝对误差 **`< 1e-5`**；CUDA 下经探针启用的 `flex` 相对 FP32 参考满足绝对+相对容差（`atol/rtol` 实机定标）；⑤ 关闭全部特性时与 M5/M6 原输出逐位一致且 `state_dict` 键零变化 |
| **2** | **Z-Loss、WSD 与动态 Batch 确定性续训** | ① `z_loss_weight=0` 零开销且误差 `== 0.0`；开启时严格按全步 $N_{\text{step}}$ 归一化，日志准确拆分 `ce_loss / z_loss / logit_z_rms / max_logit`；② WSD 8 项边界条件与三种曲线（`1-sqrt` / `linear` / `cosine`）单测 100% 通过；③ **缩短测试阶梯并覆盖跨档、跨 epoch、跨退火边界**，同时开启全部 M9 机制，固定同一 `total_steps` 对比连跑 vs 中断 `--resume auto`，验证样本索引、LR、AdamW 动量、Loss 与全部权重最大绝对误差 **`< 1e-6`**；④ `init_from` 13 项状态继承矩阵与 `init_optimizer=True` 遇轻量权重硬报错单测全绿 |
| **3** | **离线 FP64 SWA 合并精度与防覆盖** | ① FP64 累加结果相对独立 FP64 参考最大绝对误差 **`< 1e-6`**（FP32/BF16 落盘按对应 dtype 精度分别验证）；② 自动剥离 `_orig_mod.`、加载前校验共享权重双键逐元素相等（拒绝不一致源文件）、拒绝架构不匹配源文件；③ 合并权重导出 HF `Qwen3ForCausalLM` 在 FP32 下与原生 `ModernLLM` 全量 logits 最大绝对误差 **`< 1e-5`** |
| **4** | **本地 `tiny_15m` 配方消融闭环（3A）** | 固定相同原始 Token 预算、样本流、seed 与评估集，本地跑通「M6 Cosine 基线 vs M9 全套配方（含 WSD 退火 + 5 点 SWA）」端到端配方对照（明确为整套配方对照，不做单机制归因），产出完整指标表与日志 |
| **5** | **V2 三段式语料审计与完整性（3B & 停靠点 4）** | ① Stage 1/2/3 各阶段与各类别净字节满足目标容差（单类偏差 `<= ±1%` 或单篇上限，总 Token 落在 `2.25B ～ 2.55B`）；② 报告 M8 冻结考卷总题数、可索引题数（`1,106/1,160`）、豁免题数及原因，全部保留 train 与 diag 对当前污染检测器命中数 **`== 0`**；③ 与 M1 `val.jsonl` 重叠 **`== 0`**，三阶段及 train/diag 间指纹交集 **`== 0`**；④ 随机抽篇回读解码 100% UTF-8 字节无损，完整记录 SHA-256 审计清单 |
| **6** | **Colab L4 全程工程稳定性与双层监控** | `base_64m` 完整跑完三阶段 `~2.40B Token`：全程 **`NaN / Inf == 0`**、连续跳步 `== 0`、全阶段 `spike_count <= 3`（单次异常须记录审计原因）、`train/max_logit` 稳定无发散；记录各阶段首末 M1 主尺与 Stage 2/3 副尺 BPB 差值（注：退火陡降作为实验观测结论记录，不与工程正确性混淆） |
| **7** | **正式底座锁定与 M8 独立大考结果** | ① 先按 **M1 全量 `val_bpb@1024`** 在 `raw 末步` 与 `5 点 SWA` 间择优（平局默认 `raw`）锁定正式底座，再统一跑 M8 全量 1,160 题独立测试；② 对比 M6 实测基线（`Val BPB@1024 = 1.1537` / `@256 = 1.2386`），要求正式底座 M1 `Val BPB@1024` 至少改善 **`>= 0.05`**（即 `< 1.104`），并报告 M8 选择题 `acc_norm` / `mean_margin` 配对差值，**分开报告 40 题 CMATH 与 40 题基础算术**，同时披露 `raw` 与 `SWA` 完整成绩 |
| **8** | **全量回归与环境透明审计** | 全量 `.venv/bin/pytest`（M0～M9）**100% 通过**，`ruff check` 0 告警；验收报告如实记录执行用例总数、skip 用例数与原因、运行设备与 PyTorch 版本（本地无 CUDA 时明确标注 Flex 仅在停靠点 4 L4 实机验收，不将 skip 记为通过） |

---

## 5. 代码落点与交付边界清单

- **停靠点 1（模型接口与数学机制，零训练引擎依赖）**
  - `src/llm_lab/model/minimal_lm.py`：`LMOutput` dataclass 向后兼容追加可选统计字段
  - `src/llm_lab/model/llm_modern.py`：`compute_document_ids_and_positions`、`mask_cross_document_targets`、`compute_z_loss`、`probe_flex_attention_support`、`ModernAttention` / `ModernBlock` / `ModernLLM` keyword-only 扩展与 Flex/4D 双后端
  - `src/llm_lab/model/__init__.py`：惰性导出新增公开符号
  - `tests/test_m9_docmask_zloss_torch.py`：标尺 1 全项覆盖（$\partial L_{\text{后篇}} / \partial H_{\text{前篇输入}} = 0$、全忽略防 NaN、非原地保留原 `-100`、Z-Loss 掩码口径、后端等价与默认兼容）
- **停靠点 2（预训练引擎 V2、断点契约与离线 SWA，使用合成 bin/meta 独立验收）**
  - `src/llm_lab/utils/checkpoint.py`：完整断点附加身份元数据（`model_config`/词表/数据/调度摘要）、保留向后兼容加载与明确缺失校验
  - `src/llm_lab/train/config.py`：向后兼容扩展 `PretrainConfig`（统一命名：`lr_schedule`, `wsd_decay_steps`, `wsd_decay_style`, `document_masking`, `mask_cross_doc_targets`, `doc_mask_backend`, `z_loss_weight=0.0`, `batch_warmup_steps`, `grad_accum_schedule`, `init_from`, `init_optimizer`, `milestone_tokens`, `swa_save_count`, `swa_start_fraction`, `swa_save_dtype`, `diag_val_bin`, `diag_val_meta`）及全字段边界校验（NaN/Inf 拒绝、成对校验、阶梯非递减校验）
  - `src/llm_lab/train/schedule.py`：`compute_wsd_lr`（8 项边界）、`BatchSizeSchedule`、`DeterministicSampleCursor`（保留 `DeterministicWindowSampler`）
  - `src/llm_lab/train/pretrain.py`：全步有效目标归一化、全引擎 8 处动态 Token 账本（双本账 + Token 口径 ETA）、13 项状态继承矩阵、`metrics.jsonl` 断点截断对齐、`best_model.pt` 仅由 M1 全量 `val["full"]` 更新、副尺独立 BPT 校验、里程碑只读快照与退火末段 FP32 SWA 快照采集
  - `src/llm_lab/train/swa.py`：离线 FP64 精确权重平均、共享权重加载前逐元素一致性校验、元信息与 SHA-256 落盘
  - `src/llm_lab/train/__init__.py`：惰性导出所有新增纯 Python 与 Torch 符号
  - `scripts/run_pretrain.py`：扩展全部新字段 CLI 解析（`--grad-accum-schedule` 用 `nargs="+" type=int`，布尔项用 `BooleanOptionalAction`）
  - `scripts/merge_weights.py`：离线 SWA / 加权合并与 `--export-hf` CLI
  - `tests/test_m9_schedule_pure.py`：纯 Python 单测（WSD 边界、动态 Batch 阶梯、游标跨 epoch、配置校验、CLI 解析，不触发 `import torch`）
  - `tests/test_m9_engine_swa_torch.py`：全特性开启下跨档/跨 epoch/跨退火续训 `< 1e-6`、13 项状态继承、`init_optimizer=True` 遇轻量权重硬报错、`metrics.jsonl` 截断对齐、副尺独立 BPT、FP32→FP64 SWA 与共享权重防覆盖、HF 导出误差 `< 1e-5`
- **停靠点 3（3A 本地消融 + 3B 三段式去污染数据管线，分别独立验证汇报）**
  - **3A**：`configs/train/pretrain_v2_smoke_15m.yaml`、`scripts/run_m9_local_ablation.py`
  - **3B**：`src/llm_lab/data/download.py`（`repo+revision+path/glob+format+extractor`、递归 `.jsonl/.jsonl.gz`、严格问答纯文本提取）、`src/llm_lab/data/clean.py`（支持可选 `min_chars` 覆盖与特殊控制符拦截）、`src/llm_lab/data/pack.py`（编码后检查全部保留控制 Token）、`configs/data/pretrain_v2_stage{1,2,3}.yaml`、`configs/train/pretrain_v2_stage1_64m.yaml`、`configs/train/pretrain_v2_stage2_64m.yaml`、`configs/train/pretrain_v2_stage3_anneal_64m.yaml`、`scripts/prepare_v2_data.py`、`tests/test_m9_data_v2_pure.py`
- **停靠点 4 & 5（Colab CPU 备数 + L4 标定与三阶段满血实训）**
  - Colab CPU 100 MB 吞吐实测 + 三段式语料落盘 Drive 审计 → L4 4 组满载 20 步标定与实机断点恢复验证 → Stage 1 / Stage 2 / Stage 3 分段门禁实训 → 离线 FP64 SWA 合并与 M1 全量 `val_bpb@1024` 正式底座锁定
- **停靠点 6（独立验收与学习沉淀收口）**
  - `docs/M9-pretrain-v2/README.md`：M9 深度复盘与学习笔记
  - `docs/benchmarks.md`：填入 `V2-M9-anneal` 实测全列分数与 SwanLab 链接
  - `docs/ROADMAP.md`：勾选 M9 并链接学习笔记

---

## 6. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码与单测，严禁越界提前做下一停靠点；沙盒内仅运行 `ruff` 与纯 Python 非 `torch` 测试（避开含 `torch` 的测试）。
- **主 Agent**：负责方案定稿、派单、在沙盒外运行全量 `.venv/bin/pytest` 与本地消融冒烟验收、组织 Colab CPU 备数与 L4 实训命令、以及锁定正式底座后的 M8 全量独立验收，向用户汇报真实实测结果后再推进下一停靠点。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
