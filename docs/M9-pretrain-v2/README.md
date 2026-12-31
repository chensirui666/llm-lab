# M9 学习与复盘笔记：现代预训练配方升级与三段式课程（`V2-M9-anneal`）

> **核心定位**：**零改动 M5 `base_64m`（`61,356,288` 参数，`head_dim=96`，HF `Qwen3ForCausalLM` 100% 兼容）模型权重结构**，纯粹通过**5 项前沿预训练机制升级 + 三段式 2.64B 净 Token 数据课程 + M8 13-gram 全程防污染**，锻造出 V2 阶段（M10～M16）唯一父基座 **`V2-M9-anneal`**（也是 M18 MoE 同激活算力对比的 64M Dense 标杆）。
>
> 完整设计方案见 [M9-plan.md](./M9-plan.md)，六项预训练升级交互式原理动画见 [m9_pretrain_v2_animation.html](./m9_pretrain_v2_animation.html)（浏览器离线直接打开，支持方向键/空格翻页与参数互动）。

---

## 1. 本关造出的具体实体与核心升级

### 1.1 五项预训练机制升级
1. **流式 Document Masking + 篇内 RoPE 重置 + 跨篇目标屏蔽 + 步内有效目标归一化**（[llm_modern.py](../../src/llm_lab/model/llm_modern.py)）：
   - 按 `<|endoftext|>` 实时派生 `doc_ids` 与篇内重置 `position_ids`，严格阻断拼接窗口内跨篇注意力泄漏（实测跨篇梯度 `0.000e+00`）；
   - 非原地屏蔽跨篇预测目标（`x == EOS → y = -100`），按整步有效目标数 `N_step` 精确归约梯度；
   - **FlexAttention / 4D SDPA 双后端 + 真实形状启动探针**：实测 Colab L4（PyTorch `2.14.1+cu130`）`head_dim=96` 顺利解锁 `FlexAttention`，吞吐 **`64,230 tok/s`**，比 4D SDPA（`55,562 tok/s`）提速 **`+15.6%`**；验证阶段严格保持 M1～M6 无掩码口径确保历史可比。
2. **输出端 Z-Loss（`1e-4`）**：仅作用于有效目标位 logits 的 $\log^2 \sum_j e^{z_j}$，稳定长程高学习率训练（Stage 2 + Stage 3 合计 `8,371` 步全程 **`spike_count = 0`**），拆分监控 `ce_loss / z_loss / logit_z_rms / max_logit`。
3. **动态 Batch Size 预热**（[pretrain.py](../../src/llm_lab/train/pretrain.py)）：固定 `micro_batch_size=32`，Stage 1 前 `1,600` 步（~`78.6M` tok）分档提升 `grad_accum_schedule=[1, 2, 4]`（`32K → 64K → 128K tok/step`），配合 `DeterministicSampleCursor` 保证任意断点精确续训（Colab 实测续训 `loss_diff = 0.000e+00`、`max_weight_diff = 0.000e+00`）。
4. **WSD 学习率调度（`1 - sqrt(p)`）与 13 项跨阶段继承矩阵**（[schedule.py](../../src/llm_lab/train/schedule.py)、[checkpoint.py](../../src/llm_lab/utils/checkpoint.py)）：
   - Stage 1（`400` 步 Warmup + Stable `8e-4`）→ Stage 2（`init_from` + `init_optimizer=true` 继承 AdamW 一/二阶动量，Stable `8e-4`）→ Stage 3（`wsd_decay_steps: all`，`1 - sqrt(p)` 退火 `8e-4 → 1e-5`）。
5. **离线 5 点 FP32 → FP64 SWA 权重平均**（[swa.py](../../src/llm_lab/train/swa.py)、[merge_weights.py](../../scripts/merge_weights.py)）：在 Stage 3 末段 30%（`step 1935 / 2142 / 2350 / 2558 / 2765`）保存 5 份 FP32 快照，离线 FP64 等权累加并导出 `swa_model.pt` 与 `hf_export_swa/`。

---

## 2. 本地 15M 真实消融与 L4 硬件压测

### 2.1 Apple M5 本地 `tiny_15m` 严格同预算消融（`1,048,576` raw tok，M1 全量 `val.bin@256`）
脚本：[run_m9_local_ablation.py](../../scripts/run_m9_local_ablation.py)

| 对照版本 | 步数 | `Val Loss@256` (↓) | `Val BPB@256` (↓) | 相对 M6 基线 |
|---|---:|---:|---:|---:|
| `M6 Cosine`（旧配方基线） | `256` | `6.2556` | `2.7886` | 基准 |
| **`M9 Full (raw)`**（DocMask + Z-Loss + 动态 Batch + WSD `1-sqrt`） | `261` | **`6.1347`** | **`2.7348`** | **`-0.0539 BPB`** |
| `M9 Full + 5-pt SWA` | `261` | `6.1684` | `2.7498` | `-0.0389 BPB`（超短程欠拟合下略逊 raw） |

### 2.2 Colab NVIDIA L4 实机 20 步满载压测（`131,072 tok/step`，BF16，`torch.compile=True`）

| 配置 | 后端 | 吞吐 (`tok/s`) | 峰值显存 | 结论 |
|---|---|---:|---:|---|
| `M6 baseline` (`mb=32×4`) | 无 DocMask SDPA | `74,891` | `10.78 GB` | 理论上限参照 |
| `M9 sdpa_4d` (`mb=32×4`) | 4D 掩码 SDPA | `55,562` | `11.60 GB` | 备选兜底 |
| **`M9 flex` (`mb=32×4`)** | **FlexAttention** | **`64,230`** | **`11.53 GB`** | **正式采用（较 4D SDPA +15.6%）** |
| `M9 flex` (`mb=16×8`) | FlexAttention | `63,031` | `6.70 GB` | 显存余量备选 |

---

## 3. 三段式 `2.64B` 数据课程全量审计

全三阶段语料通过 [prepare_v2_data.py](../../scripts/prepare_v2_data.py) 在 Colab 上完成流式拉取/复用、清洗、M1 `val.jsonl` 排除、跨阶段 16 字节 SHA-256 指纹去重、M8 13-gram 双重防污染（覆盖 `1,106 / 1,160` 题，豁免 40 道纯算术与 14 道极短题）及 64 篇无损回读校验，永久备份于 Google Drive `/llm-lab/data/v2_2.4b/stage{1,2,3}/`：

| 阶段 | 净文档数 | 真实打包 Token | `train.bin` | 均码率 | 分层副尺 `val_diag` | 跨阶段排重前序 | 采集期 M8 拦截 | 打包二次复检 / 回读 |
|---|---:|---:|---:|---:|---|---:|---|---|
| **Stage 1（通用底座）** | `1,104,757` | **`1,539,451,264`** (`1.54B`) | `2,936 MB` | `3.118` | 冻结 M1 `val.bin` | `0`（复用 M6 `3.87 GB` + 补采） | `ceval 2,691 / cmmlu 899 / c3 24` | **`0` 命中 / 64 篇通过** |
| **Stage 2（中训加码）** | `526,862` | **`734,843,082`** (`0.73B`) | `1,402 MB` | `2.586` | `1,005` 篇 / `1.35M` tok (`3.50 MB`) | `1,104,757` 篇 | `ceval 956 / cmmlu 243 / c3 4` | **`0` 命中 / 64 篇通过** |
| **Stage 3（WSD 退火）** | `384,698` | **`362,539,920`** (`0.36B`) | `691 MB` | `2.621` | `1,397` 篇 / `1.34M` tok (`3.50 MB`) | `1,637,021` 篇 | `ceval 845 / cmmlu 182 / c3 5` | **`0` 命中 / 64 篇通过** |
| **合计** | **`2,016,317`** | **`2,636,834,266`** (`2.64B`) | **`5.03 GB`** | — | **`2.69M` tok** (`7.00 MB`) | **`2,025,631` 唯一指纹** | **共拦截 `5,849` 篇** | **全部 `0` 命中 & 通过** |

**三阶段按真实 Token 占比的课程演进**：
- **Stage 1（`1.54B`）**：`zh_general 36.0%` · `zh_wiki 17.6%` · `code 17.7%` · `en_general 16.4%` · `math 12.3%`（**数学+代码 = `30.0%`**）
- **Stage 2（`0.73B`）**：`zh_edu_hq 25.1%` · `zh_wiki_hq 15.3%` · `code_hq 23.1%` · `math_reasoning 25.7%` · `en_textbook 10.7%`（**数学+代码 = `48.8%`**）
- **Stage 3（`0.36B`）**：`math_elite 36.3%` · `code_elite 23.5%` · `zh_edu_elite 14.4%` · `en_textbook_elite 10.9%` · `zh_wiki_elite 9.6%` · `zh_qa_knowledge (COIG-CQIA) 5.3%`（**数学+代码 = `59.8%`**，问答满额 `76.00 MB` 零缺口）

---

## 4. 三阶段实训轨迹与防泄露选拔锁定

### 4.1 三阶段训练汇总（Colab NVIDIA L4，BF16 + FlexAttention + SwanLab）

| 阶段 | 步数 | 本阶段 / 累计 Token | 学习率策略 | Spike / Skips | 终点 M1 `val_bpb@1024` | 阶段副尺 `diag_val_bpb` | 关键产物 & SwanLab |
|---|---:|---|---|---|---|---|---|
| **Stage 1** | `12,745` | `1.539B` / `1.539B` | Warmup 400 + Stable `8e-4` | `3` / `0` | `4.2317 → 1.1981` | — | `milestone_1b.pt` (`step 9,088` / `1.06B`) · [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/il0qoeqe) |
| **Stage 2** | `5,606` | `0.735B` / `2.274B` | Stable `8e-4`（继承 AdamW） | **`0`** / `0` | `1.1981 → 1.2471` *(分布偏移)* | **`1.1407 → 1.0160`** (`-0.1247`) | `checkpoints/step_0005606.pt` · [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/glha3rax) |
| **Stage 3** | `2,765` | `0.362B` / **`2.637B`** | `1 - sqrt(p)` `8e-4 → 1e-5` | **`0`** / `0` | **`1.2471 → 1.1882`** (`-0.0589`) | **`1.0252 → 0.8959`** (`-0.1293`) | 5 份 FP32 SWA 快照 + HF 导出 · [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/l1l9dp9x) |

**Stage 3 退火双尺逐 500 步轨迹（全程单调骤降）**：
```text
step=   0 | lr=0.000800 | M1_val_bpb=1.2471 | diag_val_bpb=1.0252
step= 500 | lr=0.000464 | M1_val_bpb=1.2254 | diag_val_bpb=0.9453
step=1000 | lr=0.000325 | M1_val_bpb=1.2129 | diag_val_bpb=0.9265
step=1500 | lr=0.000218 | M1_val_bpb=1.2036 | diag_val_bpb=0.9142
step=2000 | lr=0.000128 | M1_val_bpb=1.1960 | diag_val_bpb=0.9049
step=2500 | lr=0.000049 | M1_val_bpb=1.1898 | diag_val_bpb=0.8978
step=2765 | lr=0.000010 | M1_val_bpb=1.1882 | diag_val_bpb=0.8959
```

### 4.2 防泄露选拔锁定（先锁主尺，再考 M8）
严格遵循 [M9-plan.md](./M9-plan.md) 的防泄露规则：**仅以 M1 全量 `val_bpb@1024`（平局归 `raw`）锁定官方基座**，并落盘 `selection_lock.json` 后才启动 M8 独立评测：

| 候选模型 | M1 `Val Loss@1024` | M1 **`Val BPB@1024`** (主尺 ↓) | M1 `Val BPB@256` (参考 ↓) | 选拔结论 |
|---|---:|---:|---:|---|
| **`RAW final_model.pt` (`step 2,765`)** | **`2.665454`** | **`1.188215`** | **`1.279274`** | **锁定为官方基座 `V2-M9-anneal`** |
| `5-point SWA swa_model.pt` | `2.667351` | `1.189060` (`+0.000846`) | `1.280061` | 亚军（仍全量公开 M8 成绩） |

> **为什么 5 点 SWA 略逊于 `RAW`（`+0.00085 BPB`）？** Stage 3 末段 30%（`step 1,935` → `2,765`）时，模型仍在持续快速收敛（`val_bpb` 还在从 `~1.197` 往下掉到 `1.1882`），等权平均把更早、尚未充分退火的 `step 1,935`（`lr ≈ 1.4e-4`）混了进来。未来在更长步数或平缓尾部做 SWA 时，可收窄采样窗口到末段 10%～15% 或采用指数加权（EMA）。

---

## 5. 独立 M8 1,160 题大考与 HF 导出核验

在 Colab L4 上使用统一 [run_eval.py](../../scripts/run_eval.py)（`--mode base --tasks all`，`manifest_verified=true`）对官方锁定版与 SWA 版做全量双口径公开评测：

| 评测项 | `V1-M6-base` (`1.22B` tok) | **`V2-M9-anneal`（官方 RAW，`2.64B` tok）** | `V2-M9-anneal-swa`（5 点 SWA 披露） | `V2-M9` vs `V1-M6` |
|---|---:|---:|---:|---|
| **M1 `Val BPB@1024` / `@256`** | `1.1537` / `1.2386` | **`1.1882`** / `1.2793` | `1.1891` / `1.2801` | `+0.0345` *(见下方机制分析)* |
| **常识/知识总均分（1,000 题 `acc_norm`）** | `33.0%` | **`33.5%`** (`acc_raw 30.3%`, `margin -0.2092`) | `33.4%` (`margin -0.2070`) | **`+0.5%`** *(且零 M8 污染)* |
| ↳ `C-Eval` (300) / `CMMLU` (300) / `C3` (200) | — | `29.0%` / `29.7%` / **`45.0%`** | `28.7%` / `29.7%` / `46.5%` | 中文均分 `33.25%` |
| ↳ `ARC-Easy` (100) / `HellaSwag` (100) | — | **`36.0%`** / `33.0%` | `34.0%` / `32.0%` | 英文均分 `34.50%` |
| **格式遵循（80 题 `prompt_strict`）** | `15.0%` | **`17.5%`** (`inst 19.1%`) | `15.0%` (`inst 16.0%`) | **`+2.5%`** *(超 `V1-M7-sft` `16.2%`)* |
| ↳ **格式题主动停止率 (`natural_stop_rate`)** | `0.0%` | **`36.25%`** | `37.5%` | **`+36.25 pp`** *(纯 Base 涌现停止能力！)* |
| **数学总正确率（80 题）** | `0.0%` | **`1.25%`** (`stop 25.0%`) | `1.25%` (`stop 25.0%`) | **`+1.25%`** *(纯 Base 追平 `V1-M7-sft`)* |
| ↳ `CMATH` 小学应用题 (40) / `arithmetic_v1` 四则 (40) | `0.0%` / `0.0%` | **`2.5%`** (`grade_2 12.5%`) / `0.0%` (`stop 45.0%`) | `2.5%` / `0.0%` (`stop 50.0%`) | 64M 纯心算瓶颈待 M10/M13 工具破局 |
| **HF `Qwen3ForCausalLM` 数值误差** | `0.000e+00` | **`0.000e+00`** (`step_0002765.pt` vs `hf_export`) | **`0.000e+00`** (`swa_model.pt` vs `hf_export_swa`) | 精确无损兼容 |

### 关键实验洞察（诚实复盘）
1. **三项下游 M8 能力全线超越 `V1-M6-base`，且完全经受住了零污染检验**：`V1-M6-base` 未经 M8 污染过滤，而 `V2-M9` 严格剔除了 `5,849` 篇命中 M8 13-gram 的训练样本，仍在常识选择（`33.0% → 33.5%`）、严格格式遵循（`15.0% → 17.5%`）和数学（`0.0% → 1.25%`）三项全部反超。
2. **Document Masking + COIG-CQIA 让纯预训练 Base 模型首次涌现自然停止能力**：`V1-M6-base` 因跨篇注意力串联，格式题自然停止率为 **`0.0%`**；`V2-M9-anneal` 在未做任何 SFT 的情况下，格式题主动停止率跃升至 **`36.25%`**、四则题达到 **`45.0%`**，为 M10 混合思考与工具冷启动打下了更干净的基座。
3. **如何正确解读 `M1 Val BPB@1024 = 1.1882`（对比 `V1-M6-base` 的 `1.1537`）**：
   - **分布偏移**：M1 `val.bin` 70% 是老通用中文网页与维基，而 Stage 2/3 将数学+代码大幅拉高到 `49% → 60%`（Stage 3 中文通用仅占 `24%`），这正是 Stage 2 期间 M1 主尺微涨至 `1.2471`、而匹配副尺 `diag_val_bpb` 狂降 `-0.1247` 的根因；
   - **掩码口径差异**：M9 全程以篇内孤立注意力（`document_masking=True`）训练，而 M1 `val_bpb@1024` 为对齐历史保留了无掩码跨篇评测。
   - **选拔规则依然有效**：在同分布的 `RAW` vs `SWA` 对比中，M1 主尺选出的 `RAW` 在全部三项 M8 下游指标上同样胜出或打平。

---

## 6. 工程与数据管线踩坑沉淀

1. **流式分片必须全局打乱，严禁按 API 分页局部打乱**：`Fineweb-Edu-Chinese-V2.1/4_5` 共有 9,745 片，原先 `?limit=100` 逐页打乱导致更换 `seed` 仍 100% 撞上 M6 已消费的第 1 页分片；改为 `?limit=1000` 全目录收集排序后再全局 `shuffle` 后，跨阶段撞车率降至 `<1%`。
2. **多进程去重必须先于昂贵污染扫描**：将廉价清洗与 `O(1)` 哈希查重留在主进程、仅把幸存文档送入 worker 跑 M8 13-gram 扫描后，重复文档零浪费计算，并保持单/多进程 100% 逐字节确定性等价。
3. **多阶段菜单的小池子编排原则**：像中文维基（全库仅 6 片 / `1.60 GB`）这种小池子在首阶段被消耗 80%+ 后，后续阶段不应再将其排在备源第一位，避免重复下载整库再全量去重。
4. **Colab 长训防空闲断连**：后台 `Popen` 训练在无前台单元格输出时会被 Colab 90 分钟空闲回收；改用前台单元格流式打印日志 + Drive 每 1,000 步断点，可连续稳跑数小时零断连，且断线后 `--resume auto` 能自动续接同一条 SwanLab 曲线。
5. **轻量权重 `bf16` vs `hf_export` `fp32` 精度核对**：`final_model.pt` 按 `save_weights_dtype: bf16` 存盘（`117 MB`），而 `hf_export/` 直接由末步 FP32 模型导出（`234 MB`），做 `< 1e-5` 数值一致性验算时须与同精度 `checkpoints/step_0002765.pt` 对照（误差 `0.000e+00`）。

---

## 7. 资产交付清单（Google Drive 永久归档）

- **官方父基座 `V2-M9-anneal`（供 M10～M16 继承）**：
  - 原生权重：`/content/drive/MyDrive/llm-lab/runs/v2_m9_stage3/final_model.pt`（BF16，`117 MB`）& `checkpoints/step_0002765.pt`（FP32 完整断点，`702 MB`）
  - HF `Qwen3ForCausalLM`：`/content/drive/MyDrive/llm-lab/runs/v2_m9_stage3/hf_export/`（FP32，`234 MB`，数值误差 `0.000e+00`）
  - 选拔锁与 M8 评测全量报告：`selection_lock.json`、`eval_m8_official_raw/`、`eval_m8_swa/`
- **三阶段脱敏去污染数据**：`/content/drive/MyDrive/llm-lab/data/v2_2.4b/stage{1,2,3}/`（合计 `2.637B` Token + `seen_fps.bin` + `stage_audit.json`）
- **只读里程碑**：Stage 1 `1.06B` 断点 `/content/drive/MyDrive/llm-lab/runs/v2_m9_stage1/milestone_1b.pt`
