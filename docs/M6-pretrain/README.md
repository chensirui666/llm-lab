# M6 学习笔记：基础预训练（产出 V1 底座模型 `V1-M6-base`）

> 📈 **SwanLab 完整训练看板**：[v1_m6_base](https://swanlab.cn/@sirui_chen/llm-lab/runs/c9u7uaps)（61.36M 现代稠密底座 · 9,330 步 · 1.223B Token 全量验证曲线与 19 组周期续写样张）
>
> 📋 **M6 实施方案与验收标尺**：见 [M6-plan.md](./M6-plan.md) · **跨版本考场总表**：见 [../benchmarks.md](../benchmarks.md)

---

## 一、M6 造出了什么

M1 ～ M5 在本地用 `15M` 代理模型与 `14.8M` Token 验证完了分词、注意力和现代稠密架构。**M6 是项目第一次“动真格”上云端 GPU 训出的主力 V1 底座模型**，落地了 4 项实体资产：

1. **可复用单卡现代预训练引擎**（`src/llm_lab/train/` + `scripts/run_pretrain.py`）：统一配置校验、梯度累积、混合精度（A100/L4 BF16、T4 FP16+GradScaler）、Warmup+Cosine 调度、按 `step` 精确寻址的确定性续训、Loss Spike / NaN 守护、定期全量 `Val BPB` 与周期续写、轻量推理权重落盘及 Hugging Face `Qwen3ForCausalLM` 自动导出；
2. **1.223B Token V1 预训练语料**（`scripts/prepare_v1_data.py` + `configs/data/pretrain_v1_mix.yaml`）：在 Colab 免费高内存 CPU 上拉取清洗 5 领域 3.90 GB 净文本，强制排除 M1 冻结 `val.jsonl` 全部 525 篇指纹实现 0 泄露，经 Rust 多核 `encode_batch`（~235 万 Token/s）打包出 2.3 GiB `train.bin` 持久化在 Google Drive；
3. **从零训完的 `V1-M6-base`（`61,356,288` 参数）底座模型**：在 Colab **NVIDIA L4** 上零报错、零 Spike 跑满 **1 Epoch（9,330 步 / 1.223B Token，19.93× Chinchilla）**，仅耗 **4 小时 56 分钟 / 14.71 计算单元**，冻结验证集同窗 `Val BPB` 压到 **`1.2386`**（`seq_len=1024` 口径 **`1.1537`**）；
4. **本机 Apple M5 流式试玩工具**（[play_base.py](../../scripts/play_base.py)）：离线加载本地 `outputs/v1_m6_base/best_model.pt`（117 MB BF16），以 **22～34 tok/s** 实时流式续写中文段落与 Python 代码。

---

## 二、三大预训练系统与数值机制复盘

1. **梯度累积数值等价（`micro_batch_size × grad_accum_steps = global_batch_size`）**
   - 本次在 24 GB L4 上使用 `32 × 4 = 128` 条 × `1024` Token = **`131,072` Token/step**（实测显存稳在 `11.4 / 23.0 GB`，GPU 利用率 99%～100%）。
   - 每个 micro-step 对 `loss / grad_accum_steps` 反向累加梯度，仅在累积末步做一次 `unscale → clip_grad_norm_(1.0) → step → zero_grad`，确保裁剪的是完整全局 batch 的真实梯度范数。本机单测实测 `2×4` vs `8×1` 权重最大差仅 **`3.725e-9`**。

2. **混合精度主权重管理（BF16 vs FP16+GradScaler）**
   - 参数与 AdamW 一/二阶动量始终维持 FP32 主权重；L4 / A100 自动启用原生 `bfloat16`（无需 `GradScaler`），T4（compute capability < 8）自动回退 `float16 + GradScaler` 并区分正常溢出退避与真实 `NaN` 止损，绝不污染最近健康断点。
   - 启用 `torch.compile` 后，保存断点与导出权重通过 `unwrap_model()` 自动剥离 `_orig_mod.` 前缀，并保持 `tie_word_embeddings` 绑定一致。

3. **按 `step` O(1) 寻址的确定性数据流续训**
   - `DeterministicWindowSampler` 按 `np.random.default_rng(seed + epoch).permutation(N)` 生成每轮样本顺序，按全局步号直接计算偏移切片；搭配 `metrics.jsonl` 末步防重与 SwanLab `run_id` 持久化，实测「连跑 20 步」vs「10 步强停 `--resume auto` 续 10 步」权重与优化器动量误差 **`0.000e+00`**（逐比特等价），在 Apple M5 MPS 实跑上最大参数差也仅 **`1.192e-7`**。

4. **真实公网 3.9 GB 语料的两个工程实战收获**
   - **验证集防泄露必不可少**：预加载 M1 `val.jsonl` 525 篇指纹后，实测从 `zh_general` / `zh_wiki` / `code` 中精准拦截了数百篇重现的验证集文档（如 `zh_general` 155 篇、`zh_wiki` 220 篇、`code` 89 篇），保住了 `Val BPB` 跨版本标尺的纯净度。
   - **正文里的字面控制符拦截**：88.5 万篇真实互联网与代码文档中，有 48 篇（占比 `0.0054%`，如 GPT 分词教程与 BPE 实现代码）正文直接包含字面字符串 `<|endoftext|>` 等特殊控制符；打包器的 EOS 护栏成功拦截了它们，过滤后打包通过全部 64 篇无损字节回读校验。

---

## 三、V1 语料与完整训练成绩单

### 1. V1 预训练语料构成（持久化于 Drive `llm-lab/data/v1_1b/`）

- 总计 **`885,667` 篇** · **`3,899.64 MB`** 净 UTF-8 文本 · **`1,222,950,454` Token（1.223B）** · **`3.189 B/Token`** · 64 篇无损回读 100% 通过 · SHA-256 `8d02a8cc...766e8233`。

| 领域 | 上游数据源 | 文档数 | 净文本 (MB) | 净字节占比 | Token 数（含 EOS） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `zh_general` | `opencsg/Fineweb-Edu-Chinese-V2.1` | 231,072 | 1,949.98 | 50.00% | 464,140,868 |
| `zh_wiki` | `wikimedia/wikipedia` (`20231101.zh`) | 376,219 | 780.00 | 20.00% | 244,996,293 |
| `code` | `openbmb/UltraData-Code` (`L2/py`) | 117,707 | 467.62 | 11.99% | 189,907,156 |
| `en_general` | `openbmb/Ultra-FineWeb` (`en`) | 99,160 | 390.02 | 10.00% | 170,703,990 |
| `math` | `HuggingFaceTB/finemath` (`4plus`) | 61,509 | 312.02 | 8.00% | 153,202,147 |
| **合计** | | **885,667** | **3,899.64** | **100.00%** | **1,222,950,454** |

### 2. 训练轨迹（Colab NVIDIA L4 · BF16 · `torch.compile` · `~70.8K tok/s`）

| Step | 已看 Token | Train Loss | `lr` | Grad Norm | 全量 `Val Loss` (`1024`) | 全量 `Val BPB` (`1024`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | — | — | — | 9.4928 | 4.2317 |
| 500 | 65.5M | 3.2795 | 7.99e-4 | 1.849 | 3.5814 | 1.5965 |
| 1,000 | 131.1M | 3.0286 | 7.89e-4 | 0.304 | 3.1964 | 1.4249 |
| 2,000 | 262.1M | 2.8833 | 7.39e-4 | 0.236 | 2.9744 | 1.3259 |
| 3,000 | 393.2M | 2.5982 | 6.53e-4 | 0.207 | 2.8638 | 1.2766 |
| 4,000 | 524.3M | 2.5487 | 5.41e-4 | 0.202 | 2.7878 | 1.2427 |
| 5,000 | 655.4M | 2.7560 | 4.17e-4 | 0.217 | 2.7263 | 1.2153 |
| 6,000 | 786.4M | 2.5911 | 2.96e-4 | 0.214 | 2.6787 | 1.1941 |
| 7,000 | 917.5M | 2.6586 | 1.92e-4 | 0.222 | 2.6365 | 1.1753 |
| 8,000 | 1.049B | 2.4781 | 1.18e-4 | 0.220 | 2.6085 | 1.1628 |
| **9,330** | **1.223B** | **2.3483** | **8.00e-5** | **0.224** | **2.5880** | **1.1537** |

### 3. 本地 Apple M5 独立复检与跨版本对比

- **全量冻结 `val.bin` 双口径复核**（Apple M5 MPS 加载 `outputs/v1_m6_base/best_model.pt` 117 MB BF16，覆盖全部 `723,605` 目标）：
  - `seq_len = 256`（与 M2/M4/M5 严格同窗）：`Val Loss = 2.7784` · **`Val BPB = 1.2386`**（对比 `M5-modern` `2.3998` 骤降 **`-1.1612`**，对比 `M4-classic` `2.5550` 降 **`-1.3164`**，对比 `M2-minimal` `3.0433` 降 **`-1.8047`**）；
  - `seq_len = 1024`（训练窗口径）：`Val Loss = 2.5879` · **`Val BPB = 1.1537`**（与 L4 FP32 主权重 `2.5880 / 1.1537` 几乎零量化损失）。
- **HF `Qwen3ForCausalLM` 离线导出对齐**（`outputs/v1_m6_base/hf_export/`，90/90 权重）：与原生 `ModernLLM` 全量 logits 最大绝对误差 **`0.000e+00`**。
- **稳定性审计**：全程 **`NaN = 0`**、**`spike_count = 0`**、**`scaler_skips = 0`**。

---

## 四、本机一键上手体验与复现命令

```bash
# 1) 本地 Apple M5 交互式流式试玩 V1-M6-base（默认 T=0.8, top_k=50, top_p=0.9, rep_penalty=1.15）
.venv/bin/python scripts/play_base.py

# 2) 单次流式续写
.venv/bin/python scripts/play_base.py --prompt "人工智能是计算机科学的一个重要分支，" --max-new-tokens 150

# 3) 本地独立双口径全量验证
.venv/bin/python scripts/run_pretrain.py \
  --config configs/train/pretrain_v1_64m.yaml \
  --output-dir outputs/v1_m6_base \
  --weights outputs/v1_m6_base/best_model.pt \
  --micro-batch-size 8 \
  --eval-only

# 4) 本地 Apple M5 20 步端到端冒烟
.venv/bin/python scripts/run_pretrain.py --config configs/train/pretrain_smoke_15m.yaml

# 5) M6 全套单元测试
.venv/bin/pytest tests/test_m6_*.py
```
