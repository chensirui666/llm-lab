# M2 实施方案：最小语言模型骨架（字进 → 概率出）

> **文档定位**：M2 落代码与跑实验前的唯一方案蓝图。明确核心设计取舍、防坑约束、验收标尺与两个执行停靠点。
>
> **相关资料**：M1 词表与数据基准见 [../M1-tokenizer/README.md](../M1-tokenizer/README.md) · 3D 交互架构图见 [m2_architecture_3d.html](./m2_architecture_3d.html)

---

## 0. 执行节奏与两个停靠点（Execution Gates）

M2 分 **2 个停靠点** 推进，每完成一个停靠点停下来独立验收并汇报，经确认后再进下一步：

```text
[M2-plan.md 确认]
   │
   ▼
【停靠点 1】模型配置 + 最小骨架（权重共享）+ 交叉熵 Loss + 全套数值单测
   │  验收：配置加载正确、共享权重真实共用内存与梯度、初始 Loss ≈ ln(12288) ≈ 9.42、
   │        单 batch 连续 50 步稳定下降、ignore_index 屏蔽精确生效
   ▼
【停靠点 2】接通 SwanLab + M1 真实二进制语料：主力 base_64m（768 维）500 步训练 + val_loss / val_bpb 基线 + 续写抽检
   │  验收：初始 Loss 在 [9.30, 9.55]、SwanLab 云端实时记录完整曲线、500 步后 val_loss 与 val_bpb 显著下降无 NaN、
   │        3 条中/英文代码前缀续写从乱码变为局部常见搭配
   ▼
【收口】沉淀 docs/M2-minimal-lm/README.md，更新 docs/ROADMAP.md 勾选 M2
```

---

## 1. 核心设计约束与防坑约定

1. **坚定采用权重共享（`tie_word_embeddings=True`）**
   - 小模型词表参数占比高（64M 主力配置占 15.38%，15M 本地配置占 33%+），M2 主骨架直接共享 `embed_tokens.weight` 与 `lm_head.weight`（指向同一块参数内存，参数计数严格去重）。
   - 使用主力 [base_64m.yaml](../../configs/model/base_64m.yaml) 的 `vocab_size=12288, hidden_size=768` 时，M2 裸骨架总参数量为 `12,288 × 768 = 9,437,184`（约 **9.44M**，与 M1 表格中的 Embedding 参数完全一致）；同时兼容本地调试配置 [tiny_15m.yaml](../../configs/model/tiny_15m.yaml)（`hidden_size=384`，`4,718,592` ≈ 4.72M）。
   - **原理预期**：由于 M2 尚未加入自注意力与 MLP，前向计算等价于 `E[x] @ E^T`，天然具有对称性与“无上下文记忆”上限；它测出的正是整个项目最底层的基线，为 M3 引入 Self-Attention 提供直接参照。

2. **显式标准初始化 $\mathcal{N}(0, 0.02^2)$（堵死初始 Loss 爆炸）**
   - PyTorch `nn.Embedding` 默认初始化为 $\mathcal{N}(0, 1)$；在无中间层且共享权重时，自点积 $\|e_x\|^2 \approx D = 384$，会导致初始 Loss 直接飙升至 **380+**。
   - 统一采用现代 LLM 标准初始化 `std=0.02`（`nn.Embedding` 与 `nn.Linear` 权重按 $\mathcal{N}(0, 0.02^2)$，偏置置 0），封装为可复用的初始化函数供 M3～M5 沿用。

3. **统一前向契约与防“二次错位（Double Shift）”**
   - M1 的 [memmap.py](../../src/llm_lab/data/memmap.py) 吐出的 `(x, y)` **已完成错位 1 格**（`y[t]` 就是 `x[t]` 要预测的下一个 Token）。
   - 因此模型 `forward(input_ids, targets=None)` **内部不再做二次切片错位**，`logits[:, t]` 直接对 `targets[:, t]` 计算交叉熵；返回轻量结构化对象 `LMOutput(logits, loss)`。
   - 计算 `F.cross_entropy` 前将 `logits` 转为 `float32` 防止混合精度溢出，原生支持 `ignore_index=-100`（M7 SFT 的 Assistant Loss Masking 直接复用）。

4. **统一配置对象供 M2～M5 复用**
   - 将 [tiny_15m.yaml](../../configs/model/tiny_15m.yaml) 与 [base_64m.yaml](../../configs/model/base_64m.yaml) 中的模型超参收拢为 `ModelConfig` dataclass，提供 `from_yaml(...)` 与字段合法性校验（如 `vocab_size > 0`、`hidden_size > 0`、`hidden_size % num_attention_heads == 0` 等）。

---

## 2. 验收标尺（先定标尺，再跑训练）

| 序号 | 验收项 | 量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **结构与数值单测** | 全量 `pytest`（含 M0、M1、M2 所有测试）100% 通过：形状、共享权重同一底层存储、反向梯度汇总、`ignore_index=-100` 屏蔽精确无误 |
| **2** | **初始 Loss 理论校准** | 未训练前在真实 [val.bin](../../data/tokens/val.bin) 上实测初始 `val_loss` 落在 **`9.30 ～ 9.55`**（理论随机值 $\ln(12288) \approx 9.4164$） |
| **3** | **单 Batch 快速过拟合** | 固定 1 个 batch（如 `B=8, T=128`）连续更新 50 步，Loss 单调稳定下降且总降幅 `> 3.0` |
| **4** | **真实语料基线（500 步）** | 以主力 [base_64m.yaml](../../configs/model/base_64m.yaml)（`V=12288, D=768`, 9.44M）在 [train.bin](../../data/tokens/train.bin) 上跑 500 步（`AdamW`），通过 SwanLab 实时记录训练/验证曲线，全量评测 [val.bin](../../data/tokens/val.bin)，记录 `val_loss` 与 `val_bpb`（口径：$\text{BPB} = \frac{\text{val\_loss}}{\ln 2} \times \frac{N_{\text{tokens}}}{N_{\text{bytes}}}$，字节数取自 `data/tokens/val.meta.json`），要求全程无 NaN/Inf 且 `val_loss` 显著低于初始值 |
| **5** | **极简续写肉眼抽检** | 载入冻结词表 `outputs/tokenizer/tokenizer.json`，对 3 个固定前缀（中文常识、中文技术/百科、Python 代码）分别做训练前 vs 训练后各 30 Token 采样对比 |

---

## 3. 代码落点与产物清单

- **核心模块**
  - `src/llm_lab/model/__init__.py`：统一导出 `ModelConfig`、`LMOutput`、`MinimalLM`、`init_lm_weights`
  - `src/llm_lab/model/config.py`：`ModelConfig` dataclass 与 `from_yaml` 加载/校验
  - `src/llm_lab/model/minimal_lm.py`：`LMOutput`、`init_lm_weights`、`MinimalLM`（Embedding + 权重共享 LM Head + fp32 Cross-Entropy Loss + 极简自回归采样 `generate`）
- **单测**
  - `tests/test_m2_config.py`：纯 Python 配置加载与非法参数校验（不含 `torch`，Codex 沙盒内可直接运行）
  - `tests/test_m2_minimal_lm_torch.py`：完整前向/反向/权重共享/初始化 Loss/单 batch 下降/`ignore_index`/采样单测（由主 Agent 在沙盒外运行）
- **日志可视化底座扩展**
  - `src/llm_lab/utils/logger.py`：在 `MetricLogger` 中新增 `SwanLab` 支持（`use_swanlab`、`swanlab_project`、`swanlab_mode`），保留原有 JSONL 落盘与 `WandB` 兼容
  - `pyproject.toml`：在 `[project.optional-dependencies].logging` 中补充 `swanlab`
- **实验脚本与产物**
  - `scripts/run_m2_minimal_lm.py`：默认加载主力 `configs/model/base_64m.yaml`（768 维），一键执行「初始 Loss 校准 → 单 batch 50 步验证 → 500 步真实语料训练 → `val_loss` / `val_bpb` 评测 → 3 条续写抽检」，支持 `--swanlab` / `--swanlab-mode` 实时云端看板及终端字符折线图，复用 `detect_runtime`、`seed_everything`、`MetricLogger`、`save_config_snapshot`
  - 产物目录：`outputs/m2_minimal_lm/`（`config_snapshot.yaml`、`metrics.jsonl`、`summary.json`、`samples.txt`，均不入 Git）

---

## 4. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码与单测，严禁越界提前做下一停靠点；沙盒内运行 `ruff` 与非 `torch` 单测（避开 `torch` 测试）。
- **主 Agent**：在沙箱外执行全量 `pytest` 与 `scripts/run_m2_minimal_lm.py` 独立验收，向用户汇报真实数据与样本后再推进下一停靠点。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
