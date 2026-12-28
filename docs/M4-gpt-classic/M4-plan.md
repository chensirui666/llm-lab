# M4 实施方案：拼出第一版经典 Transformer（GPT-2 风格）

> **文档定位**：M4 落代码与跑实验前的唯一方案蓝图。明确核心设计取舍、防坑约束、量化验收标尺与三个执行停靠点。
>
> **相关资料**：承接 M2 最小骨架与配置底座（[../M2-minimal-lm/README.md](../M2-minimal-lm/README.md)）与 M3 因果多头自注意力（[../M3-attention/README.md](../M3-attention/README.md)） · 跨版本考场总表见 [../benchmarks.md](../benchmarks.md)

---

## 0. 执行节奏与三个停靠点（Execution Gates）

M4 分 **3 个停靠点** 推进，每完成一个停靠点停下来独立验收并向用户汇报真实实测结果，经确认后再进下一停靠点：

```text
[M4-plan.md 确认]
   │
   ▼
【停靠点 1】核心模型 GPTClassic + 经典配置 tiny_15m_classic.yaml + 惰性导出 + 全套数值/因果/生成单测
   │  验收：整网前向因果误差 == 0.0、反向未来梯度 == 0.0、残差缩放初始化与初始 Loss 贴合 ln(12288)、
   │        tiny_15m_classic 精确参数 15,562,752、generate() 超窗截断不崩、全量 pytest 100% 通过
   ▼
【停靠点 2】500 字中文背诵通关脚本 + 15M 真实语料擂台基线脚本 + 本地 Apple M5 独立实跑验收
   │  验收：① 500 字中文 60 秒内 Loss < 0.01，前 16 字提示贪婪续写 100% 一字不差还原原文；
   │        ② tiny_15m_classic 1000 步真实语料基线全程无 NaN/Spike，全量 val_bpb 显著击穿 M2 的 3.0433
   ▼
【停靠点 3】沉淀 docs/M4-gpt-classic/README.md + 更新 docs/benchmarks.md + 勾选 docs/ROADMAP.md
   │  验收：学习笔记完整记录原理、背诵与基线实测数据及复现命令；ROADMAP 勾选 M4 并同步修正 M5 第 1 条
```

> 注：本轮按用户决定暂不编写 M4 交互式 HTML 动画。

---

## 1. 核心设计约束与防坑约定

1. **经典 GPT-2 架构（Pre-LN + 末尾 `ln_f`），严格不越界到 M5**
   - 直接复用 M2 的 [config.py](../../src/llm_lab/model/config.py)（`ModelConfig`）、[minimal_lm.py](../../src/llm_lab/model/minimal_lm.py)（`LMOutput`、`init_lm_weights`）以及 M3 的 [attention.py](../../src/llm_lab/model/attention.py)（`CausalSelfAttention`），不在 M4 重复造注意力轮子。
   - **Pre-LN 结构**（用户已确认，忠实复刻 2019 经典 GPT-2，训练更稳且更贴合现代残差流直觉）：
     - 每个 `GPTClassicBlock` 内部按对称双残差子层组织：
       - `x = x + self.attn(self.ln1(x))`
       - `x = x + self.ffn(self.ln2(x))`
     - 堆叠 `num_hidden_layers` 层后，经最终 `self.ln_f(x)` 统一稳压，再送入 `lm_head`。
   - **严守边界**：不提前引入 M5 的 `RMSNorm`、`RoPE`、`SwiGLU`、`GQA`（继续通过 `CausalSelfAttention` 跑标准 MHA）、`QK-Norm` 或 PyTorch 融合 SDPA 算子。

2. **4 块新零件与完整前向契约**
   - **可学习绝对位置编码**：`self.embed_positions = nn.Embedding(config.max_seq_len, config.hidden_size)`，输入序列长度为 `T` 时生成位置索引 `torch.arange(T, device=input_ids.device)`，做 `x = self.emb_dropout(self.embed_tokens(input_ids) + self.embed_positions(positions))`；若 `input_ids` 非二维、`T == 0` 或 `T > config.max_seq_len`，抛出清晰的 `ValueError`。
   - **经典两层前馈网络 `ClassicFFN`**：`up_proj: Linear(D, intermediate_size, bias=config.mlp_bias)` → `F.gelu(...)` → `down_proj: Linear(intermediate_size, D, bias=config.mlp_bias)` → `resid_dropout(config.dropout)`。
   - **LayerNorm**：`nn.LayerNorm(config.hidden_size, eps=1e-5)`，仅沿最后一维 `D` 归一化，天然零未来泄露。
   - **防二次错位与 fp32 Loss**：沿用 M2 契约，`forward(input_ids, targets=None, ignore_index=-100)` 不在内部二次切片，对 `logits.float()` 计算 `F.cross_entropy(..., ignore_index=ignore_index)`，返回 `LMOutput(logits=logits, loss=loss)`；提供与 `MinimalLM` 同签名的 `num_parameters(trainable_only=False)`（权重共享严格去重）。

3. **GPT-2 残差缩放初始化铁律与 `generate()` 上下文窗口截断**
   - **初始化顺序铁律**（避免共享权重被反复覆写，同时防止深层残差方差膨胀）：
     1. 先全网 `self.apply(partial(init_lm_weights, std=config.initializer_range))`（并确保所有 `nn.LayerNorm` 的 `weight = 1.0, bias = 0.0`）；
     2. 再对每层 `block.attn.o_proj.weight` 和 `block.ffn.down_proj.weight` 单独按 $\mathcal{N}\!\left(0,\; (\text{initializer\_range} / \sqrt{2 \times \text{num\_hidden\_layers}})^2\right)$ 重新初始化；
     3. 最后执行 `if config.tie_word_embeddings: self.lm_head.weight = self.embed_tokens.weight`。
   - **`generate()` 上下文窗口截断**：沿用 `MinimalLM.generate` 的参数校验与 `temperature` / `top_k` / `eos_token_id` 语义，但在每步前向时将上下文裁为 `cond = generated[:, -self.config.max_seq_len:]`，确保续写总长度超过 `max_seq_len` 时仍能稳定生成而不触发位置表越界。

4. **经典配置与惰性导出**
   - `GPTClassic` 本身完全遵循传入的 `ModelConfig`（不硬编码 `4D`、`bias`、`dropout`），兼容现有 `tiny_15m.yaml` 和 `base_64m.yaml`。
   - 新增经典对标配置 `configs/model/tiny_15m_classic.yaml`：
     - `vocab_size: 12288`, `hidden_size: 384`, `num_hidden_layers: 6`, `num_attention_heads: 6`, `num_key_value_heads: 2`（M4 MHA 忽略此字段，保留合法配置）, `intermediate_size: 1536`（精确 $4D$，使经典 2 矩阵 FFN 参数量 $2 \times 384 \times 1536 = 1,179,648$ 与 M5 SwiGLU 3 矩阵 $3 \times 384 \times 1024 = 1,179,648$ **精确相等**）, `max_seq_len: 512`, `attention_bias: true`, `mlp_bias: true`, `dropout: 0.1`, `tie_word_embeddings: true`。
     - 精确总参数量：**`15,562,752`（15.56M）**（其中共享词表 `4,718,592`、位置表 `196,608`、6 层 Block `10,646,784`、最终 `ln_f` `768`）。
   - `src/llm_lab/model/__init__.py` 沿用 `__getattr__` 惰性导出 `ClassicFFN`、`GPTClassicBlock`、`GPTClassic`，保证仅导入 `ModelConfig` 时依然不加载 `torch`。

5. **M4 / M5 擂台赛统一训练配方（钉死公平对照口径）**
   - **数据**：M1 固定二进制语料 `data/tokens/train.bin`（14.82M tokens）与全量 `data/tokens/val.bin`（723,606 tokens，`bytes_per_token = 3.2363`）。
   - **训练预算**：`batch_size = 16`, `seq_len = 256`（每步 `4,096` tokens），`train_steps = 1000`（总计 **4.10M tokens**），随机种子 `seed = 42`。
   - **优化器与调度**：`AdamW(lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)`，按参数维度分组（`ndim >= 2` 的矩阵权重做 `weight_decay=0.1`；`bias`、`LayerNorm` 等 `ndim < 2` 参数设 `weight_decay=0.0`，注意去重共享参数）；`50` 步线性 Warmup + Cosine 衰减至 `min_lr = 1e-4`；全局梯度范数裁剪 `max_norm = 1.0`。
   - **验证与日志**：第 `0` 步与每 `200` 步（及最终步）跑**全量 `val.bin`**（含尾部短窗口补齐，严格覆盖全部 `723,605` 个有效预测目标）；接入 `MetricLogger`（JSONL + 可选 `--swanlab` / `--wandb`）、保存 `config_snapshot.yaml`、`summary.json`、`samples.txt` 及终端 ASCII Loss 曲线。

---

## 2. 硬核验收标尺（先定标尺，再写代码）

| 序号 | 验收项 | 量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **整网前向因果铁律** | `eval()` 模式下篡改序列后缀任意位置（如将 `t >= k` 改为不同 Token），位置 `0 .. k-1` 的 logits 最大绝对误差 **`== 0.0`**（覆盖 `tiny_15m_classic` 与 `base_64m`） |
| **2** | **整网反向梯度铁律** | 仅对位置 `0 .. k` 的输出算 Loss 反向传播，嵌入层后半段 `k+1 .. T-1` 的梯度**严格全为 `0.0`**，且前半段与模型各层均获得非零梯度 |
| **3** | **初始化、参数量与健壮性** | ① 精确参数量：`tiny_15m_classic == 15,562,752`、`base_64m == 55,076,352`；② 残差输出投影（`o_proj`、`down_proj`）初始化方差贴合 $(0.02/\sqrt{2L})^2$；③ 第 0 步全量 `val_loss` 落在 **`[9.30, 9.55]`**（理论 $\ln(12288)=9.4164$）；④ `T > max_seq_len` 显式抛 `ValueError`；⑤ `generate()` 超出 `max_seq_len` 自动滑窗截断不报错；⑥ 半精度（`bfloat16`/`float16`）前向无 `NaN`/`Inf`；⑦ 惰性导出不触发 `torch` |
| **4** | **500 字中文背诵通关** | 固定一段约 500 字中文（过拟合时 `dropout=0.0`），本地 Apple M5 **60 秒内**将 Loss 压至 **`< 0.01`**；仅输入前 16 字提示用 `temperature=0.0` 贪婪续写，**Token 级 & 字符级 100% 一字不差还原原文** |
| **5** | **15M 真实语料擂台基线** | `tiny_15m_classic` 跑完 1000 步（4.10M tokens）全程无 `NaN` / Loss Spike；最终全量 `val_bpb` 显著击穿 M2 的 **`3.0433`**；训练前后 3 条固定前缀续写对比可见明显语义与代码结构提升 |
| **6** | **全量回归无退化** | 全量 `.venv/bin/pytest`（覆盖 M0 ～ M4）**100% 通过**，新增与修改文件 `ruff check` 0 告警 |

---

## 3. 代码落点与产物清单

- **停靠点 1（核心模型、配置与单测）**
  - `src/llm_lab/model/gpt_classic.py`：`ClassicFFN`、`GPTClassicBlock`（Pre-LN）、`GPTClassic`
  - `src/llm_lab/model/__init__.py`：惰性导出 `ClassicFFN`、`GPTClassicBlock`、`GPTClassic`
  - `configs/model/tiny_15m_classic.yaml`：M4 经典 GPT-2 15.56M 对标配置
  - `tests/test_m4_config.py`：纯 Python 配置加载、字段校验与惰性导入测试（不含 `torch`，Codex 沙盒内可直接跑）
  - `tests/test_m4_gpt_classic_torch.py`：覆盖标尺 1～3 的完整数值、因果、初始化、权重共享、超窗生成与半精度单测
- **停靠点 2（背诵与基线脚本及独立实跑）**
  - `scripts/run_m4_memorize.py`：约 500 字中文单段过拟合与 100% 逐字背诵验收脚本（产物落 `outputs/m4_memorize/`）
  - `scripts/run_m4_baseline.py`：本地 `tiny_15m_classic` 1000 步真实语料擂台基线脚本，含 Warmup+Cosine 调度、参数分组 AdamW、全量 `val.bin` 评测、前后续写对照与 `--swanlab` 支持（产物落 `outputs/m4_baseline/`）
  - `tests/test_m4_scripts.py`：纯 Python 测试，覆盖 CLI 参数校验、Warmup+Cosine 学习率曲线、固定 500 字语料长度校验等（不含 `torch`）
- **停靠点 3（学习沉淀与收口）**
  - `docs/M4-gpt-classic/README.md`：M4 学习笔记（4 大零件原理、Pre-LN vs Post-LN、残差初始化、500 字背诵与 15M 基线实测表、一键复现命令）
  - `docs/benchmarks.md`：填入 `M4-classic` 实测 `Val BPB`、`Val Loss` 与看板链接
  - `docs/ROADMAP.md`：勾选 M4 并链接学习笔记，同步将 M5 第 1 条调整为 `Pre-LayerNorm → Pre-RMSNorm`（保留历史上 2017 Post-LN 到 GPT-2 Pre-LN 的演进备注）

---

## 4. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码与单测，严禁越界提前做下一停靠点；沙盒内运行 `ruff` 与纯 Python 非 `torch` 测试（避开含 `torch` 的测试）。
- **主 Agent**：负责方案撰写、派单，并在沙盒外运行全量 `.venv/bin/pytest` 以及 `run_m4_memorize.py` / `run_m4_baseline.py` 独立实跑验收，向用户汇报真实结果后再推进下一停靠点。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
