# 参考项目与必读经典目录（`references/`）

本目录用于存放本地对照学习的开源参考源码与 HTML/Markdown 论文文档（除本说明文件外，其余目录与文件均已被 `.gitignore` 忽略，**不会提交到 `llm-lab` 的 Git 仓库**，也不影响 Colab 同步代码）。

## 一、一主四辅参考项目清单

| 本地目录 | 角色 | 本地已拉取内容 | 重点参考环节 | 获取命令 |
| :--- | :--- | :--- | :--- | :--- |
| `references/minimind/` | **全程主蓝本** | 整仓浅拉（纯 PyTorch 全栈） | 分词器、M5 现代稠密架构（`model_minimind.py`）、预训练、SFT、DPO、GRPO、Agent RL（`train_agent.py`）、MoE | `git clone --depth 1 https://github.com/jingyaogong/minimind.git references/minimind` |
| `references/tinybrain/` | **辅线（数据 / 优化器 / 前沿）** | 整仓浅拉（纯 PyTorch 轻量实现） | 中文 Parquet 分档数据、WSD 退火、M17 手写 Muon + AdamW 优化器、前沿架构（mHC/Engram/MoE）与 RL | `git clone --depth 1 https://github.com/logitcai/tinybrain.git references/tinybrain` |
| `references/smollm/` | **辅线（预训练配方 & 评测）** | 浅拉官方配方仓 `huggingface/smollm` | 小模型高质量数据配比、预训练 YAML 配方与学习率调度、评测思路 | `git clone --depth 1 https://github.com/huggingface/smollm.git references/smollm` |
| `references/qwen3/` | **辅线（架构 & 思考 & 蒸馏）** | `modeling_qwen3.py`、`configuration_qwen3.py`、`Qwen3_Technical_Report_2505.09388.html` | M5 现代架构逐行核对（QK-Norm / RoPE / GQA / SwiGLU）、混合思考模式、强弱模型蒸馏 | `curl -fsSL` 拉取官方单文件与 arXiv HTML |
| `references/minicpm5/` | **辅线（现代训练节奏 & OPD）** | `README-cn.md` | UltraData 分层治理、Base→Mid-Training→Post-Training 分阶段节奏、RL + 在线策略蒸馏（OPD） | `curl -fsSL https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/README-cn.md -o references/minicpm5/README-cn.md` |
| `references/minbpe/` | **M1 专项教学参考** | 浅拉 `karpathy/minbpe`（~300KB） | M1 理解 Byte-Level BPE 算法底层合并与编解码细节 | `git clone --depth 1 https://github.com/karpathy/minbpe.git references/minbpe` |

## 二、按里程碑挂载的必读经典论文与文章（即用即读）

本地优先保存 **HTML / Markdown** 格式（便于编辑器内检索与对照），不存放 PDF：

| 对应里程碑 | 经典论文 / 文章 | 本地文件 / 链接 | 核心关注点 |
| :--- | :--- | :--- | :--- |
| **M1 分词器** | Karpathy `minbpe` | `references/minbpe/`（已拉） | 纯 Python 手写字节级 BPE 合并、特殊 Token 与流式编解码 |
| **M2～M4 经典架构** | *Attention Is All You Need* (2017) | `references/papers/Attention_Is_All_You_Need_1706.03762.html`（已拉） | 缩放点积注意力、多头注意力、掩码、残差与归一化 |
| **M5 现代架构** | *RoFormer* (RoPE) + Raschka 架构演进长文 | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | 旋转位置编码数学直觉与 GPT-2 → 现代稠密架构全部 9 处改动 |
| **M6 & M9 预训练** | *SmolLM2 Technical Report* (2025) | `references/papers/SmolLM2_2502.02737.html`（已拉） | 小模型数据质量优先哲学、单阶段 vs 退火、小模型评测基准 |
| **M9 调度与退火** | *MiniCPM* (WSD 原论文, 2024) | [arXiv:2404.06395](https://arxiv.org/html/2404.06395) | Warmup-Stable-Decay 调度器与小模型风洞实验 |
| **M11 偏好对齐** | *DPO* (2023) | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) | 1 页推导吃透 DPO 损失函数与 $\beta$ 温度超参 |
| **M10/M12/M14 推理与蒸馏** | *DeepSeek-R1* (2025) + *Qwen3* (2025) | `references/papers/DeepSeek_R1_2501.12948.html` & `references/qwen3/Qwen3_Technical_Report_2505.09388.html`（已拉） | 冷启动 SFT + 可验证奖励 GRPO + 混合思考 + 强弱蒸馏 |
| **M13 Agent RL** | *RAGEN* (2025) | [arXiv:2504.20073](https://arxiv.org/html/2504.20073) | 多轮 Agent RL 防“推理坍塌（Echo Trap）”诊断与小环境设计（代码仍以 MiniMind-3 `train_agent.py` 为主） |

## 使用纪律

- **只读对照，不直接搬运**：在 `references/` 里看别人怎么设计接口、处理边界和写张量维度；自己动手写进 `src/llm_lab/` 时用自己的理解实现，并用 `tests/` 里的数值单测验收。
