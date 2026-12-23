# 参考项目目录（`references/`）

本目录用于存放本地对照学习的开源参考源码与论文文档（已被 `.gitignore` 忽略，**不会提交到 `llm-lab` 的 Git 仓库**，也不影响 Colab 拉代码）。

## 一主四辅参考清单

| 本地目录 | 角色 | 本地已拉取内容 | 重点参考环节 | 获取命令 |
| :--- | :--- | :--- | :--- | :--- |
| `references/minimind/` | **全程主蓝本** | 整仓浅拉（纯 PyTorch 全栈） | 分词器、M5 现代稠密架构（`model_minimind.py`）、预训练、SFT、DPO、GRPO、Agent RL（`train_agent.py`）、MoE | `git clone --depth 1 https://github.com/jingyaogong/minimind.git references/minimind` |
| `references/tinybrain/` | **辅线（数据 / 优化器 / 前沿）** | 整仓浅拉（纯 PyTorch 轻量实现） | 中文 Parquet 分档数据、WSD 退火、M17 手写 Muon + AdamW 优化器、前沿架构（mHC/Engram/MoE）与 RL | `git clone --depth 1 https://github.com/logitcai/tinybrain.git references/tinybrain` |
| `references/smollm/` | **辅线（预训练配方 & 评测）** | 浅拉官方配方仓 `huggingface/smollm` | 小模型高质量数据配比、预训练 YAML 配方与学习率调度、评测思路 | `git clone --depth 1 https://github.com/huggingface/smollm.git references/smollm` |
| `references/qwen3/` | **辅线（架构 & 思考 & 蒸馏）** | `modeling_qwen3.py`、`configuration_qwen3.py`、`Qwen3_Technical_Report_2505.09388.pdf` | M5 现代架构逐行核对（QK-Norm / RoPE / GQA / SwiGLU）、混合思考模式、强弱模型蒸馏 | `curl -fsSL` 拉取官方单文件与 arXiv PDF |
| `references/minicpm5/` | **辅线（现代训练节奏 & OPD）** | `README-cn.md` | UltraData 分层治理、Base→Mid-Training→Post-Training 分阶段节奏、RL + 在线策略蒸馏（OPD） | `curl -fsSL https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/README-cn.md -o references/minicpm5/README-cn.md` |

## 使用纪律

- **只读对照，不直接搬运**：在 `references/` 里看别人怎么设计接口、处理边界和写张量维度；自己动手写进 `src/llm_lab/` 时用自己的理解实现，并用 `tests/` 里的数值单测验收。
