# llm-lab

从零手写现代小语言模型（SLM）的项目驱动实验仓库：**本地（Apple M5）写代码与单测验证 + Google Colab GPU 跑真实训练与评测**。

- **主蓝本**：[MiniMind-3](https://github.com/jingyaogong/minimind)（~64M 稠密架构起手，纯原生 PyTorch、零黑盒）
- **专项辅线参考**：Qwen3（现代架构稳定性 & 混合思考 & 强弱蒸馏）、SmolLM2（小模型数据配比 & 评测）、MiniCPM5（WSD 退火 & 在线策略蒸馏）、TinyBrain（中文分档数据 & Muon 优化器 / 前沿探索）
- **完整路线图**：见 [docs/ROADMAP.md](docs/ROADMAP.md)
- **跨版本考场总表**：见 [docs/benchmarks.md](docs/benchmarks.md)

## 目录结构

```text
llm-lab/
├── configs/        # 模型结构配置 (model/) 与各阶段训练配方 (train/)
├── src/llm_lab/    # 核心纯 PyTorch 代码库（随 M1~M16 里程碑逐模块填入）
│   └── utils/      # 通用底座：设备/精度自动适配、配置快照、日志(JSONL+WandB)、断点续训
├── scripts/        # 本地与 Colab 共用的极薄命令行入口
├── tests/          # 按里程碑配套的数值单元测试（本地全绿再上 Colab）
├── docs/           # ROADMAP、考场总表 benchmarks.md 与各里程碑复盘
├── references/     # 本地只读对照的参考源码（MiniMind-3、TinyBrain 等，不入 Git）
└── outputs/        # 本地实验产物（不入 Git；Colab 运行时指向 Google Drive）
```

## 快速开始

### 1. 本地开发与冒烟测试

```bash
# 安装可编辑包（推荐 uv，也兼容标准 pip）
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 运行单元测试与本地设备自检
pytest
python scripts/check_env.py
```

### 2. Google Colab 真实训练（通过 `colab` CLI）

使用本机 `google-colab-cli`（`colab`）直接管理远程 GPU 会话，权重与日志统一存入 Google Drive（`/content/drive/MyDrive/llm-lab`）：

```bash
# 1) 申请按名管理的 GPU 会话（T4 / L4 / A100）
colab new -s llm-lab --gpu T4

# 2) 在终端交互挂载 Google Drive（持久化数据、断点与日志）
colab drivemount -s llm-lab

# 3) 首次同步代码并安装依赖（之后本地 git push 后只需 git pull）
colab ssh -s llm-lab -- "git clone https://github.com/chensirui666/llm-lab.git /content/llm-lab && pip install -q -e '/content/llm-lab[tokenizer,logging]'"

# 4) 检查远程显卡与自动精度配置
colab ssh -s llm-lab -- "cd /content/llm-lab && git pull && python scripts/check_env.py"

# 5) 跑训练（自动断点续训；日志实时写入 Drive + 可选 WandB）
colab ssh -s llm-lab -- "cd /content/llm-lab && python scripts/run_train.py ... --output-dir /content/drive/MyDrive/llm-lab/runs/<exp_name> --resume auto"

# 6) 下载日志/成绩单并及时释放 GPU 省额度
colab download -s llm-lab /content/drive/MyDrive/llm-lab/runs/<exp_name>/metrics.jsonl ./outputs/
colab stop -s llm-lab
```
