# RL4CO-SCFO 部署与使用指南

本文档说明如何将 RL4CO 项目（含 SCFO 模型）快速部署到新服务器上。

---

## 目录

- [环境要求](#环境要求)
- [方式一：Docker 部署（推荐）](#方式一docker-部署推荐)
- [方式二：手动安装](#方式二手动安装)
- [使用方法（以 SCFO 为例）](#使用方法以-scfo-为例)
- [项目结构说明](#项目结构说明)
- [常见问题](#常见问题)

---

## 环境要求

| 项目 | 要求 |
|------|------|
| GPU | NVIDIA GPU（建议 ≥ 16GB 显存） |
| CUDA | 12.x |
| Python | 3.10 - 3.12 |
| 操作系统 | Linux（Ubuntu 20.04+） |

---

## 方式一：Docker 部署（推荐）

最简单的方式，一条命令完成环境搭建。

### 前置条件

- 安装 [Docker](https://docs.docker.com/engine/install/)
- 安装 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

### 步骤

```bash
# 1. 克隆/拷贝项目到目标服务器
scp -r rl4co/ user@server:/path/to/rl4co
# 或者用 git clone

# 2. 进入项目目录
cd /path/to/rl4co

# 3. 构建镜像
docker compose build

# 4. 运行训练（默认训练 SCFO on MFPDP）
docker compose up

# 5. 自定义参数运行
docker compose run --rm rl4co python run.py \
    model=scfo \
    env=mfpdp \
    env.generator_params.num_pd_loc=30 \
    trainer.max_epochs=50
```

### 使用 W&B 日志

```bash
# 设置环境变量后运行
export WANDB_API_KEY=your_key_here
docker compose up
```

---

## 方式二：手动安装

适合不使用 Docker 或需要更灵活配置的场景。

### 步骤

```bash
# 1. 创建 conda 环境
conda create -n rl4co python=3.12 -y
conda activate rl4co

# 2. 安装 PyTorch（根据 CUDA 版本选择）
# CUDA 12.8:
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
# CUDA 12.1:
# pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu121

# 3. 安装锁定依赖
pip install -r requirements.lock.txt

# 4. 以开发模式安装 rl4co
pip install -e .

# 5. 验证安装
python -c "import rl4co; print(rl4co.__version__)"
```

或者使用一键脚本：

```bash
bash setup.sh
```

---

## 使用方法（以 SCFO 为例）

### SCFO 模型简介

SCFO（Structured Combinatorial Flow Optimization）是我们提出的方法，用于解决多楼层取送货问题（MFPDP）。核心特点：
- **DSA Encoder**：使用 PFIM（Potential Field Interaction Module）进行自适应特征融合
- **PDS Decoder**：基于势能的解码选择策略（Gumbel-Softmax）

### 训练

```bash
# 基础训练（使用 Hydra 配置系统）
python run.py model=scfo env=mfpdp

# 完整实验配置
python run.py experiment=routing/scfo_fusion_ablation

# 自定义超参数
python run.py model=scfo env=mfpdp \
    model.batch_size=512 \
    model.optimizer_kwargs.lr=1e-4 \
    trainer.max_epochs=100 \
    env.generator_params.num_pd_loc=20 \
    env.generator_params.num_floor=3 \
    seed=42

# 修改融合模式（消融实验）
python run.py experiment=routing/scfo_fusion_ablation \
    model.policy_kwargs.fusion_mode=adaptive   # adaptive | equal | concat | attention
```

### 关键配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `model.policy_kwargs.embed_dim` | 嵌入维度 | 128 |
| `model.policy_kwargs.num_encoder_layers` | 编码器层数 | 2 |
| `model.policy_kwargs.num_heads` | 注意力头数 | 8 |
| `model.policy_kwargs.fusion_mode` | 融合模式 | adaptive |
| `model.policy_kwargs.pfim_hidden` | PFIM 隐藏维度 | 32 |
| `model.policy_kwargs.potential_select_type` | 势能选择方式 | gumbel_softmax |
| `model.policy_kwargs.gumbel_temperature` | Gumbel 温度 | 1.0 |
| `env.generator_params.num_pd_loc` | 取送货点对数 | 20 |
| `env.generator_params.num_floor` | 楼层数 | 3 |
| `env.generator_params.num_lift_loc` | 电梯位置数 | 3 |

### 评估

```bash
# 使用训练好的 checkpoint 评估
python run.py model=scfo env=mfpdp \
    train=False \
    test=True \
    ckpt_path=checkpoints/scfo_best.ckpt
```

### 日志与输出

- 训练日志：`logs/` 目录
- Checkpoints：`checkpoints/` 目录（如配置了 ModelCheckpoint）
- W&B 在线日志：配置 `logger=wandb` 并设置 `WANDB_API_KEY`

---

## 项目结构说明

```
rl4co/
├── configs/                 # Hydra 配置文件
│   ├── main.yaml           # 主配置入口
│   ├── model/
│   │   └── scfo.yaml       # SCFO 模型配置
│   ├── env/
│   │   └── mfpdp.yaml      # MFPDP 环境配置
│   └── experiment/
│       └── routing/
│           └── scfo_fusion_ablation.yaml  # SCFO 完整实验配置
├── rl4co/                   # 源代码
│   ├── envs/               # 环境定义
│   │   └── routing/mfpdp/  # MFPDP 环境
│   ├── models/zoo/
│   │   └── scfo/           # SCFO 模型实现
│   │       ├── model.py    # 模型主体
│   │       └── policy.py   # 策略网络
│   └── ...
├── run.py                   # 训练入口（Hydra）
├── Dockerfile              # Docker 构建文件
├── docker-compose.yml      # Docker Compose 配置
├── requirements.lock.txt   # 锁定的依赖版本
├── setup.sh                # 一键安装脚本
└── pyproject.toml          # 项目元数据
```

---

## 常见问题

### Q: CUDA out of memory

减小 batch_size：
```bash
python run.py model=scfo env=mfpdp model.batch_size=256
```

### Q: DataLoader 死锁

多 GPU 或并行训练时，保持 `dataloader_num_workers=0`：
```bash
python run.py model=scfo env=mfpdp model.dataloader_num_workers=0
```

### Q: 如何使用多 GPU

```bash
python run.py model=scfo env=mfpdp trainer.devices=2 trainer.strategy=ddp
```

### Q: 如何恢复训练

```bash
python run.py model=scfo env=mfpdp ckpt_path=/path/to/last.ckpt
```

### Q: 如何切换到其他环境/模型

RL4CO 支持多种环境和模型，只需替换配置：
```bash
# AM on TSP
python run.py model=am env=tsp

# POMO on CVRP
python run.py model=pomo env=cvrp
```
