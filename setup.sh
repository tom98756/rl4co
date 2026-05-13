#!/bin/bash
# RL4CO-SCFO 一键安装脚本
# 用法: bash setup.sh [cuda_version]
# 示例: bash setup.sh cu128    (默认)
#       bash setup.sh cu121

set -e

CUDA_VERSION="${1:-cu128}"
PYTHON_VERSION="3.12"
ENV_NAME="rl4co"

echo "============================================"
echo "  RL4CO-SCFO 环境安装"
echo "  CUDA: ${CUDA_VERSION}"
echo "  Python: ${PYTHON_VERSION}"
echo "============================================"

# 检查 conda 是否可用
if ! command -v conda &> /dev/null; then
    echo "[ERROR] 未找到 conda，请先安装 Miniconda/Anaconda"
    echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "  bash Miniconda3-latest-Linux-x86_64.sh"
    exit 1
fi

# 检查 GPU
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "[INFO] 检测到 GPU:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    echo ""
else
    echo "[WARN] 未检测到 nvidia-smi，确保已安装 NVIDIA 驱动"
fi

# 创建 conda 环境
echo "[1/4] 创建 conda 环境: ${ENV_NAME} (Python ${PYTHON_VERSION})"
conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y
eval "$(conda shell.bash hook)"
conda activate ${ENV_NAME}

# 安装 PyTorch
echo "[2/4] 安装 PyTorch 2.7.0 (${CUDA_VERSION})"
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/${CUDA_VERSION}

# 安装依赖
echo "[3/4] 安装项目依赖"
pip install -r requirements.lock.txt

# 安装 rl4co
echo "[4/4] 安装 rl4co (editable mode)"
pip install -e .

# 验证
echo ""
echo "============================================"
echo "  安装完成！验证中..."
echo "============================================"
python -c "
import torch
import rl4co
print(f'  rl4co version: {rl4co.__version__}')
print(f'  PyTorch version: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
"

echo ""
echo "============================================"
echo "  安装成功！使用方法："
echo ""
echo "  conda activate ${ENV_NAME}"
echo ""
echo "  # 训练 SCFO 模型"
echo "  python run.py model=scfo env=mfpdp"
echo ""
echo "  # 完整实验"
echo "  python run.py experiment=routing/scfo_fusion_ablation"
echo ""
echo "  详细说明请查看 DEPLOY.md"
echo "============================================"
