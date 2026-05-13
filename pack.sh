#!/bin/bash
# 打包 rl4co 项目为可分发的压缩包
# 用法: bash pack.sh
# 输出: rl4co-scfo-deploy.tar.gz

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACK_NAME="rl4co-scfo-deploy"

echo "打包 RL4CO-SCFO 项目..."

cd "${SCRIPT_DIR}"

# 创建临时目录
TMP_DIR=$(mktemp -d)
TARGET="${TMP_DIR}/${PACK_NAME}"
mkdir -p "${TARGET}"

# 复制核心文件（排除大文件和临时文件）
rsync -a --progress \
    --exclude='logs/' \
    --exclude='checkpoints/' \
    --exclude='data/' \
    --exclude='wandb/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='*.egg-info/' \
    --exclude='.git/' \
    --exclude='*.log' \
    --exclude='.eggs/' \
    --exclude='dist/' \
    --exclude='build/' \
    . "${TARGET}/"

# 创建空目录占位
mkdir -p "${TARGET}/logs"
mkdir -p "${TARGET}/checkpoints"
mkdir -p "${TARGET}/data"
touch "${TARGET}/logs/.gitkeep"
touch "${TARGET}/checkpoints/.gitkeep"
touch "${TARGET}/data/.gitkeep"

# 移除 checkpoints 软链接（如果存在）
rm -f "${TARGET}/checkpoints" 2>/dev/null || true
mkdir -p "${TARGET}/checkpoints"
touch "${TARGET}/checkpoints/.gitkeep"

# 打包
cd "${TMP_DIR}"
tar -czf "${SCRIPT_DIR}/${PACK_NAME}.tar.gz" "${PACK_NAME}/"

# 清理
rm -rf "${TMP_DIR}"

SIZE=$(du -h "${SCRIPT_DIR}/${PACK_NAME}.tar.gz" | cut -f1)
echo ""
echo "打包完成: ${PACK_NAME}.tar.gz (${SIZE})"
echo ""
echo "部署到新服务器:"
echo "  1. scp ${PACK_NAME}.tar.gz user@server:/path/"
echo "  2. tar -xzf ${PACK_NAME}.tar.gz"
echo "  3. cd ${PACK_NAME}"
echo "  4. bash setup.sh          # 手动安装"
echo "  5. 或 docker compose up   # Docker 部署"
