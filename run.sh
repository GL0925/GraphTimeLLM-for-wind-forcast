#!/bin/bash

set -euo pipefail

# ============================================================
# DDP 专属训练启动脚本
# 只在 config.PARALLEL_MODE == "ddp" 时使用 torchrun；
# 其他模式直接运行 train.py
#
# 用法：
#   bash run.sh                         → train.py，模型名从 config.ACTIVE_MODEL
#   bash run.sh --joint                 → train_joint.py，模型名从 config.ACTIVE_MODEL
#   bash run.sh --joint --lr 5e-5       → 传其他参数会透传给训练脚本覆盖 config
# ============================================================

PY_BIN=${PY_BIN:-python}
TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}

# 解析入参：--joint 标志走联合训练脚本，其余透传给训练脚本
JOINT=false
EXTRA_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--joint" ]; then
        JOINT=true
    else
        EXTRA_ARGS+=("$arg")
    fi
done

TRAIN_SCRIPT="train.py"
if [ "$JOINT" = true ]; then
    TRAIN_SCRIPT="train_joint.py"
    echo " [Joint Mode] Using $TRAIN_SCRIPT"
fi

MODE=$($PY_BIN -c "import config; print(config.PARALLEL_MODE)")
GPU_IDS=$($PY_BIN -c "import config; print(config.GPU_IDS)")
MASTER_PORT=$($PY_BIN -c "import config; print(config.MASTER_PORT)")

IFS=',' read -r -a GPU_ID_ARRAY <<< "$GPU_IDS"
NUM_GPUS=${#GPU_ID_ARRAY[@]}

echo "============================================================"
echo " Mode: $MODE"
echo " GPU IDs: $GPU_IDS (Total: $NUM_GPUS)"
echo " Script: $TRAIN_SCRIPT"
echo " Extra args: ${EXTRA_ARGS[*]:-}"
echo "============================================================"

export CUDA_VISIBLE_DEVICES="$GPU_IDS"

if [ "$MODE" = "ddp" ]; then
    echo "Starting DDP training with $NUM_GPUS GPUs..."
    $TORCHRUN_BIN --nproc_per_node="$NUM_GPUS" \
                  --master_port="$MASTER_PORT" \
                  "$TRAIN_SCRIPT" "${EXTRA_ARGS[@]}"
else
    echo "Starting $MODE training with plain python..."
    $PY_BIN "$TRAIN_SCRIPT" "${EXTRA_ARGS[@]}"
fi

echo "Training process finished."
