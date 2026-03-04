#!/bin/bash

# CIFAR-100 float checkpoint training
# 输出 checkpoint 用于后续量化训练的 --finetune

set -e

# Config
lr=5e-4
wd=0.05
epochs=100
bs=256
DATA_PATH="/root/data/cifar-100"
OUT_DIR="results/deit_tiny_float_cifar100_bs${bs}_ep${epochs}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate qvit_env

cd /root/bishe_first
export PYTORCH_ALLOC_CONF=expandable_segments:True

python -m torch.distributed.launch \
--nproc_per_node=1 --use_env main.py \
--model deit_tiny_patch16_224_float \
--data-path ${DATA_PATH} \
--data-set CIFAR \
--batch-size ${bs} \
--lr ${lr} \
--min-lr 1e-5 \
--epochs ${epochs} \
--weight-decay ${wd} \
--warmup-epochs 5 \
--dist-eval \
--output_dir ${OUT_DIR}

echo "CIFAR100 float checkpoint: ${OUT_DIR}/ckpt/current_checkpoint.pth"
