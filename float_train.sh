#!/bin/bash

set -e

# CIFAR100 float baseline (for later PTQ/QAT finetune)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate qvit_env

cd /root/bishe_first

DATA_PATH="/root/data/cifar-100"
OUT_DIR="results/deit_tiny_float_cifar100/bs256_ep100"

echo "Start float training on CIFAR100"
echo "Data: ${DATA_PATH}"
echo "Output: ${OUT_DIR}"

export PYTORCH_ALLOC_CONF=expandable_segments:True

python -m torch.distributed.launch \
--nproc_per_node=1 --use_env main.py \
--model deit_tiny_patch16_224_float \
--data-path ${DATA_PATH} \
--data-set CIFAR \
--batch-size 256 \
--lr 5e-4 \
--min-lr 1e-5 \
--weight-decay 0.05 \
--warmup-epochs 5 \
--epochs 100 \
--dist-eval \
--output_dir ${OUT_DIR}