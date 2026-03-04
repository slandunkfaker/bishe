#!/bin/bash

# Configuration
wbits=4
abits=4
lr=5e-4
wd=0.05
epochs=300
start_epoch=80
lbd=1e-1
budget=21.455
id=4bit_mixed_cifar_bs256_continued

# Source Checkpoint from the previous 80 epochs run
OLD_DIR="results/cifar_run_4bit_mixed_cifar/4w4a_bs256_baselr5e-4_wd0.05_ft80"
FINETUNE_CHECKPOINT="${OLD_DIR}/ckpt/current_checkpoint.pth"

# Ensure we use the correct environment
source /root/miniconda3/etc/profile.d/conda.sh
conda activate qvit_env

# Data path
DATA_PATH="/root/data/cifar-100"

cd /root/Q-ViT-DeiT_backup

echo "Continuing Training from epoch ${start_epoch} to ${epochs}"
echo "Batch Size: 256"
echo "Loading Weights from: ${FINETUNE_CHECKPOINT}"

export PYTORCH_ALLOC_CONF=expandable_segments:True

# Launch Training
python -m torch.distributed.launch \
--nproc_per_node=1 --use_env main.py \
--model deit_tiny_patch16_224_mix \
--data-path ${DATA_PATH} \
--data-set CIFAR \
--batch-size 256 \
--lr ${lr} \
--min-lr 1e-5 \
--epochs ${epochs} \
--start_epoch ${start_epoch} \
--weight-decay ${wd} \
--warmup-epochs 5 \
--wbits ${wbits} \
--abits ${abits} \
--bitops-scaler ${lbd} \
--budget ${budget} \
--stage-ratio 0.9 \
--dist-eval \
--mixpre \
--head-wise \
--output_dir results/cifar_run_${id}/${wbits}w${abits}a_bs256_baselr${lr}_wd${wd}_ft${epochs} \
--finetune ${FINETUNE_CHECKPOINT}
