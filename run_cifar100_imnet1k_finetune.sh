#!/bin/bash
set -e

source /root/miniconda3/etc/profile.d/conda.sh
conda activate qvit_env

cd /root/bishe_first
export PYTORCH_ALLOC_CONF=expandable_segments:True

OUT_DIR="results/deit_tiny_float_cifar100_imnet1kft/bs256_ep200"
IMNET_CKPT="results/deit_tiny_float/ckpt/current_checkpoint.pth"

setsid bash -lc "
torchrun --nproc_per_node=1 main.py \
  --model deit_tiny_patch16_224_float \
  --data-path /root/data/cifar-100 \
  --data-set CIFAR \
  --batch-size 256 \
  --lr 1e-4 \
  --min-lr 1e-6 \
  --weight-decay 0.05 \
  --warmup-epochs 1 \
  --epochs 200 \
  --mixup 0.2 \
  --cutmix 0.0 \
  --smoothing 0.0 \
  --aa rand-m5-mstd0.5-inc1 \
  --dist-eval \
  --finetune ${IMNET_CKPT} \
  --output_dir ${OUT_DIR} \
  > ${OUT_DIR}/nohup_imnet1k_finetune.log 2>&1
" < /dev/null > /dev/null 2>&1 &

echo "Started ImageNet-1K -> CIFAR100 finetune in background"
