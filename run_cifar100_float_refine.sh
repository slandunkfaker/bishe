#!/bin/bash
set -e

source /root/miniconda3/etc/profile.d/conda.sh
conda activate qvit_env

cd /root/bishe_first
export PYTORCH_ALLOC_CONF=expandable_segments:True

# 从当前CIFAR100浮点checkpoint继续精调
OUT_DIR="results/deit_tiny_float_cifar100/bs256_ep100"
RESUME_CKPT="${OUT_DIR}/ckpt/current_checkpoint.pth"

# 目标：继续训练到260轮，降低增强强度，提高后期收敛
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
  --epochs 260 \
  --mixup 0.2 \
  --cutmix 0.0 \
  --smoothing 0.0 \
  --aa rand-m5-mstd0.5-inc1 \
  --dist-eval \
  --output_dir ${OUT_DIR} \
  --resume ${RESUME_CKPT} \
  > ${OUT_DIR}/nohup_refine.log 2>&1
" < /dev/null > /dev/null 2>&1 &

echo "Refine training started in background."
