#!/bin/bash

# Configuration
wbits=4
abits=4
lr=5e-4 
wd=0.05
epochs=80
lbd=3e-2
budget=25.0
id=4bit_mixed_cifar_lrp

# Ensure we use the correct environment
source /root/miniconda3/etc/profile.d/conda.sh
conda activate qvit_env

# Data path
DATA_PATH="/root/data/cifar-100"

cd /root/bishe_first

echo "Starting CIFAR-100 Training with:"
echo "Epochs: ${epochs}"
echo "Batch Size: 256"
echo "Data Path: ${DATA_PATH}"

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
--weight-decay ${wd} \
--warmup-epochs 5 \
--wbits ${wbits} \
--abits ${abits} \
--bitops-scaler ${lbd} \
--bitops-under-scaler 8e-3 \
--budget ${budget} \
--budget-low 23.5 \
--budget-high 26.5 \
--stage-ratio 0.9 \
--dist-eval \
--mixpre \
--head-wise \
--softmax-log2-quant \
--softmax-min-bit 6 \
--ptq-lrp-init \
--ptq-crl \
--ptq-crl-sigma 2.0 \
--calib-iters 2 \
--calib-images 512 \
--ptq-calib-method mse \
--relevance-method gradxact \
--relevance-epsilon 1e-6 \
--bit-candidates 2,3,4,6,8 \
--lrp-weight 0.6 \
--ptq-sensitivity-weight 0.5 \
--ptq-sensitivity-method loss \
--ptq-min-bit 4 \
--output_dir results/cifar_run_${id}/${wbits}w${abits}a_bs256_baselr${lr}_wd${wd}_ft${epochs} \
--finetune results/deit_tiny_float_cifar100_imnet1kft/bs256_ep200/ckpt/current_checkpoint.pth
