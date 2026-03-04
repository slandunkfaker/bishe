# Q-ViT Reproduction Report

This document records the reproduction steps and preliminary results for the Q-ViT project on the ImageNet dataset.

## 1. Environment Setup
- **Environment**: Anaconda `qvit_env` (Python 3.12, PyTorch 2.9.1+cu128)
- **Dataset**: ImageNet (ILSVRC2012) located at `/root/autodl-tmp/imagenet`
- **Hardware**: NVIDIA GPU (Single Node)

## 2. Data Preparation
The ImageNet dataset was extracted from `/root/autodl-pub/ImageNet` to `/root/autodl-tmp/imagenet`.
Directory structure:
- `/root/autodl-tmp/imagenet/train`: Training set images (1000 classes)
- `/root/autodl-tmp/imagenet/val`: Validation set images

## 3. Training Execution
The training is launched using `run_full_mixed.sh`.

### Key Parameters:
- **Model**: `deit_tiny_patch16_224_mix`
- **Batch Size**: 128 (per GPU)
- **Epochs**: 300
- **Learning Rate**: 5e-4
- **Quantization**: 4-bit weights, 4-bit activations (Mixed Precision)

```bash
bash run_full_mixed.sh
```

## 4. Preliminary Results
Based on the log analysis (first 18 epochs):

- **Training Stability**: The loss curve shows a steady decrease, indicating normal training convergence.
- **Accuracy**: 
  - Top-1 Accuracy reached **25.68%** at Epoch 18.
  - Accuracy is steadily improving from the initial ~0.19%.
- **Computational Cost**: BitOps remained stable around **21.5 G**.

### Metrics Visualization
The following charts visualize the Accuracy, Loss, and BitOps over the recorded epochs:

![Training Metrics](training_metrics.png)

## 5. Logs & Monitoring
- Training logs are saved in: `results/full_run_4bit_mixed/4w4a_bs128_baselr5e-4_wd0.05_ft300/log.txt`
- Real-time output is redirected to: `training.log` (when running in background)

## Notes
- To support the full ImageNet dataset, ensure the disk has sufficient space and I/O performance.
- The training process for 300 epochs requires significant time.
