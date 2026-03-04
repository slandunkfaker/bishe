# bishe_first：Q-ViT / DeiT 量化训练项目说明

本仓库用于 **DeiT 在 CIFAR-100 上的浮点训练、量化微调（QAT）和混合精度量化搜索**，并包含基于 PTQ+LRP 的初始化流程。

---

## 1. 项目概览

- 训练入口：`main.py`
- 主要任务：
  - 浮点模型训练（作为后续量化起点）
  - 从 ImageNet-1K 预训练权重迁移到 CIFAR-100
  - 4-bit 混合精度量化训练（含 bitops 预算约束）
  - PTQ+LRP 引导的量化初始化
- 默认数据集：`CIFAR-100`

---

## 2. 环境与依赖

### 2.1 Python 环境

脚本默认使用 Conda 环境 `qvit_env`：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate qvit_env
```

### 2.2 关键依赖

仓库代码依赖以下核心库：

- `torch`
- `torchvision`
- `timm`

`hubconf.py` 也显式声明了这三项依赖。

### 2.3 数据路径

当前脚本默认数据路径：

```text
/root/data/cifar-100
```

> `datasets.py` 中 CIFAR-100 会通过 `torchvision.datasets.CIFAR100(..., download=True)` 自动下载（若本地不存在）。

---

## 3. 快速开始（推荐顺序）

### Step A：训练 CIFAR-100 浮点基线

```bash
cd /root/bishe_first
source float_train.sh
```

输出目录默认：

```text
results/deit_tiny_float_cifar100/bs256_ep100
```

### Step B：ImageNet-1K 权重迁移到 CIFAR-100（浮点微调）

```bash
cd /root/bishe_first
source run_cifar100_imnet1k_finetune.sh
```

这是后续混合精度量化常用的 `--finetune` 起点。

### Step C：执行混合精度量化训练（4w4a + PTQ/LRP）

```bash
cd /root/bishe_first
source run_cifar100.sh
```

默认会启用：

- `--mixpre`（可学习 bit-width）
- `--head-wise`
- `--ptq-lrp-init`
- `--ptq-crl`
- bitops 区间约束（`--budget-low` / `--budget-high`）

---

## 4. 常用脚本说明

- `float_train.sh`  
  CIFAR-100 浮点训练（100 epoch）。

- `run_cifar100_float.sh`  
  浮点训练（脚本参数独立版本，输出路径与 `float_train.sh` 不同）。

- `run_cifar100_float_refine.sh`  
  从已有浮点 checkpoint 继续训练（后台 `setsid` 启动）。

- `run_cifar100_imnet1k_finetune.sh`  
  从 ImageNet-1K 浮点权重迁移并在 CIFAR-100 微调。

- `run_cifar100.sh`  
  主力混合精度训练脚本（4-bit、PTQ/LRP、softmax 量化保护等）。

- `resume_cifar100_bs256.sh`  
  从已训练好的 80 epoch 量化模型继续到 300 epoch。  
  **注意：该脚本当前 `cd /root/Q-ViT-DeiT_backup`，不是本目录。**

- `uniform_train.sh`  
  旧版多卡（`--nproc_per_node=8`）统一 bit 宽训练示例。

---

## 5. 手动命令模板

如果不想依赖 shell 脚本，可以直接运行：

```bash
cd /root/bishe_first

python -m torch.distributed.launch \
  --nproc_per_node=1 --use_env main.py \
  --model deit_tiny_patch16_224_mix \
  --data-path /root/data/cifar-100 \
  --data-set CIFAR \
  --batch-size 256 \
  --lr 5e-4 --min-lr 1e-5 \
  --epochs 80 --warmup-epochs 5 \
  --wbits 4 --abits 4 \
  --mixpre --head-wise \
  --bitops-scaler 3e-2 \
  --bitops-under-scaler 8e-3 \
  --budget 25.0 --budget-low 23.5 --budget-high 26.5 \
  --stage-ratio 0.9 \
  --ptq-lrp-init --ptq-crl --ptq-crl-sigma 2.0 \
  --calib-iters 2 --calib-images 512 --ptq-calib-method mse \
  --relevance-method gradxact --relevance-epsilon 1e-6 \
  --bit-candidates 2,3,4,6,8 \
  --lrp-weight 0.6 \
  --ptq-sensitivity-weight 0.5 --ptq-sensitivity-method loss \
  --ptq-min-bit 4 \
  --softmax-log2-quant --softmax-min-bit 6 \
  --dist-eval \
  --finetune results/deit_tiny_float_cifar100_imnet1kft/bs256_ep200/ckpt/current_checkpoint.pth \
  --output_dir results/cifar_run_custom/4w4a_example
```

单纯评估已有 checkpoint：

```bash
python -m torch.distributed.launch \
  --nproc_per_node=1 --use_env main.py \
  --model deit_tiny_patch16_224_mix \
  --data-path /root/data/cifar-100 \
  --data-set CIFAR \
  --batch-size 256 \
  --wbits 4 --abits 4 --mixpre --head-wise \
  --resume <your_checkpoint_path> \
  --eval
```

---

## 6. 训练输出与结果文件

设 `--output_dir=<exp_dir>`，则通常包含：

- `<exp_dir>/ckpt/current_checkpoint.pth`  
  当前最新 checkpoint（每个 epoch 更新）。

- `<exp_dir>/ckpt/checkpoint_*.pth`  
  周期性 checkpoint（默认每 20 epoch 保存一次）。

- `<exp_dir>/log.txt`  
  训练与验证指标日志（JSON 行格式）。

- `<exp_dir>/bit.txt`  
  各量化层当前 bit 分配（round 后与浮点值同时记录）。

- `<exp_dir>/q_param.txt`  
  量化层的 bit、scale、梯度等详细参数。

- `<exp_dir>/scales.txt`  
  初始化阶段记录的权重/激活 scale。

- `<exp_dir>/ptq_lrp_init.json`（开启 PTQ+LRP 时）  
  初始化分配与统计信息。

---

## 7. 重要参数速查

### 7.1 基础训练

- `--model`：模型名（如 `deit_tiny_patch16_224_float` / `deit_tiny_patch16_224_mix`）
- `--finetune`：加载预训练权重（仅加载模型参数）
- `--resume`：断点续训（加载优化器/调度器/epoch）
- `--eval`：仅评估

### 7.2 量化与混合精度

- `--wbits`, `--abits`：权重/激活量化位宽
- `--mixpre`：启用可学习位宽
- `--head-wise`：按注意力头进行量化参数建模
- `--stage-ratio`：到该比例 epoch 后冻结 nbits 更新

### 7.3 bitops 约束

- `--budget`：目标 bitops（G）
- `--budget-low`, `--budget-high`：容许区间
- `--bitops-scaler`：超预算惩罚
- `--bitops-under-scaler`：低于下界惩罚

### 7.4 PTQ + LRP 初始化

- `--ptq-lrp-init`：开启初始化流程
- `--bit-candidates`：候选位宽集合
- `--lrp-weight`：相关性分数融合权重
- `--ptq-sensitivity-weight`：敏感度约束权重
- `--ptq-sensitivity-method`：`loss` / `mse`
- `--ptq-calib-method`：`mse` / `minmax`
- `--ptq-min-bit`：初始化最小位宽
- `--ptq-crl` / `--ptq-crl-sigma`：LayerNorm CRL 裁剪

### 7.5 softmax 量化保护

- `--softmax-keep-high-precision`：softmax 输出保持高精度策略
- `--softmax-log2-quant`：使用 log2 量化 softmax 概率
- `--softmax-min-bit`：softmax 最小位宽

---

## 8. 代码结构与重要文件

### 8.1 顶层核心

- `main.py`  
  参数定义、数据加载、模型构建、训练循环、评估、checkpoint/日志写入。

- `engine.py`  
  `train_one_epoch_tb`、`evaluate`、量化初始化与量化参数记录。

- `datasets.py`  
  CIFAR/IMNET/INAT 数据集构建与数据增强。

- `losses.py`  
  训练损失与蒸馏损失封装。

- `utils.py`  
  分布式、日志统计、保存与通用工具。

- `samplers.py`  
  重复增强采样器（RA Sampler）。

### 8.2 模型相关

- `models/vit.py`  
  浮点 DeiT 模型定义（如 `deit_tiny_patch16_224_float`）。

- `models/distill_models.py`  
  蒸馏版本 DeiT 结构与加载逻辑。

### 8.3 量化相关

- `quantization/lsq_layer.py`  
  量化层核心实现（QuantLinear/QuantAct 等）。

- `quantization/quantvit_mixpre.py`  
  混合精度量化 DeiT（含 bitops 统计、head-wise 逻辑、softmax 量化选项）。

- `quantization/quantvit.py`  
  量化 DeiT 的基础版本。

- `quantization/ptq_lrp_init.py`  
  PTQ+LRP 初始化主流程：候选位宽解析、敏感度评估、预算约束分配、结果导出。

- `quantization/binary_layer.py`, `quantization/_quan_base.py`  
  二值与量化基础组件。

### 8.4 结果与辅助

- `results/`  
  训练输出目录（日志、bit 分配、checkpoint）。

- `plot_metrics.py`  
  日志可视化工具（用于绘制训练曲线）。

---

## 9. 常见问题

### Q1：`--finetune` 和 `--resume` 有什么区别？

- `--finetune`：只加载模型参数，常用于“迁移起点”。
- `--resume`：加载模型 + 优化器 + 学习率调度 + epoch，常用于“断点续训”。

### Q2：为什么会生成很多 checkpoint？

- 每个 epoch 都会更新 `current_checkpoint.pth`。
- 每 20 epoch 会额外保存一次 `checkpoint_<epoch>.pth`。

### Q3：量化初始化相关文件在哪里看？

- `scales.txt`：初始化 scale
- `q_param.txt`：训练中量化参数快照
- `ptq_lrp_init.json`：PTQ+LRP 分配详情

---

## 10. 最小可复现建议

建议先跑以下三步（按顺序）：

1. `source float_train.sh`
2. `source run_cifar100_imnet1k_finetune.sh`
3. `source run_cifar100.sh`

这样能稳定得到：

- 浮点基线
- 可用的 finetune 起点
- 4-bit 混合精度量化结果

如果你后续要做论文复现实验，推荐固定随机种子（`--seed`）并保存每次实验的独立 `--output_dir`。