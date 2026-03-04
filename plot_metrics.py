import json
import matplotlib.pyplot as plt
import sys
import os

# Default path matching run_cifar100.sh configuration
log_path = '/root/Q-ViT-DeiT/results/cifar_run_4bit_mixed_cifar/4w4a_bs128_baselr5e-4_wd0.05_ft100/log.txt'
output_img = '/root/Q-ViT-DeiT/results/cifar_run_4bit_mixed_cifar/4w4a_bs128_baselr5e-4_wd0.05_ft100/training_curves.png'
# Allow overriding
if len(sys.argv) > 1:
    log_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_img = sys.argv[2]
    else:
        output_img = os.path.dirname(log_path) + '/training_curves.png'

print(f"Reading log from: {log_path}")

if not os.path.exists(log_path):
    print("Log file not found. If training just started, please wait for the first epoch to finish.")
    sys.exit(0) # Exit gracefully

data = []
with open(log_path, 'r') as f:
    for line in f:
        try:
            data.append(json.loads(line))
        except:
            pass

if not data:
    print("No valid JSON data found in log yet.")
    sys.exit(0)

epochs = []
acc1 = []
acc5 = []
test_loss = []
train_loss = []
bitops = []

for d in data:
    if 'epoch' in d:
        epochs.append(d['epoch'])
        acc1.append(d.get('test_acc1'))
        acc5.append(d.get('test_acc5'))
        test_loss.append(d.get('test_loss'))
        train_loss.append(d.get('train_loss'))
        bitops.append(d.get('test_bitops(G)'))

# Plotting
plt.figure(figsize=(15, 10))

# Accuracy
plt.subplot(2, 2, 1)
plt.plot(epochs, acc1, marker='o', label='Top-1 Acc')
if any(acc5):
    plt.plot(epochs, acc5, marker='x', label='Top-5 Acc', alpha=0.7)
plt.title('Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Acc (%)')
plt.legend()
plt.grid(True)

# Loss
plt.subplot(2, 2, 2)
plt.plot(epochs, test_loss, label='Test Loss', marker='o')
plt.plot(epochs, train_loss, label='Train Loss', marker='x')
plt.title('Loss Curves')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# BitOps
plt.subplot(2, 2, 3)
valid_epochs = [e for e, b in zip(epochs, bitops) if b is not None]
valid_bitops = [b for b in bitops if b is not None]
if valid_bitops:
    plt.plot(valid_epochs, valid_bitops, marker='o', color='orange')
    plt.title('BitOps (G)')
    plt.xlabel('Epoch')
    plt.ylabel('Operations (Billions)')
    plt.grid(True)

plt.tight_layout()
plt.savefig(output_img)
print(f"Training curves saved to {output_img}")

plt.ylabel('BitOps')
plt.grid(True)

plt.tight_layout()
plt.savefig('/root/Q-ViT-DeiT/training_metrics.png')
print("Plots saved to /root/Q-ViT-DeiT/training_metrics.png")
