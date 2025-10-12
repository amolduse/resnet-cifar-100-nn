# ResNet-44 for CIFAR-100 Classification

A PyTorch implementation of a 44-layer Residual Network (ResNet-44) trained on the CIFAR-100 dataset, achieving **81.03% test accuracy** through modern training techniques and architectural optimizations.

## 🎯 Model Overview

This implementation features a custom ResNet-44 architecture specifically designed for CIFAR-100's 32×32 image resolution, incorporating:

- **44-layer deep architecture** with residual connections
- **4-stage feature extraction** (64→128→256→512 channels)
- **100-class classification** for CIFAR-100 fine-grained categories
- **Optimized for small images** - no aggressive downsampling that would harm 32×32 inputs

## 📊 Model Performance

### Final Results (200 Epochs)
- **Best Test Accuracy**: **81.03%** (Epoch 195)
- **Final Test Accuracy**: 80.88% (Epoch 199)
- **Final Training Accuracy**: 83.59%
- **Total Parameters**: ~30M (30,032,292)
- **Model Size**: 114.56 MB

### Training Metrics
| Metric | Value |
|--------|-------|
| Training Time per Epoch | ~85 seconds |
| Peak Test Accuracy | 81.03% |
| Peak Training Accuracy | 84.80% |
| Final Test Loss | 0.8237 |
| Final Training Loss | 1.3414 |

### Accuracy Progression
- **Epoch 11**: 50.17% (First checkpoint saved)
- **Epoch 51**: 60.80%
- **Epoch 100**: 61.46%
- **Epoch 150**: 70.27%
- **Epoch 195**: 81.03% (Best)

## 🏗️ Architecture Details

### Model Summary
```
----------------------------------------------------------------
Total params: 30,032,292
Trainable params: 30,032,292
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.01
Forward/backward pass size (MB): 35.20
Params size (MB): 114.56
Estimated Total Size (MB): 149.77
----------------------------------------------------------------
```

### ResidualBlock
```python
class ResidualBlock(nn.Module):
    - Conv2d (3×3, stride configurable)
    - BatchNorm2d + ReLU
    - Conv2d (3×3, stride 1)
    - BatchNorm2d
    - Residual connection (with downsample if needed)
    - Final ReLU activation
```

### Network Structure
```python
Input (3×32×32)
    ↓
Conv1 (3→64, 3×3, stride=1) + BN + ReLU
    ↓
Layer1: 5× ResidualBlock (64 channels, stride=1)   # 32×32
    ↓
Layer2: 5× ResidualBlock (128 channels, stride=2)  # 16×16
    ↓
Layer3: 5× ResidualBlock (256 channels, stride=2)  # 8×8
    ↓
Layer4: 5× ResidualBlock (512 channels, stride=2)  # 4×4
    ↓
AdaptiveAvgPool2d(1×1)
    ↓
Dropout(0.3) → FC(512→100)
```

**Total Depth**: 1 (conv1) + 4×5×2 (residual blocks) + 1 (fc) = **44 layers**

## 🚀 Key Features

### 1. **Advanced Data Augmentation**
- **Albumentations pipeline** with:
  - Padding (40×40) → Random crop (32×32)
  - Horizontal flip (50% probability)
  - ShiftScaleRotate augmentation (shift=0.1, scale=0.15, rotate=15°)
  - CoarseDropout (cutout) or Gaussian noise (30% probability)
  - CIFAR-100 normalization (mean: [0.5071, 0.4867, 0.4408], std: [0.2675, 0.2565, 0.2761])

### 2. **Regularization Techniques**
- **CutMix augmentation** (50% probability, α=1.0)
- **Label smoothing** (0.1)
- **Dropout** (0.3 before final FC layer)
- **Weight decay** (5e-4)

### 3. **Training Strategy**
- **OneCycleLR scheduler**:
  - Max LR: 0.1
  - Warmup: 30% of training (first 60 epochs)
  - Div factor: 10, Final div factor: 100
- **SGD optimizer** with momentum (0.9)
- **Batch size**: 128 (with CUDA) / 64 (CPU)
- **Total epochs**: 200

### 4. **Architectural Improvements**
- No aggressive early pooling (preserves spatial information)
- Wider channels (64→128→256→512) compared to standard ResNet
- Proper residual connections with projection shortcuts
- Adaptive average pooling for flexible input sizes

## 📈 Training Logs

### Training Dynamics

**Early Training (Epochs 0-10)**
- Rapid improvement from 5.11% → 46.43% training accuracy
- Test accuracy reached 46.43% by epoch 10

**Mid Training (Epochs 11-100)**
- Steady improvement with some fluctuation
- Crossed 50% test accuracy at epoch 11
- Reached 61.46% test accuracy by epoch 100
- Training accuracy: 57.75%

**Late Training (Epochs 100-200)**
- Continued steady improvement
- Reached 70% test accuracy around epoch 145
- Peak accuracy of 81.03% at epoch 195
- Final convergence at ~80.88% test accuracy

### Key Milestones
```
Epoch   Train Acc   Test Acc    Test Loss   Notes
------  ---------   --------    ---------   -----
0       5.11%       11.20%      3.7973      Initial epoch
11      37.92%      50.17%      1.8862      First 50%+ checkpoint
51      54.26%      60.80%      1.4974      60% milestone
100     57.75%      61.46%      1.5273      Halfway point
118     59.46%      67.70%      1.2247      Breaking 67%
145     65.10%      70.25%      1.1723      70% milestone
158     68.73%      73.18%      1.0420      73% milestone
178     77.82%      77.71%      0.9028      Acceleration phase
188     83.97%      80.17%      0.8406      80% milestone
195     81.64%      81.03%      0.8139      🏆 Best accuracy
199     83.59%      80.88%      0.8237      Final epoch
```

### Loss Curves
The model shows consistent loss reduction throughout training:
- **Training Loss**: 4.34 → 1.34 (68% reduction)
- **Test Loss**: 3.80 → 0.82 (78% reduction)

### Convergence Analysis
The model demonstrates excellent generalization with minimal overfitting:
- Train-Test accuracy gap at epoch 195: ~0.6%
- Consistent improvement in test accuracy throughout training
- No significant overfitting even after 200 epochs

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/AmolDuse/era-v4-resnet-cifar-100.git
cd era-v4-resnet-cifar-100

# Install dependencies
pip install torch torchvision
pip install albumentations
pip install tqdm torchsummary
pip install grad-cam  # For Grad-CAM visualizations
pip install huggingface_hub  # For model sharing
```

## 💻 Usage

### Training the Model

```python
from model import Net
from residual_block import ResidualBlock
import torch

# Create ResNet-44 model
def ResNet_44(num_classes=100):
    return Net(ResidualBlock, [5, 5, 5, 5], num_classes=num_classes)

model = ResNet_44(num_classes=100)

# Train for 200 epochs to achieve ~81% accuracy
# python train.py
```

### Loading Pre-trained Model

```python
import torch
from model import Net
from residual_block import ResidualBlock

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet_44(num_classes=100).to(device)

# Load checkpoint
checkpoint = torch.load("era-v4-resnet-cifar-100/pytorch_model.pt", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Loaded model with test accuracy: {checkpoint['test_acc']:.2f}%")
```

### Grad-CAM Visualization

```python
from neural_network_analysis.gradcam_pytorch import show_gradcam_batch

# Visualize model attention on test images
show_gradcam_batch(model, device, test_loader, classes=classes, n=6)
```

## 📁 Project Structure

```
.
├── residual_block.py          # ResidualBlock implementation
├── model.py                    # ResNet-44 architecture
├── train.py                    # Training script with augmentations
├── neural_network_analysis/
│   └── gradcam_pytorch.py     # Grad-CAM visualization utilities
├── era-v4-resnet-cifar-100/   # Model checkpoint directory
│   ├── pytorch_model.pt       # Best model checkpoint
│   └── config.json            # Model configuration
└── README.md                   # This file
```

## 🔬 Training Details

### Hyperparameters
- **Epochs**: 200
- **Batch Size**: 128 (CUDA) / 64 (CPU)
- **Initial Learning Rate**: 0.1
- **Optimizer**: SGD (momentum=0.9, weight_decay=5e-4)
- **Scheduler**: OneCycleLR (max_lr=0.1, pct_start=0.3)
- **CutMix**: α=1.0, probability=0.5
- **Label Smoothing**: 0.1
- **Dropout**: 0.3

### Data Augmentation Pipeline
```python
train_transforms = A.Compose([
    A.PadIfNeeded(min_height=40, min_width=40, p=1.0),
    A.RandomCrop(32, 32, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.5),
    A.OneOf([
        A.CoarseDropout(max_holes=1, max_height=16, max_width=16, ...),
        A.GaussNoise(var_limit=(10.0, 50.0)),
    ], p=0.3),
    A.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ToTensorV2(),
])
```

### Training Environment
- **Hardware**: CUDA-enabled GPU
- **Training Speed**: ~4.58 iterations/second
- **Time per Epoch**: ~85 seconds
- **Total Training Time**: ~4.7 hours (200 epochs)

## 📈 Model Checkpointing

The training script automatically:
- Saves the best model based on validation accuracy (81.03% at epoch 195)
- Uploads to Hugging Face Hub when accuracy > 50%
- Stores model state, optimizer state, epoch number, and accuracy
- Preserves training progress for resumption

## 🤝 Hugging Face Integration

The model is hosted on Hugging Face Hub:
```python
repo_id = "AmolDuse/era-v4-resnet-cifar-100"
```

Download and use the pre-trained model (81.03% accuracy) directly from the Hub.

## 📊 Visualization

### Grad-CAM Analysis
The project includes Grad-CAM visualization support to understand model attention:
- Displays original CIFAR-100 images
- Shows Grad-CAM heatmaps highlighting important regions
- Overlays attention maps on images
- Compares ground truth vs predicted labels across 100 classes

### Training Curves
The training produces four key plots:
1. **Training Loss**: Shows smooth convergence from 4.34 to 1.34
2. **Training Accuracy**: Progressive improvement to 83.59%
3. **Test Loss**: Consistent reduction to 0.82
4. **Test Accuracy**: Steady climb to 81.03%

## 🛠️ Technical Specifications

- **Framework**: PyTorch
- **Dataset**: CIFAR-100 (50,000 training / 10,000 test images)
- **Image Size**: 32×32×3
- **Number of Classes**: 100 (fine-grained labels)
- **Model Parameters**: 30,032,292 (~30M)
- **Model Size**: 114.56 MB
- **Input Memory**: 0.01 MB
- **Forward/Backward Pass**: 35.20 MB

## 🎯 Results Comparison

### Architecture Comparison
| Model | Depth | Params | CIFAR-100 Acc |
|-------|-------|--------|---------------|
| ResNet-44 (Ours) | 44 | 30M | **81.03%** |
| Standard ResNet-44 | 44 | ~2.5M | ~69% |
| ResNet-56 | 56 | ~3M | ~71% |
| WideResNet-28-10 | 28 | ~36M | ~81% |

Our implementation achieves competitive accuracy with wider channels while maintaining reasonable model size.

## 📝 Requirements

```
torch>=1.9.0
torchvision>=0.10.0
albumentations>=1.0.0
numpy
matplotlib
tqdm
torchsummary
grad-cam>=1.4.3
huggingface_hub
```

## 🎓 References

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (He et al., 2015)
- [CutMix: Regularization Strategy to Train Strong Classifiers](https://arxiv.org/abs/1905.04899)
- [Albumentations: Fast and Flexible Image Augmentations](https://arxiv.org/abs/1809.06839)
- [Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates](https://arxiv.org/abs/1708.07120)

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**Amol Duse**
- Hugging Face: [@AmolDuse](https://huggingface.co/AmolDuse)
- GitHub: [@AmolDuse](https://github.com/AmolDuse)

## 🙏 Acknowledgments

- CIFAR-100 dataset creators at the University of Toronto
- PyTorch team for the excellent deep learning framework
- Albumentations library for powerful augmentation pipelines
- pytorch-grad-cam for interpretability tools
- The research community for ResNet and modern training techniques

## 🔍 Future Improvements

Potential areas for enhancement:
- [ ] Experiment with MixUp augmentation
- [ ] Try AutoAugment policies for CIFAR-100
- [ ] Implement knowledge distillation
- [ ] Add progressive resizing
- [ ] Test with cosine annealing scheduler
- [ ] Explore attention mechanisms
- [ ] Apply neural architecture search (NAS)

---

**Note**: This implementation demonstrates state-of-the-art training techniques for image classification on CIFAR-100. The 81.03% test accuracy showcases the effectiveness of combining residual connections, aggressive augmentation, and modern optimization strategies. For production deployment, consider model quantization and pruning for efficiency.

---

**Happy Training! 🎉**

## Logs

----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1           [-1, 64, 32, 32]           1,728
       BatchNorm2d-2           [-1, 64, 32, 32]             128
              ReLU-3           [-1, 64, 32, 32]               0
            Conv2d-4           [-1, 64, 32, 32]          36,864
       BatchNorm2d-5           [-1, 64, 32, 32]             128
              ReLU-6           [-1, 64, 32, 32]               0
            Conv2d-7           [-1, 64, 32, 32]          36,864
       BatchNorm2d-8           [-1, 64, 32, 32]             128
              ReLU-9           [-1, 64, 32, 32]               0
    ResidualBlock-10           [-1, 64, 32, 32]               0
           Conv2d-11           [-1, 64, 32, 32]          36,864
      BatchNorm2d-12           [-1, 64, 32, 32]             128
             ReLU-13           [-1, 64, 32, 32]               0
           Conv2d-14           [-1, 64, 32, 32]          36,864
      BatchNorm2d-15           [-1, 64, 32, 32]             128
             ReLU-16           [-1, 64, 32, 32]               0
    ResidualBlock-17           [-1, 64, 32, 32]               0
           Conv2d-18           [-1, 64, 32, 32]          36,864
      BatchNorm2d-19           [-1, 64, 32, 32]             128
             ReLU-20           [-1, 64, 32, 32]               0
           Conv2d-21           [-1, 64, 32, 32]          36,864
      BatchNorm2d-22           [-1, 64, 32, 32]             128
             ReLU-23           [-1, 64, 32, 32]               0
    ResidualBlock-24           [-1, 64, 32, 32]               0
           Conv2d-25           [-1, 64, 32, 32]          36,864
      BatchNorm2d-26           [-1, 64, 32, 32]             128
             ReLU-27           [-1, 64, 32, 32]               0
           Conv2d-28           [-1, 64, 32, 32]          36,864
      BatchNorm2d-29           [-1, 64, 32, 32]             128
             ReLU-30           [-1, 64, 32, 32]               0
    ResidualBlock-31           [-1, 64, 32, 32]               0
           Conv2d-32           [-1, 64, 32, 32]          36,864
      BatchNorm2d-33           [-1, 64, 32, 32]             128
             ReLU-34           [-1, 64, 32, 32]               0
           Conv2d-35           [-1, 64, 32, 32]          36,864
      BatchNorm2d-36           [-1, 64, 32, 32]             128
             ReLU-37           [-1, 64, 32, 32]               0
    ResidualBlock-38           [-1, 64, 32, 32]               0
           Conv2d-39          [-1, 128, 16, 16]           8,192
      BatchNorm2d-40          [-1, 128, 16, 16]             256
           Conv2d-41          [-1, 128, 16, 16]          73,728
      BatchNorm2d-42          [-1, 128, 16, 16]             256
             ReLU-43          [-1, 128, 16, 16]               0
           Conv2d-44          [-1, 128, 16, 16]         147,456
      BatchNorm2d-45          [-1, 128, 16, 16]             256
             ReLU-46          [-1, 128, 16, 16]               0
    ResidualBlock-47          [-1, 128, 16, 16]               0
           Conv2d-48          [-1, 128, 16, 16]         147,456
      BatchNorm2d-49          [-1, 128, 16, 16]             256
             ReLU-50          [-1, 128, 16, 16]               0
           Conv2d-51          [-1, 128, 16, 16]         147,456
      BatchNorm2d-52          [-1, 128, 16, 16]             256
             ReLU-53          [-1, 128, 16, 16]               0
    ResidualBlock-54          [-1, 128, 16, 16]               0
           Conv2d-55          [-1, 128, 16, 16]         147,456
      BatchNorm2d-56          [-1, 128, 16, 16]             256
             ReLU-57          [-1, 128, 16, 16]               0
           Conv2d-58          [-1, 128, 16, 16]         147,456
      BatchNorm2d-59          [-1, 128, 16, 16]             256
             ReLU-60          [-1, 128, 16, 16]               0
    ResidualBlock-61          [-1, 128, 16, 16]               0
           Conv2d-62          [-1, 128, 16, 16]         147,456
      BatchNorm2d-63          [-1, 128, 16, 16]             256
             ReLU-64          [-1, 128, 16, 16]               0
           Conv2d-65          [-1, 128, 16, 16]         147,456
      BatchNorm2d-66          [-1, 128, 16, 16]             256
             ReLU-67          [-1, 128, 16, 16]               0
    ResidualBlock-68          [-1, 128, 16, 16]               0
           Conv2d-69          [-1, 128, 16, 16]         147,456
      BatchNorm2d-70          [-1, 128, 16, 16]             256
             ReLU-71          [-1, 128, 16, 16]               0
           Conv2d-72          [-1, 128, 16, 16]         147,456
      BatchNorm2d-73          [-1, 128, 16, 16]             256
             ReLU-74          [-1, 128, 16, 16]               0
    ResidualBlock-75          [-1, 128, 16, 16]               0
           Conv2d-76            [-1, 256, 8, 8]          32,768
      BatchNorm2d-77            [-1, 256, 8, 8]             512
           Conv2d-78            [-1, 256, 8, 8]         294,912
      BatchNorm2d-79            [-1, 256, 8, 8]             512
             ReLU-80            [-1, 256, 8, 8]               0
           Conv2d-81            [-1, 256, 8, 8]         589,824
      BatchNorm2d-82            [-1, 256, 8, 8]             512
             ReLU-83            [-1, 256, 8, 8]               0
    ResidualBlock-84            [-1, 256, 8, 8]               0
           Conv2d-85            [-1, 256, 8, 8]         589,824
      BatchNorm2d-86            [-1, 256, 8, 8]             512
             ReLU-87            [-1, 256, 8, 8]               0
           Conv2d-88            [-1, 256, 8, 8]         589,824
      BatchNorm2d-89            [-1, 256, 8, 8]             512
             ReLU-90            [-1, 256, 8, 8]               0
    ResidualBlock-91            [-1, 256, 8, 8]               0
           Conv2d-92            [-1, 256, 8, 8]         589,824
      BatchNorm2d-93            [-1, 256, 8, 8]             512
             ReLU-94            [-1, 256, 8, 8]               0
           Conv2d-95            [-1, 256, 8, 8]         589,824
      BatchNorm2d-96            [-1, 256, 8, 8]             512
             ReLU-97            [-1, 256, 8, 8]               0
    ResidualBlock-98            [-1, 256, 8, 8]               0
           Conv2d-99            [-1, 256, 8, 8]         589,824
     BatchNorm2d-100            [-1, 256, 8, 8]             512
            ReLU-101            [-1, 256, 8, 8]               0
          Conv2d-102            [-1, 256, 8, 8]         589,824
     BatchNorm2d-103            [-1, 256, 8, 8]             512
            ReLU-104            [-1, 256, 8, 8]               0
   ResidualBlock-105            [-1, 256, 8, 8]               0
          Conv2d-106            [-1, 256, 8, 8]         589,824
     BatchNorm2d-107            [-1, 256, 8, 8]             512
            ReLU-108            [-1, 256, 8, 8]               0
          Conv2d-109            [-1, 256, 8, 8]         589,824
     BatchNorm2d-110            [-1, 256, 8, 8]             512
            ReLU-111            [-1, 256, 8, 8]               0
   ResidualBlock-112            [-1, 256, 8, 8]               0
          Conv2d-113            [-1, 512, 4, 4]         131,072
     BatchNorm2d-114            [-1, 512, 4, 4]           1,024
          Conv2d-115            [-1, 512, 4, 4]       1,179,648
     BatchNorm2d-116            [-1, 512, 4, 4]           1,024
            ReLU-117            [-1, 512, 4, 4]               0
          Conv2d-118            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-119            [-1, 512, 4, 4]           1,024
            ReLU-120            [-1, 512, 4, 4]               0
   ResidualBlock-121            [-1, 512, 4, 4]               0
          Conv2d-122            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-123            [-1, 512, 4, 4]           1,024
            ReLU-124            [-1, 512, 4, 4]               0
          Conv2d-125            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-126            [-1, 512, 4, 4]           1,024
            ReLU-127            [-1, 512, 4, 4]               0
   ResidualBlock-128            [-1, 512, 4, 4]               0
          Conv2d-129            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-130            [-1, 512, 4, 4]           1,024
            ReLU-131            [-1, 512, 4, 4]               0
          Conv2d-132            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-133            [-1, 512, 4, 4]           1,024
            ReLU-134            [-1, 512, 4, 4]               0
   ResidualBlock-135            [-1, 512, 4, 4]               0
          Conv2d-136            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-137            [-1, 512, 4, 4]           1,024
            ReLU-138            [-1, 512, 4, 4]               0
          Conv2d-139            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-140            [-1, 512, 4, 4]           1,024
            ReLU-141            [-1, 512, 4, 4]               0
   ResidualBlock-142            [-1, 512, 4, 4]               0
          Conv2d-143            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-144            [-1, 512, 4, 4]           1,024
            ReLU-145            [-1, 512, 4, 4]               0
          Conv2d-146            [-1, 512, 4, 4]       2,359,296
     BatchNorm2d-147            [-1, 512, 4, 4]           1,024
            ReLU-148            [-1, 512, 4, 4]               0
   ResidualBlock-149            [-1, 512, 4, 4]               0
AdaptiveAvgPool2d-150            [-1, 512, 1, 1]               0
         Dropout-151                  [-1, 512]               0
          Linear-152                  [-1, 100]          51,300
================================================================
Total params: 30,032,292
Trainable params: 30,032,292
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.01
Forward/backward pass size (MB): 35.20
Params size (MB): 114.56
Estimated Total Size (MB): 149.77
----------------------------------------------------------------
EPOCH: 0
Loss=4.062119483947754 Batch_id=390 Accuracy=5.11: 100%|██████████| 391/391 [01:26<00:00,  4.50it/s]

Test set: Average loss: 3.7973, Accuracy: 1120/10000 (11.20%)

Epoch 0: Train loss 4.3367, Train acc 5.11%, Test loss 3.7973, Test acc 11.20%
EPOCH: 1
Loss=3.6976451873779297 Batch_id=390 Accuracy=10.73: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 3.5884, Accuracy: 1628/10000 (16.28%)

Epoch 1: Train loss 3.9792, Train acc 10.73%, Test loss 3.5884, Test acc 16.28%
EPOCH: 2
Loss=3.6955058574676514 Batch_id=390 Accuracy=14.39: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 3.2527, Accuracy: 2117/10000 (21.17%)

Epoch 2: Train loss 3.7980, Train acc 14.39%, Test loss 3.2527, Test acc 21.17%
EPOCH: 3
Loss=3.558255672454834 Batch_id=390 Accuracy=18.60: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 3.0464, Accuracy: 2581/10000 (25.81%)

Epoch 3: Train loss 3.6121, Train acc 18.60%, Test loss 3.0464, Test acc 25.81%
EPOCH: 4
Loss=3.3058018684387207 Batch_id=390 Accuracy=22.19: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 2.7197, Accuracy: 3090/10000 (30.90%)

Epoch 4: Train loss 3.4554, Train acc 22.19%, Test loss 2.7197, Test acc 30.90%
EPOCH: 5
Loss=3.3205249309539795 Batch_id=390 Accuracy=25.63: 100%|██████████| 391/391 [01:26<00:00,  4.55it/s]

Test set: Average loss: 2.9007, Accuracy: 3348/10000 (33.48%)

Epoch 5: Train loss 3.3007, Train acc 25.63%, Test loss 2.9007, Test acc 33.48%
EPOCH: 6
Loss=3.067979574203491 Batch_id=390 Accuracy=28.65: 100%|██████████| 391/391 [01:26<00:00,  4.54it/s]

Test set: Average loss: 2.5260, Accuracy: 3925/10000 (39.25%)

Epoch 6: Train loss 3.1972, Train acc 28.65%, Test loss 2.5260, Test acc 39.25%
EPOCH: 7
Loss=3.0295019149780273 Batch_id=390 Accuracy=30.89: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 2.2363, Accuracy: 4171/10000 (41.71%)

Epoch 7: Train loss 3.1039, Train acc 30.89%, Test loss 2.2363, Test acc 41.71%
EPOCH: 8
Loss=2.8491671085357666 Batch_id=390 Accuracy=32.94: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 2.1561, Accuracy: 4276/10000 (42.76%)

Epoch 8: Train loss 3.0226, Train acc 32.94%, Test loss 2.1561, Test acc 42.76%
EPOCH: 9
Loss=4.060159206390381 Batch_id=390 Accuracy=36.46: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 2.0526, Accuracy: 4632/10000 (46.32%)

Epoch 9: Train loss 2.9007, Train acc 36.46%, Test loss 2.0526, Test acc 46.32%
EPOCH: 10
Loss=2.8891255855560303 Batch_id=390 Accuracy=36.66: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 2.0149, Accuracy: 4643/10000 (46.43%)

Epoch 10: Train loss 2.8911, Train acc 36.66%, Test loss 2.0149, Test acc 46.43%
EPOCH: 11
Loss=2.8079915046691895 Batch_id=390 Accuracy=37.92: 100%|██████████| 391/391 [01:26<00:00,  4.54it/s]

Test set: Average loss: 1.8862, Accuracy: 5017/10000 (50.17%)

Epoch 11: Train loss 2.8712, Train acc 37.92%, Test loss 1.8862, Test acc 50.17%
EPOCH: 12
Loss=2.7384257316589355 Batch_id=390 Accuracy=39.81: 100%|██████████| 391/391 [01:26<00:00,  4.55it/s]

Test set: Average loss: 1.9075, Accuracy: 4920/10000 (49.20%)

Epoch 12: Train loss 2.7912, Train acc 39.81%, Test loss 1.9075, Test acc 49.20%
EPOCH: 13
Loss=2.626460075378418 Batch_id=390 Accuracy=41.61: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 1.9546, Accuracy: 4818/10000 (48.18%)

Epoch 13: Train loss 2.7089, Train acc 41.61%, Test loss 1.9546, Test acc 48.18%
EPOCH: 14
Loss=2.6324095726013184 Batch_id=390 Accuracy=41.90: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 1.7445, Accuracy: 5316/10000 (53.16%)

Epoch 14: Train loss 2.6897, Train acc 41.90%, Test loss 1.7445, Test acc 53.16%
EPOCH: 15
Loss=2.38157320022583 Batch_id=390 Accuracy=42.90: 100%|██████████| 391/391 [01:26<00:00,  4.52it/s]

Test set: Average loss: 1.7475, Accuracy: 5383/10000 (53.83%)

Epoch 15: Train loss 2.6727, Train acc 42.90%, Test loss 1.7475, Test acc 53.83%
EPOCH: 16
Loss=3.1600022315979004 Batch_id=390 Accuracy=43.59: 100%|██████████| 391/391 [01:26<00:00,  4.54it/s]

Test set: Average loss: 1.7443, Accuracy: 5361/10000 (53.61%)

Epoch 16: Train loss 2.6641, Train acc 43.59%, Test loss 1.7443, Test acc 53.61%
EPOCH: 17
Loss=2.373722791671753 Batch_id=390 Accuracy=43.13: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 1.8403, Accuracy: 5172/10000 (51.72%)

Epoch 17: Train loss 2.6591, Train acc 43.13%, Test loss 1.8403, Test acc 51.72%
EPOCH: 18
Loss=3.096524715423584 Batch_id=390 Accuracy=44.78: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.6826, Accuracy: 5622/10000 (56.22%)

Epoch 18: Train loss 2.6152, Train acc 44.78%, Test loss 1.6826, Test acc 56.22%
EPOCH: 19
Loss=2.2893829345703125 Batch_id=390 Accuracy=46.13: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.7259, Accuracy: 5393/10000 (53.93%)

Epoch 19: Train loss 2.5746, Train acc 46.13%, Test loss 1.7259, Test acc 53.93%
EPOCH: 20
Loss=2.7213242053985596 Batch_id=390 Accuracy=47.22: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.6283, Accuracy: 5727/10000 (57.27%)

Epoch 20: Train loss 2.5259, Train acc 47.22%, Test loss 1.6283, Test acc 57.27%
EPOCH: 21
Loss=2.609081745147705 Batch_id=390 Accuracy=47.21: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.7809, Accuracy: 5253/10000 (52.53%)

Epoch 21: Train loss 2.5263, Train acc 47.21%, Test loss 1.7809, Test acc 52.53%
EPOCH: 22
Loss=2.5075035095214844 Batch_id=390 Accuracy=48.04: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.7908, Accuracy: 5288/10000 (52.88%)

Epoch 22: Train loss 2.5169, Train acc 48.04%, Test loss 1.7908, Test acc 52.88%
EPOCH: 23
Loss=2.4355101585388184 Batch_id=390 Accuracy=48.18: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 1.6011, Accuracy: 5763/10000 (57.63%)

Epoch 23: Train loss 2.4842, Train acc 48.18%, Test loss 1.6011, Test acc 57.63%
EPOCH: 24
Loss=2.5558483600616455 Batch_id=390 Accuracy=47.54: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.6715, Accuracy: 5534/10000 (55.34%)

Epoch 24: Train loss 2.5398, Train acc 47.54%, Test loss 1.6715, Test acc 55.34%
EPOCH: 25
Loss=2.320584297180176 Batch_id=390 Accuracy=48.47: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.6540, Accuracy: 5647/10000 (56.47%)

Epoch 25: Train loss 2.4889, Train acc 48.47%, Test loss 1.6540, Test acc 56.47%
EPOCH: 26
Loss=2.1275670528411865 Batch_id=390 Accuracy=48.87: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.6042, Accuracy: 5696/10000 (56.96%)

Epoch 26: Train loss 2.4529, Train acc 48.87%, Test loss 1.6042, Test acc 56.96%
EPOCH: 27
Loss=3.2975549697875977 Batch_id=390 Accuracy=49.18: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.6603, Accuracy: 5686/10000 (56.86%)

Epoch 27: Train loss 2.4730, Train acc 49.18%, Test loss 1.6603, Test acc 56.86%
EPOCH: 28
Loss=1.856998085975647 Batch_id=390 Accuracy=48.76: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.7136, Accuracy: 5560/10000 (55.60%)

Epoch 28: Train loss 2.4928, Train acc 48.76%, Test loss 1.7136, Test acc 55.60%
EPOCH: 29
Loss=3.3385326862335205 Batch_id=390 Accuracy=48.86: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.8584, Accuracy: 5248/10000 (52.48%)

Epoch 29: Train loss 2.4837, Train acc 48.86%, Test loss 1.8584, Test acc 52.48%
EPOCH: 30
Loss=2.3967907428741455 Batch_id=390 Accuracy=50.51: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6819, Accuracy: 5662/10000 (56.62%)

Epoch 30: Train loss 2.4171, Train acc 50.51%, Test loss 1.6819, Test acc 56.62%
EPOCH: 31
Loss=2.1764705181121826 Batch_id=390 Accuracy=49.99: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.7165, Accuracy: 5491/10000 (54.91%)

Epoch 31: Train loss 2.4577, Train acc 49.99%, Test loss 1.7165, Test acc 54.91%
EPOCH: 32
Loss=2.2321696281433105 Batch_id=390 Accuracy=50.44: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.8152, Accuracy: 5332/10000 (53.32%)

Epoch 32: Train loss 2.4359, Train acc 50.44%, Test loss 1.8152, Test acc 53.32%
EPOCH: 33
Loss=2.231154680252075 Batch_id=390 Accuracy=50.02: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.7814, Accuracy: 5513/10000 (55.13%)

Epoch 33: Train loss 2.4307, Train acc 50.02%, Test loss 1.7814, Test acc 55.13%
EPOCH: 34
Loss=3.6383919715881348 Batch_id=390 Accuracy=49.51: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6691, Accuracy: 5669/10000 (56.69%)

Epoch 34: Train loss 2.4796, Train acc 49.51%, Test loss 1.6691, Test acc 56.69%
EPOCH: 35
Loss=2.3399908542633057 Batch_id=390 Accuracy=50.45: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.7281, Accuracy: 5533/10000 (55.33%)

Epoch 35: Train loss 2.4197, Train acc 50.45%, Test loss 1.7281, Test acc 55.33%
EPOCH: 36
Loss=2.2610228061676025 Batch_id=390 Accuracy=49.56: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.7327, Accuracy: 5520/10000 (55.20%)

Epoch 36: Train loss 2.4378, Train acc 49.56%, Test loss 1.7327, Test acc 55.20%
EPOCH: 37
Loss=2.3416359424591064 Batch_id=390 Accuracy=51.96: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5917, Accuracy: 5781/10000 (57.81%)

Epoch 37: Train loss 2.3603, Train acc 51.96%, Test loss 1.5917, Test acc 57.81%
EPOCH: 38
Loss=2.3971798419952393 Batch_id=390 Accuracy=50.37: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6999, Accuracy: 5582/10000 (55.82%)

Epoch 38: Train loss 2.4344, Train acc 50.37%, Test loss 1.6999, Test acc 55.82%
EPOCH: 39
Loss=2.2404279708862305 Batch_id=390 Accuracy=51.83: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5422, Accuracy: 5932/10000 (59.32%)

Epoch 39: Train loss 2.3689, Train acc 51.83%, Test loss 1.5422, Test acc 59.32%
EPOCH: 40
Loss=2.065234899520874 Batch_id=390 Accuracy=52.01: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6921, Accuracy: 5661/10000 (56.61%)

Epoch 40: Train loss 2.3628, Train acc 52.01%, Test loss 1.6921, Test acc 56.61%
EPOCH: 41
Loss=2.070162773132324 Batch_id=390 Accuracy=51.52: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6503, Accuracy: 5815/10000 (58.15%)

Epoch 41: Train loss 2.3859, Train acc 51.52%, Test loss 1.6503, Test acc 58.15%
EPOCH: 42
Loss=2.156371593475342 Batch_id=390 Accuracy=51.91: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.5361, Accuracy: 5919/10000 (59.19%)

Epoch 42: Train loss 2.3762, Train acc 51.91%, Test loss 1.5361, Test acc 59.19%
EPOCH: 43
Loss=2.342341661453247 Batch_id=390 Accuracy=52.20: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5999, Accuracy: 5820/10000 (58.20%)

Epoch 43: Train loss 2.3798, Train acc 52.20%, Test loss 1.5999, Test acc 58.20%
EPOCH: 44
Loss=1.8239991664886475 Batch_id=390 Accuracy=51.52: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6201, Accuracy: 5848/10000 (58.48%)

Epoch 44: Train loss 2.3863, Train acc 51.52%, Test loss 1.6201, Test acc 58.48%
EPOCH: 45
Loss=2.2058629989624023 Batch_id=390 Accuracy=51.34: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5706, Accuracy: 5891/10000 (58.91%)

Epoch 45: Train loss 2.4093, Train acc 51.34%, Test loss 1.5706, Test acc 58.91%
EPOCH: 46
Loss=2.2604641914367676 Batch_id=390 Accuracy=51.18: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.6924, Accuracy: 5622/10000 (56.22%)

Epoch 46: Train loss 2.3797, Train acc 51.18%, Test loss 1.6924, Test acc 56.22%
EPOCH: 47
Loss=2.1583590507507324 Batch_id=390 Accuracy=52.97: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5994, Accuracy: 5889/10000 (58.89%)

Epoch 47: Train loss 2.3445, Train acc 52.97%, Test loss 1.5994, Test acc 58.89%
EPOCH: 48
Loss=3.1098241806030273 Batch_id=390 Accuracy=52.50: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.6317, Accuracy: 5793/10000 (57.93%)

Epoch 48: Train loss 2.3606, Train acc 52.50%, Test loss 1.6317, Test acc 57.93%
EPOCH: 49
Loss=2.2863998413085938 Batch_id=390 Accuracy=52.44: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.6317, Accuracy: 5747/10000 (57.47%)

Epoch 49: Train loss 2.3647, Train acc 52.44%, Test loss 1.6317, Test acc 57.47%
EPOCH: 50
Loss=1.9525723457336426 Batch_id=390 Accuracy=52.58: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5597, Accuracy: 5982/10000 (59.82%)

Epoch 50: Train loss 2.3575, Train acc 52.58%, Test loss 1.5597, Test acc 59.82%
EPOCH: 51
Loss=2.050222873687744 Batch_id=390 Accuracy=54.26: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.4974, Accuracy: 6080/10000 (60.80%)

Epoch 51: Train loss 2.2918, Train acc 54.26%, Test loss 1.4974, Test acc 60.80%
EPOCH: 52
Loss=2.0976243019104004 Batch_id=390 Accuracy=52.95: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6452, Accuracy: 5729/10000 (57.29%)

Epoch 52: Train loss 2.3320, Train acc 52.95%, Test loss 1.6452, Test acc 57.29%
EPOCH: 53
Loss=2.0541059970855713 Batch_id=390 Accuracy=53.97: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5430, Accuracy: 6000/10000 (60.00%)

Epoch 53: Train loss 2.3155, Train acc 53.97%, Test loss 1.5430, Test acc 60.00%
EPOCH: 54
Loss=2.106590747833252 Batch_id=390 Accuracy=54.14: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.7030, Accuracy: 5631/10000 (56.31%)

Epoch 54: Train loss 2.2913, Train acc 54.14%, Test loss 1.7030, Test acc 56.31%
EPOCH: 55
Loss=2.3407342433929443 Batch_id=390 Accuracy=53.23: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5580, Accuracy: 5953/10000 (59.53%)

Epoch 55: Train loss 2.3276, Train acc 53.23%, Test loss 1.5580, Test acc 59.53%
EPOCH: 56
Loss=1.9347195625305176 Batch_id=390 Accuracy=53.46: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5027, Accuracy: 6124/10000 (61.24%)

Epoch 56: Train loss 2.3392, Train acc 53.46%, Test loss 1.5027, Test acc 61.24%
EPOCH: 57
Loss=2.0826170444488525 Batch_id=390 Accuracy=53.61: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5509, Accuracy: 5922/10000 (59.22%)

Epoch 57: Train loss 2.3089, Train acc 53.61%, Test loss 1.5509, Test acc 59.22%
EPOCH: 58
Loss=2.237177848815918 Batch_id=390 Accuracy=52.77: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5335, Accuracy: 6002/10000 (60.02%)

Epoch 58: Train loss 2.3530, Train acc 52.77%, Test loss 1.5335, Test acc 60.02%
EPOCH: 59
Loss=2.2464728355407715 Batch_id=390 Accuracy=54.07: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4048, Accuracy: 6277/10000 (62.77%)

Epoch 59: Train loss 2.2966, Train acc 54.07%, Test loss 1.4048, Test acc 62.77%
EPOCH: 60
Loss=2.4264614582061768 Batch_id=390 Accuracy=54.65: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4837, Accuracy: 6115/10000 (61.15%)

Epoch 60: Train loss 2.2894, Train acc 54.65%, Test loss 1.4837, Test acc 61.15%
EPOCH: 61
Loss=2.9882614612579346 Batch_id=390 Accuracy=54.08: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6069, Accuracy: 5853/10000 (58.53%)

Epoch 61: Train loss 2.3288, Train acc 54.08%, Test loss 1.6069, Test acc 58.53%
EPOCH: 62
Loss=2.1616649627685547 Batch_id=390 Accuracy=53.68: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4899, Accuracy: 6124/10000 (61.24%)

Epoch 62: Train loss 2.3163, Train acc 53.68%, Test loss 1.4899, Test acc 61.24%
EPOCH: 63
Loss=2.266937732696533 Batch_id=390 Accuracy=54.18: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4673, Accuracy: 6099/10000 (60.99%)

Epoch 63: Train loss 2.2890, Train acc 54.18%, Test loss 1.4673, Test acc 60.99%
EPOCH: 64
Loss=2.2646758556365967 Batch_id=390 Accuracy=54.42: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.7148, Accuracy: 5549/10000 (55.49%)

Epoch 64: Train loss 2.3091, Train acc 54.42%, Test loss 1.7148, Test acc 55.49%
EPOCH: 65
Loss=2.757720947265625 Batch_id=390 Accuracy=54.67: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6209, Accuracy: 5795/10000 (57.95%)

Epoch 65: Train loss 2.2607, Train acc 54.67%, Test loss 1.6209, Test acc 57.95%
EPOCH: 66
Loss=2.2822861671447754 Batch_id=390 Accuracy=54.03: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5394, Accuracy: 6023/10000 (60.23%)

Epoch 66: Train loss 2.3156, Train acc 54.03%, Test loss 1.5394, Test acc 60.23%
EPOCH: 67
Loss=3.5868613719940186 Batch_id=390 Accuracy=55.35: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5602, Accuracy: 5955/10000 (59.55%)

Epoch 67: Train loss 2.2714, Train acc 55.35%, Test loss 1.5602, Test acc 59.55%
EPOCH: 68
Loss=3.6160671710968018 Batch_id=390 Accuracy=55.01: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6915, Accuracy: 5729/10000 (57.29%)

Epoch 68: Train loss 2.2808, Train acc 55.01%, Test loss 1.6915, Test acc 57.29%
EPOCH: 69
Loss=3.5342400074005127 Batch_id=390 Accuracy=54.16: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4996, Accuracy: 6156/10000 (61.56%)

Epoch 69: Train loss 2.3206, Train acc 54.16%, Test loss 1.4996, Test acc 61.56%
EPOCH: 70
Loss=2.790924072265625 Batch_id=390 Accuracy=53.75: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6081, Accuracy: 5869/10000 (58.69%)

Epoch 70: Train loss 2.3131, Train acc 53.75%, Test loss 1.6081, Test acc 58.69%
EPOCH: 71
Loss=2.2124156951904297 Batch_id=390 Accuracy=55.21: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4423, Accuracy: 6235/10000 (62.35%)

Epoch 71: Train loss 2.2760, Train acc 55.21%, Test loss 1.4423, Test acc 62.35%
EPOCH: 72
Loss=2.2605555057525635 Batch_id=390 Accuracy=55.09: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5045, Accuracy: 6085/10000 (60.85%)

Epoch 72: Train loss 2.2700, Train acc 55.09%, Test loss 1.5045, Test acc 60.85%
EPOCH: 73
Loss=2.0347962379455566 Batch_id=390 Accuracy=55.00: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5797, Accuracy: 5896/10000 (58.96%)

Epoch 73: Train loss 2.2954, Train acc 55.00%, Test loss 1.5797, Test acc 58.96%
EPOCH: 74
Loss=2.0759615898132324 Batch_id=390 Accuracy=55.18: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5227, Accuracy: 6039/10000 (60.39%)

Epoch 74: Train loss 2.2687, Train acc 55.18%, Test loss 1.5227, Test acc 60.39%
EPOCH: 75
Loss=1.9334040880203247 Batch_id=390 Accuracy=54.42: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4774, Accuracy: 6074/10000 (60.74%)

Epoch 75: Train loss 2.2977, Train acc 54.42%, Test loss 1.4774, Test acc 60.74%
EPOCH: 76
Loss=1.9411497116088867 Batch_id=390 Accuracy=55.75: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5000, Accuracy: 6046/10000 (60.46%)

Epoch 76: Train loss 2.2505, Train acc 55.75%, Test loss 1.5000, Test acc 60.46%
EPOCH: 77
Loss=1.993443250656128 Batch_id=390 Accuracy=55.80: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3802, Accuracy: 6392/10000 (63.92%)

Epoch 77: Train loss 2.2341, Train acc 55.80%, Test loss 1.3802, Test acc 63.92%
EPOCH: 78
Loss=1.9603197574615479 Batch_id=390 Accuracy=54.31: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5289, Accuracy: 6049/10000 (60.49%)

Epoch 78: Train loss 2.2957, Train acc 54.31%, Test loss 1.5289, Test acc 60.49%
EPOCH: 79
Loss=2.0380730628967285 Batch_id=390 Accuracy=54.83: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.6201, Accuracy: 5879/10000 (58.79%)

Epoch 79: Train loss 2.2675, Train acc 54.83%, Test loss 1.6201, Test acc 58.79%
EPOCH: 80
Loss=2.060241222381592 Batch_id=390 Accuracy=55.85: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.3955, Accuracy: 6339/10000 (63.39%)

Epoch 80: Train loss 2.2549, Train acc 55.85%, Test loss 1.3955, Test acc 63.39%
EPOCH: 81
Loss=3.335737705230713 Batch_id=390 Accuracy=55.67: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4299, Accuracy: 6260/10000 (62.60%)

Epoch 81: Train loss 2.2612, Train acc 55.67%, Test loss 1.4299, Test acc 62.60%
EPOCH: 82
Loss=2.1499247550964355 Batch_id=390 Accuracy=54.41: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4781, Accuracy: 6258/10000 (62.58%)

Epoch 82: Train loss 2.2875, Train acc 54.41%, Test loss 1.4781, Test acc 62.58%
EPOCH: 83
Loss=2.015388250350952 Batch_id=390 Accuracy=54.72: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.6012, Accuracy: 5949/10000 (59.49%)

Epoch 83: Train loss 2.2810, Train acc 54.72%, Test loss 1.6012, Test acc 59.49%
EPOCH: 84
Loss=2.1472225189208984 Batch_id=390 Accuracy=56.42: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5015, Accuracy: 6079/10000 (60.79%)

Epoch 84: Train loss 2.2112, Train acc 56.42%, Test loss 1.5015, Test acc 60.79%
EPOCH: 85
Loss=2.3339388370513916 Batch_id=390 Accuracy=56.28: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.4892, Accuracy: 6157/10000 (61.57%)

Epoch 85: Train loss 2.2230, Train acc 56.28%, Test loss 1.4892, Test acc 61.57%
EPOCH: 86
Loss=3.0822529792785645 Batch_id=390 Accuracy=55.80: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4938, Accuracy: 6105/10000 (61.05%)

Epoch 86: Train loss 2.2274, Train acc 55.80%, Test loss 1.4938, Test acc 61.05%
EPOCH: 87
Loss=3.3473143577575684 Batch_id=390 Accuracy=55.59: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5709, Accuracy: 6079/10000 (60.79%)

Epoch 87: Train loss 2.2576, Train acc 55.59%, Test loss 1.5709, Test acc 60.79%
EPOCH: 88
Loss=2.0770254135131836 Batch_id=390 Accuracy=56.88: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3739, Accuracy: 6389/10000 (63.89%)

Epoch 88: Train loss 2.2233, Train acc 56.88%, Test loss 1.3739, Test acc 63.89%
EPOCH: 89
Loss=2.046323299407959 Batch_id=390 Accuracy=56.45: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4869, Accuracy: 6159/10000 (61.59%)

Epoch 89: Train loss 2.2012, Train acc 56.45%, Test loss 1.4869, Test acc 61.59%
EPOCH: 90
Loss=1.9091055393218994 Batch_id=390 Accuracy=56.46: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4211, Accuracy: 6272/10000 (62.72%)

Epoch 90: Train loss 2.2456, Train acc 56.46%, Test loss 1.4211, Test acc 62.72%
EPOCH: 91
Loss=2.181635618209839 Batch_id=390 Accuracy=56.20: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5189, Accuracy: 6146/10000 (61.46%)

Epoch 91: Train loss 2.2357, Train acc 56.20%, Test loss 1.5189, Test acc 61.46%
EPOCH: 92
Loss=3.6532726287841797 Batch_id=390 Accuracy=55.07: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4096, Accuracy: 6350/10000 (63.50%)

Epoch 92: Train loss 2.2647, Train acc 55.07%, Test loss 1.4096, Test acc 63.50%
EPOCH: 93
Loss=1.9977717399597168 Batch_id=390 Accuracy=56.18: 100%|██████████| 391/391 [01:25<00:00,  4.56it/s]

Test set: Average loss: 1.4218, Accuracy: 6325/10000 (63.25%)

Epoch 93: Train loss 2.2463, Train acc 56.18%, Test loss 1.4218, Test acc 63.25%
EPOCH: 94
Loss=2.4708919525146484 Batch_id=390 Accuracy=56.41: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5100, Accuracy: 6109/10000 (61.09%)

Epoch 94: Train loss 2.2011, Train acc 56.41%, Test loss 1.5100, Test acc 61.09%
EPOCH: 95
Loss=2.1047887802124023 Batch_id=390 Accuracy=57.20: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 1.3816, Accuracy: 6466/10000 (64.66%)

Epoch 95: Train loss 2.2193, Train acc 57.20%, Test loss 1.3816, Test acc 64.66%
EPOCH: 96
Loss=3.180579900741577 Batch_id=390 Accuracy=56.45: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3886, Accuracy: 6393/10000 (63.93%)

Epoch 96: Train loss 2.2200, Train acc 56.45%, Test loss 1.3886, Test acc 63.93%
EPOCH: 97
Loss=1.9214493036270142 Batch_id=390 Accuracy=57.66: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4674, Accuracy: 6197/10000 (61.97%)

Epoch 97: Train loss 2.1979, Train acc 57.66%, Test loss 1.4674, Test acc 61.97%
EPOCH: 98
Loss=1.9547622203826904 Batch_id=390 Accuracy=58.49: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4152, Accuracy: 6367/10000 (63.67%)

Epoch 98: Train loss 2.1636, Train acc 58.49%, Test loss 1.4152, Test acc 63.67%
EPOCH: 99
Loss=2.076022148132324 Batch_id=390 Accuracy=56.69: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.5096, Accuracy: 6030/10000 (60.30%)

Epoch 99: Train loss 2.2071, Train acc 56.69%, Test loss 1.5096, Test acc 60.30%
EPOCH: 100
Loss=2.935736656188965 Batch_id=390 Accuracy=57.75: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.5273, Accuracy: 6146/10000 (61.46%)

Epoch 100: Train loss 2.1955, Train acc 57.75%, Test loss 1.5273, Test acc 61.46%
EPOCH: 101
Loss=2.0333096981048584 Batch_id=390 Accuracy=57.68: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4851, Accuracy: 6190/10000 (61.90%)

Epoch 101: Train loss 2.2001, Train acc 57.68%, Test loss 1.4851, Test acc 61.90%
EPOCH: 102
Loss=2.1379666328430176 Batch_id=390 Accuracy=56.92: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.3944, Accuracy: 6433/10000 (64.33%)

Epoch 102: Train loss 2.1941, Train acc 56.92%, Test loss 1.3944, Test acc 64.33%
EPOCH: 103
Loss=2.2885358333587646 Batch_id=390 Accuracy=57.27: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3998, Accuracy: 6341/10000 (63.41%)

Epoch 103: Train loss 2.2034, Train acc 57.27%, Test loss 1.3998, Test acc 63.41%
EPOCH: 104
Loss=2.0725293159484863 Batch_id=390 Accuracy=57.49: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.2916, Accuracy: 6636/10000 (66.36%)

Epoch 104: Train loss 2.1702, Train acc 57.49%, Test loss 1.2916, Test acc 66.36%
EPOCH: 105
Loss=1.8626765012741089 Batch_id=390 Accuracy=56.14: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4698, Accuracy: 6246/10000 (62.46%)

Epoch 105: Train loss 2.2412, Train acc 56.14%, Test loss 1.4698, Test acc 62.46%
EPOCH: 106
Loss=3.16574764251709 Batch_id=390 Accuracy=57.01: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.3673, Accuracy: 6472/10000 (64.72%)

Epoch 106: Train loss 2.1911, Train acc 57.01%, Test loss 1.3673, Test acc 64.72%
EPOCH: 107
Loss=2.140306234359741 Batch_id=390 Accuracy=57.08: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4168, Accuracy: 6250/10000 (62.50%)

Epoch 107: Train loss 2.2003, Train acc 57.08%, Test loss 1.4168, Test acc 62.50%
EPOCH: 108
Loss=1.9644527435302734 Batch_id=390 Accuracy=58.07: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3738, Accuracy: 6455/10000 (64.55%)

Epoch 108: Train loss 2.1521, Train acc 58.07%, Test loss 1.3738, Test acc 64.55%
EPOCH: 109
Loss=2.04775071144104 Batch_id=390 Accuracy=58.17: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3396, Accuracy: 6509/10000 (65.09%)

Epoch 109: Train loss 2.1696, Train acc 58.17%, Test loss 1.3396, Test acc 65.09%
EPOCH: 110
Loss=2.1665377616882324 Batch_id=390 Accuracy=57.98: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3068, Accuracy: 6543/10000 (65.43%)

Epoch 110: Train loss 2.1767, Train acc 57.98%, Test loss 1.3068, Test acc 65.43%
EPOCH: 111
Loss=3.1528849601745605 Batch_id=390 Accuracy=59.71: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.4588, Accuracy: 6243/10000 (62.43%)

Epoch 111: Train loss 2.1244, Train acc 59.71%, Test loss 1.4588, Test acc 62.43%
EPOCH: 112
Loss=2.176358938217163 Batch_id=390 Accuracy=58.30: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.3431, Accuracy: 6511/10000 (65.11%)

Epoch 112: Train loss 2.1732, Train acc 58.30%, Test loss 1.3431, Test acc 65.11%
EPOCH: 113
Loss=3.554291009902954 Batch_id=390 Accuracy=57.62: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3069, Accuracy: 6617/10000 (66.17%)

Epoch 113: Train loss 2.1988, Train acc 57.62%, Test loss 1.3069, Test acc 66.17%
EPOCH: 114
Loss=2.0204579830169678 Batch_id=390 Accuracy=57.82: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3129, Accuracy: 6609/10000 (66.09%)

Epoch 114: Train loss 2.1791, Train acc 57.82%, Test loss 1.3129, Test acc 66.09%
EPOCH: 115
Loss=1.8197004795074463 Batch_id=390 Accuracy=59.55: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.3891, Accuracy: 6408/10000 (64.08%)

Epoch 115: Train loss 2.1260, Train acc 59.55%, Test loss 1.3891, Test acc 64.08%
EPOCH: 116
Loss=2.0254430770874023 Batch_id=390 Accuracy=59.46: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.4265, Accuracy: 6346/10000 (63.46%)

Epoch 116: Train loss 2.1189, Train acc 59.46%, Test loss 1.4265, Test acc 63.46%
EPOCH: 117
Loss=1.9351398944854736 Batch_id=390 Accuracy=59.13: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3216, Accuracy: 6540/10000 (65.40%)

Epoch 117: Train loss 2.1222, Train acc 59.13%, Test loss 1.3216, Test acc 65.40%
EPOCH: 118
Loss=1.890010118484497 Batch_id=390 Accuracy=59.46: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.2247, Accuracy: 6770/10000 (67.70%)

Epoch 118: Train loss 2.1173, Train acc 59.46%, Test loss 1.2247, Test acc 67.70%
EPOCH: 119
Loss=2.001295328140259 Batch_id=390 Accuracy=58.35: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2935, Accuracy: 6593/10000 (65.93%)

Epoch 119: Train loss 2.1532, Train acc 58.35%, Test loss 1.2935, Test acc 65.93%
EPOCH: 120
Loss=1.9587639570236206 Batch_id=390 Accuracy=60.04: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.3475, Accuracy: 6518/10000 (65.18%)

Epoch 120: Train loss 2.1029, Train acc 60.04%, Test loss 1.3475, Test acc 65.18%
EPOCH: 121
Loss=2.092663526535034 Batch_id=390 Accuracy=59.73: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3708, Accuracy: 6463/10000 (64.63%)

Epoch 121: Train loss 2.1248, Train acc 59.73%, Test loss 1.3708, Test acc 64.63%
EPOCH: 122
Loss=1.8423089981079102 Batch_id=390 Accuracy=59.43: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.2943, Accuracy: 6584/10000 (65.84%)

Epoch 122: Train loss 2.1248, Train acc 59.43%, Test loss 1.2943, Test acc 65.84%
EPOCH: 123
Loss=1.973442554473877 Batch_id=390 Accuracy=61.31: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2277, Accuracy: 6784/10000 (67.84%)

Epoch 123: Train loss 2.0668, Train acc 61.31%, Test loss 1.2277, Test acc 67.84%
EPOCH: 124
Loss=1.9795801639556885 Batch_id=390 Accuracy=60.16: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3231, Accuracy: 6592/10000 (65.92%)

Epoch 124: Train loss 2.0857, Train acc 60.16%, Test loss 1.3231, Test acc 65.92%
EPOCH: 125
Loss=1.7632009983062744 Batch_id=390 Accuracy=61.05: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2801, Accuracy: 6688/10000 (66.88%)

Epoch 125: Train loss 2.0684, Train acc 61.05%, Test loss 1.2801, Test acc 66.88%
EPOCH: 126
Loss=1.842910647392273 Batch_id=390 Accuracy=59.07: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3222, Accuracy: 6643/10000 (66.43%)

Epoch 126: Train loss 2.1278, Train acc 59.07%, Test loss 1.3222, Test acc 66.43%
EPOCH: 127
Loss=3.1302738189697266 Batch_id=390 Accuracy=61.14: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3798, Accuracy: 6471/10000 (64.71%)

Epoch 127: Train loss 2.0745, Train acc 61.14%, Test loss 1.3798, Test acc 64.71%
EPOCH: 128
Loss=1.934943437576294 Batch_id=390 Accuracy=61.36: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3323, Accuracy: 6520/10000 (65.20%)

Epoch 128: Train loss 2.0671, Train acc 61.36%, Test loss 1.3323, Test acc 65.20%
EPOCH: 129
Loss=3.53263258934021 Batch_id=390 Accuracy=60.35: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2877, Accuracy: 6651/10000 (66.51%)

Epoch 129: Train loss 2.0964, Train acc 60.35%, Test loss 1.2877, Test acc 66.51%
EPOCH: 130
Loss=1.982128381729126 Batch_id=390 Accuracy=61.60: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.3882, Accuracy: 6455/10000 (64.55%)

Epoch 130: Train loss 2.0655, Train acc 61.60%, Test loss 1.3882, Test acc 64.55%
EPOCH: 131
Loss=2.2976410388946533 Batch_id=390 Accuracy=60.17: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.2982, Accuracy: 6625/10000 (66.25%)

Epoch 131: Train loss 2.1009, Train acc 60.17%, Test loss 1.2982, Test acc 66.25%
EPOCH: 132
Loss=2.055997610092163 Batch_id=390 Accuracy=61.19: 100%|██████████| 391/391 [01:25<00:00,  4.55it/s]

Test set: Average loss: 1.3290, Accuracy: 6556/10000 (65.56%)

Epoch 132: Train loss 2.0571, Train acc 61.19%, Test loss 1.3290, Test acc 65.56%
EPOCH: 133
Loss=1.9740869998931885 Batch_id=390 Accuracy=61.48: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.2222, Accuracy: 6836/10000 (68.36%)

Epoch 133: Train loss 2.0634, Train acc 61.48%, Test loss 1.2222, Test acc 68.36%
EPOCH: 134
Loss=3.647042751312256 Batch_id=390 Accuracy=62.93: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2915, Accuracy: 6665/10000 (66.65%)

Epoch 134: Train loss 2.0012, Train acc 62.93%, Test loss 1.2915, Test acc 66.65%
EPOCH: 135
Loss=1.9118623733520508 Batch_id=390 Accuracy=61.74: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2003, Accuracy: 6875/10000 (68.75%)

Epoch 135: Train loss 2.0327, Train acc 61.74%, Test loss 1.2003, Test acc 68.75%
EPOCH: 136
Loss=1.992127537727356 Batch_id=390 Accuracy=62.58: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.2138, Accuracy: 6881/10000 (68.81%)

Epoch 136: Train loss 2.0353, Train acc 62.58%, Test loss 1.2138, Test acc 68.81%
EPOCH: 137
Loss=1.848518967628479 Batch_id=390 Accuracy=63.21: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3117, Accuracy: 6642/10000 (66.42%)

Epoch 137: Train loss 2.0069, Train acc 63.21%, Test loss 1.3117, Test acc 66.42%
EPOCH: 138
Loss=3.5590643882751465 Batch_id=390 Accuracy=64.43: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2091, Accuracy: 6882/10000 (68.82%)

Epoch 138: Train loss 1.9550, Train acc 64.43%, Test loss 1.2091, Test acc 68.82%
EPOCH: 139
Loss=1.8058183193206787 Batch_id=390 Accuracy=63.28: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2254, Accuracy: 6834/10000 (68.34%)

Epoch 139: Train loss 2.0039, Train acc 63.28%, Test loss 1.2254, Test acc 68.34%
EPOCH: 140
Loss=1.6372590065002441 Batch_id=390 Accuracy=62.63: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1560, Accuracy: 6973/10000 (69.73%)

Epoch 140: Train loss 1.9855, Train acc 62.63%, Test loss 1.1560, Test acc 69.73%
EPOCH: 141
Loss=1.1716877222061157 Batch_id=390 Accuracy=62.37: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.2593, Accuracy: 6792/10000 (67.92%)

Epoch 141: Train loss 2.0187, Train acc 62.37%, Test loss 1.2593, Test acc 67.92%
EPOCH: 142
Loss=2.010221242904663 Batch_id=390 Accuracy=63.78: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1826, Accuracy: 6935/10000 (69.35%)

Epoch 142: Train loss 1.9973, Train acc 63.78%, Test loss 1.1826, Test acc 69.35%
EPOCH: 143
Loss=3.2827935218811035 Batch_id=390 Accuracy=63.23: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2109, Accuracy: 6873/10000 (68.73%)

Epoch 143: Train loss 1.9544, Train acc 63.23%, Test loss 1.2109, Test acc 68.73%
EPOCH: 144
Loss=2.0212643146514893 Batch_id=390 Accuracy=64.27: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.3078, Accuracy: 6680/10000 (66.80%)

Epoch 144: Train loss 1.9760, Train acc 64.27%, Test loss 1.3078, Test acc 66.80%
EPOCH: 145
Loss=1.9080450534820557 Batch_id=390 Accuracy=65.10: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.1723, Accuracy: 7025/10000 (70.25%)

Epoch 145: Train loss 1.9493, Train acc 65.10%, Test loss 1.1723, Test acc 70.25%
EPOCH: 146
Loss=1.6218127012252808 Batch_id=390 Accuracy=63.55: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.1505, Accuracy: 6941/10000 (69.41%)

Epoch 146: Train loss 1.9860, Train acc 63.55%, Test loss 1.1505, Test acc 69.41%
EPOCH: 147
Loss=1.823746681213379 Batch_id=390 Accuracy=65.93: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.2266, Accuracy: 6831/10000 (68.31%)

Epoch 147: Train loss 1.8990, Train acc 65.93%, Test loss 1.2266, Test acc 68.31%
EPOCH: 148
Loss=1.7681686878204346 Batch_id=390 Accuracy=65.48: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.1628, Accuracy: 6987/10000 (69.87%)

Epoch 148: Train loss 1.9177, Train acc 65.48%, Test loss 1.1628, Test acc 69.87%
EPOCH: 149
Loss=1.758363962173462 Batch_id=390 Accuracy=64.93: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.1322, Accuracy: 7060/10000 (70.60%)

Epoch 149: Train loss 1.9459, Train acc 64.93%, Test loss 1.1322, Test acc 70.60%
EPOCH: 150
Loss=1.7556850910186768 Batch_id=390 Accuracy=66.11: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1800, Accuracy: 7027/10000 (70.27%)

Epoch 150: Train loss 1.8932, Train acc 66.11%, Test loss 1.1800, Test acc 70.27%
EPOCH: 151
Loss=1.7220866680145264 Batch_id=390 Accuracy=64.95: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.0936, Accuracy: 7183/10000 (71.83%)

Epoch 151: Train loss 1.9229, Train acc 64.95%, Test loss 1.0936, Test acc 71.83%
EPOCH: 152
Loss=1.513843059539795 Batch_id=390 Accuracy=66.61: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1009, Accuracy: 7185/10000 (71.85%)

Epoch 152: Train loss 1.8827, Train acc 66.61%, Test loss 1.1009, Test acc 71.85%
EPOCH: 153
Loss=1.6987946033477783 Batch_id=390 Accuracy=67.73: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1231, Accuracy: 7113/10000 (71.13%)

Epoch 153: Train loss 1.8590, Train acc 67.73%, Test loss 1.1231, Test acc 71.13%
EPOCH: 154
Loss=1.6237713098526 Batch_id=390 Accuracy=66.24: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.0646, Accuracy: 7251/10000 (72.51%)

Epoch 154: Train loss 1.9008, Train acc 66.24%, Test loss 1.0646, Test acc 72.51%
EPOCH: 155
Loss=2.4937915802001953 Batch_id=390 Accuracy=67.47: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.1022, Accuracy: 7157/10000 (71.57%)

Epoch 155: Train loss 1.8661, Train acc 67.47%, Test loss 1.1022, Test acc 71.57%
EPOCH: 156
Loss=1.9190421104431152 Batch_id=390 Accuracy=65.95: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1314, Accuracy: 7089/10000 (70.89%)

Epoch 156: Train loss 1.9127, Train acc 65.95%, Test loss 1.1314, Test acc 70.89%
EPOCH: 157
Loss=1.7601759433746338 Batch_id=390 Accuracy=67.41: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.0681, Accuracy: 7254/10000 (72.54%)

Epoch 157: Train loss 1.8583, Train acc 67.41%, Test loss 1.0681, Test acc 72.54%
EPOCH: 158
Loss=1.8168740272521973 Batch_id=390 Accuracy=68.73: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.0420, Accuracy: 7318/10000 (73.18%)

Epoch 158: Train loss 1.7881, Train acc 68.73%, Test loss 1.0420, Test acc 73.18%
EPOCH: 159
Loss=1.6684870719909668 Batch_id=390 Accuracy=69.20: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 1.0739, Accuracy: 7210/10000 (72.10%)

Epoch 159: Train loss 1.8119, Train acc 69.20%, Test loss 1.0739, Test acc 72.10%
EPOCH: 160
Loss=1.5614380836486816 Batch_id=390 Accuracy=68.51: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1263, Accuracy: 7155/10000 (71.55%)

Epoch 160: Train loss 1.8116, Train acc 68.51%, Test loss 1.1263, Test acc 71.55%
EPOCH: 161
Loss=3.3007521629333496 Batch_id=390 Accuracy=70.27: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.1194, Accuracy: 7162/10000 (71.62%)

Epoch 161: Train loss 1.7691, Train acc 70.27%, Test loss 1.1194, Test acc 71.62%
EPOCH: 162
Loss=2.3561058044433594 Batch_id=390 Accuracy=70.71: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.0241, Accuracy: 7376/10000 (73.76%)

Epoch 162: Train loss 1.7272, Train acc 70.71%, Test loss 1.0241, Test acc 73.76%
EPOCH: 163
Loss=2.7666311264038086 Batch_id=390 Accuracy=70.17: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.0771, Accuracy: 7245/10000 (72.45%)

Epoch 163: Train loss 1.7320, Train acc 70.17%, Test loss 1.0771, Test acc 72.45%
EPOCH: 164
Loss=1.71745765209198 Batch_id=390 Accuracy=71.22: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.0261, Accuracy: 7368/10000 (73.68%)

Epoch 164: Train loss 1.7215, Train acc 71.22%, Test loss 1.0261, Test acc 73.68%
EPOCH: 165
Loss=1.6093485355377197 Batch_id=390 Accuracy=72.06: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 1.0112, Accuracy: 7497/10000 (74.97%)

Epoch 165: Train loss 1.7005, Train acc 72.06%, Test loss 1.0112, Test acc 74.97%
EPOCH: 166
Loss=1.6470683813095093 Batch_id=390 Accuracy=72.04: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 1.0317, Accuracy: 7394/10000 (73.94%)

Epoch 166: Train loss 1.6961, Train acc 72.04%, Test loss 1.0317, Test acc 73.94%
EPOCH: 167
Loss=1.3662433624267578 Batch_id=390 Accuracy=71.30: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.9798, Accuracy: 7506/10000 (75.06%)

Epoch 167: Train loss 1.7267, Train acc 71.30%, Test loss 0.9798, Test acc 75.06%
EPOCH: 168
Loss=1.4515188932418823 Batch_id=390 Accuracy=74.39: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.9835, Accuracy: 7545/10000 (75.45%)

Epoch 168: Train loss 1.6377, Train acc 74.39%, Test loss 0.9835, Test acc 75.45%
EPOCH: 169
Loss=1.4754769802093506 Batch_id=390 Accuracy=74.49: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.9715, Accuracy: 7611/10000 (76.11%)

Epoch 169: Train loss 1.6316, Train acc 74.49%, Test loss 0.9715, Test acc 76.11%
EPOCH: 170
Loss=3.3532347679138184 Batch_id=390 Accuracy=72.32: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.9686, Accuracy: 7581/10000 (75.81%)

Epoch 170: Train loss 1.6840, Train acc 72.32%, Test loss 0.9686, Test acc 75.81%
EPOCH: 171
Loss=1.4586360454559326 Batch_id=390 Accuracy=75.13: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.9730, Accuracy: 7561/10000 (75.61%)

Epoch 171: Train loss 1.6012, Train acc 75.13%, Test loss 0.9730, Test acc 75.61%
EPOCH: 172
Loss=1.3998719453811646 Batch_id=390 Accuracy=75.31: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 0.9918, Accuracy: 7517/10000 (75.17%)

Epoch 172: Train loss 1.6005, Train acc 75.31%, Test loss 0.9918, Test acc 75.17%
EPOCH: 173
Loss=1.4590731859207153 Batch_id=390 Accuracy=75.53: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.9431, Accuracy: 7673/10000 (76.73%)

Epoch 173: Train loss 1.5793, Train acc 75.53%, Test loss 0.9431, Test acc 76.73%
EPOCH: 174
Loss=1.548583745956421 Batch_id=390 Accuracy=77.94: 100%|██████████| 391/391 [01:25<00:00,  4.60it/s]

Test set: Average loss: 0.9441, Accuracy: 7660/10000 (76.60%)

Epoch 174: Train loss 1.5470, Train acc 77.94%, Test loss 0.9441, Test acc 76.60%
EPOCH: 175
Loss=2.151564359664917 Batch_id=390 Accuracy=77.66: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.9197, Accuracy: 7711/10000 (77.11%)

Epoch 175: Train loss 1.5505, Train acc 77.66%, Test loss 0.9197, Test acc 77.11%
EPOCH: 176
Loss=1.448063611984253 Batch_id=390 Accuracy=77.56: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.9218, Accuracy: 7744/10000 (77.44%)

Epoch 176: Train loss 1.5474, Train acc 77.56%, Test loss 0.9218, Test acc 77.44%
EPOCH: 177
Loss=1.3978114128112793 Batch_id=390 Accuracy=76.60: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.9237, Accuracy: 7687/10000 (76.87%)

Epoch 177: Train loss 1.5522, Train acc 76.60%, Test loss 0.9237, Test acc 76.87%
EPOCH: 178
Loss=1.3634406328201294 Batch_id=390 Accuracy=77.82: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.9028, Accuracy: 7771/10000 (77.71%)

Epoch 178: Train loss 1.5225, Train acc 77.82%, Test loss 0.9028, Test acc 77.71%
EPOCH: 179
Loss=1.2002922296524048 Batch_id=390 Accuracy=78.67: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.8860, Accuracy: 7830/10000 (78.30%)

Epoch 179: Train loss 1.4788, Train acc 78.67%, Test loss 0.8860, Test acc 78.30%
EPOCH: 180
Loss=1.4850146770477295 Batch_id=390 Accuracy=78.97: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.9073, Accuracy: 7801/10000 (78.01%)

Epoch 180: Train loss 1.4734, Train acc 78.97%, Test loss 0.9073, Test acc 78.01%
EPOCH: 181
Loss=1.183557152748108 Batch_id=390 Accuracy=80.06: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.8756, Accuracy: 7907/10000 (79.07%)

Epoch 181: Train loss 1.4573, Train acc 80.06%, Test loss 0.8756, Test acc 79.07%
EPOCH: 182
Loss=1.2200562953948975 Batch_id=390 Accuracy=80.40: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8595, Accuracy: 7912/10000 (79.12%)

Epoch 182: Train loss 1.4343, Train acc 80.40%, Test loss 0.8595, Test acc 79.12%
EPOCH: 183
Loss=1.6840893030166626 Batch_id=390 Accuracy=80.75: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8683, Accuracy: 7906/10000 (79.06%)

Epoch 183: Train loss 1.4130, Train acc 80.75%, Test loss 0.8683, Test acc 79.06%
EPOCH: 184
Loss=1.205739140510559 Batch_id=390 Accuracy=81.30: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.8799, Accuracy: 7913/10000 (79.13%)

Epoch 184: Train loss 1.4009, Train acc 81.30%, Test loss 0.8799, Test acc 79.13%
EPOCH: 185
Loss=1.0160356760025024 Batch_id=390 Accuracy=81.42: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8476, Accuracy: 7916/10000 (79.16%)

Epoch 185: Train loss 1.3793, Train acc 81.42%, Test loss 0.8476, Test acc 79.16%
EPOCH: 186
Loss=1.3195819854736328 Batch_id=390 Accuracy=82.51: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8662, Accuracy: 7938/10000 (79.38%)

Epoch 186: Train loss 1.3484, Train acc 82.51%, Test loss 0.8662, Test acc 79.38%
EPOCH: 187
Loss=2.6117963790893555 Batch_id=390 Accuracy=83.81: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.8568, Accuracy: 7985/10000 (79.85%)

Epoch 187: Train loss 1.3387, Train acc 83.81%, Test loss 0.8568, Test acc 79.85%
EPOCH: 188
Loss=2.3913073539733887 Batch_id=390 Accuracy=83.97: 100%|██████████| 391/391 [01:25<00:00,  4.57it/s]

Test set: Average loss: 0.8406, Accuracy: 8017/10000 (80.17%)

Epoch 188: Train loss 1.3315, Train acc 83.97%, Test loss 0.8406, Test acc 80.17%
EPOCH: 189
Loss=1.1916797161102295 Batch_id=390 Accuracy=82.13: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8398, Accuracy: 8007/10000 (80.07%)

Epoch 189: Train loss 1.3483, Train acc 82.13%, Test loss 0.8398, Test acc 80.07%
EPOCH: 190
Loss=1.2814011573791504 Batch_id=390 Accuracy=83.58: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8232, Accuracy: 8060/10000 (80.60%)

Epoch 190: Train loss 1.3573, Train acc 83.58%, Test loss 0.8232, Test acc 80.60%
EPOCH: 191
Loss=2.7700181007385254 Batch_id=390 Accuracy=81.54: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.8513, Accuracy: 8050/10000 (80.50%)

Epoch 191: Train loss 1.3900, Train acc 81.54%, Test loss 0.8513, Test acc 80.50%
EPOCH: 192
Loss=1.210206389427185 Batch_id=390 Accuracy=84.26: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8290, Accuracy: 8071/10000 (80.71%)

Epoch 192: Train loss 1.3174, Train acc 84.26%, Test loss 0.8290, Test acc 80.71%
EPOCH: 193
Loss=1.0966168642044067 Batch_id=390 Accuracy=82.29: 100%|██████████| 391/391 [01:25<00:00,  4.60it/s]

Test set: Average loss: 0.8182, Accuracy: 8091/10000 (80.91%)

Epoch 193: Train loss 1.3910, Train acc 82.29%, Test loss 0.8182, Test acc 80.91%
EPOCH: 194
Loss=1.3065015077590942 Batch_id=390 Accuracy=82.85: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8202, Accuracy: 8088/10000 (80.88%)

Epoch 194: Train loss 1.3349, Train acc 82.85%, Test loss 0.8202, Test acc 80.88%
EPOCH: 195
Loss=1.1819236278533936 Batch_id=390 Accuracy=81.64: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8139, Accuracy: 8103/10000 (81.03%)

Epoch 195: Train loss 1.3495, Train acc 81.64%, Test loss 0.8139, Test acc 81.03%
EPOCH: 196
Loss=2.649639368057251 Batch_id=390 Accuracy=84.80: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8253, Accuracy: 8101/10000 (81.01%)

Epoch 196: Train loss 1.2965, Train acc 84.80%, Test loss 0.8253, Test acc 81.01%
EPOCH: 197
Loss=1.1383676528930664 Batch_id=390 Accuracy=82.36: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8143, Accuracy: 8099/10000 (80.99%)

Epoch 197: Train loss 1.3438, Train acc 82.36%, Test loss 0.8143, Test acc 80.99%
EPOCH: 198
Loss=1.116129994392395 Batch_id=390 Accuracy=84.26: 100%|██████████| 391/391 [01:25<00:00,  4.59it/s]

Test set: Average loss: 0.8256, Accuracy: 8085/10000 (80.85%)

Epoch 198: Train loss 1.3021, Train acc 84.26%, Test loss 0.8256, Test acc 80.85%
EPOCH: 199
Loss=1.1405147314071655 Batch_id=390 Accuracy=83.59: 100%|██████████| 391/391 [01:25<00:00,  4.58it/s]

Test set: Average loss: 0.8237, Accuracy: 8088/10000 (80.88%)

Epoch 199: Train loss 1.3414, Train acc 83.59%, Test loss 0.8237, Test acc 80.88%

```

---

## 📄 License

MIT License - Feel free to use and modify for your projects!
