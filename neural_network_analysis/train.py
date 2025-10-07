from __future__ import print_function
from torchvision import datasets, transforms, utils
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import albumentations as A
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from residual_block import ResidualBlock
from model import Net

# Train Phase transformations

train_transforms = A.Compose([
  A.HorizontalFlip(p=0.5),
  A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.2, rotate_limit=25, p=0.5),
        A.CoarseDropout(
                    max_holes=1,           # Drop only one large region
                    max_height=16,         # Max size for a CIFAR image (32x32)
                    max_width=16,          # Max size for a CIFAR image (32x32)
                    min_height=16,          # Min size
                    min_width=16,           # Min size
                    # Use CIFAR-100 mean as fill value (scaled to [0,255])
                    fill_value=tuple([int(x * 255) for x in [0.5071, 0.4867, 0.4408]]),
                    p=0.3                  # 30% chance of applying
            ),
        A.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)), # CIFAR-100 mean/std
  ToTensorV2(),
])

def transform_wrapper(pil_img):
    """
    Wraps the Albumentations pipeline for torchvision datasets.
    
    1. Converts PIL Image -> NumPy Array (Albumentations input format).
    2. Runs the Albumentations pipeline (using the 'image=' named argument).
    3. Returns the augmented PyTorch Tensor.
    """
    # Convert PIL Image to NumPy array (H x W x C)
    image_np = np.array(pil_img)
    
    # Run the Albumentations pipeline, passing the image as a named argument
    augmented = train_transforms(image=image_np)
    
    # Return the PyTorch Tensor
    return augmented['image']

# Test Phase transformations
test_transforms = transforms.Compose([
  transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])

# Dataset and Creating Train/Test Split
# Use CIFAR-100 dataset (fine labels) instead of CIFAR-10
train = datasets.CIFAR100('./data', train=True, download=True, transform=transform_wrapper)
test = datasets.CIFAR100('./data', train=False, download=True, transform=test_transforms)

# Dataloader Arguments & Test/Train Dataloaders
SEED = 1

# CUDA?
cuda = torch.cuda.is_available()
print("CUDA Available?", cuda)

# For reproducibility
torch.manual_seed(SEED)

if cuda:
    torch.cuda.manual_seed(SEED)

# dataloader arguments - something you'll fetch these from cmdprmt
dataloader_args = dict(shuffle=True, batch_size=128, num_workers=4, pin_memory=True) if cuda else dict(shuffle=True, batch_size=64)

# train dataloader
train_loader = torch.utils.data.DataLoader(train, **dataloader_args)

# test dataloader
test_loader = torch.utils.data.DataLoader(test, **dataloader_args)

# # We'd need to convert it into Numpy! Remember above we have converted it into tensors already
# train_data = train.train_data
# train_data = train.transform(train_data.numpy())

# print('[Train]')
# print(' - Numpy Shape:', train.train_data.cpu().numpy().shape)
# print(' - Tensor Shape:', train.train_data.size())
# print(' - min:', torch.min(train_data))
# print(' - max:', torch.max(train_data))
# print(' - mean:', torch.mean(train_data))
# print(' - std:', torch.std(train_data))
# print(' - var:', torch.var(train_data))

dataiter = iter(train_loader)
images, labels = next(dataiter)

print(images.shape)
print(labels.shape)

# Let's visualize some of the images

# Function to show an image
def imshow(img):
    img = img / 2 + 0.5     # Un-normalize the image from [-1, 1] to [0, 1]
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()
# Define class names for CIFAR-100 (use fine_label names from the dataset)
# torchvision's CIFAR100 stores class names in the dataset's 'classes' attribute
classes = train.classes if hasattr(train, 'classes') else []

# Show images from the batch
print(' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))
imshow(utils.make_grid(images[:4]))

from torchsummary import summary
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print(device)

def ResNet44_44(num_classes=100):
    return Net(ResidualBlock, [7, 7, 7], num_classes=num_classes)   # depth = 44

# Create model once and ensure num_classes=100
model = ResNet44_44(num_classes=100).to(device)
summary(model, input_size=(3, 32, 32))

# Training and Testing
from tqdm import tqdm

train_losses = []
test_losses = []
train_acc = []
test_acc = []

def train(model, device, train_loader, optimizer, epoch, scheduler=None):
  model.train()
  pbar = tqdm(train_loader)
  correct = 0
  processed = 0
  for batch_idx, (data, target) in enumerate(pbar):
    # get samples
    data, target = data.to(device), target.to(device)

    # Init
    optimizer.zero_grad()
    # In PyTorch, we need to set the gradients to zero before starting to do backpropragation because PyTorch accumulates the gradients on subsequent backward passes.
    # Because of this, when you start your training loop, ideally you should zero out the gradients so that you do the parameter update correctly.

    # Predict
    y_pred = model(data)

    # Calculate loss (CrossEntropyLoss accepts raw logits)
    loss = F.cross_entropy(y_pred, target)
    train_losses.append(loss.item())

    # Backpropagation
    loss.backward()
    optimizer.step()
    # Step the scheduler per batch if provided (OneCycleLR steps every batch)
    if scheduler is not None:
        scheduler.step()
    # Update pbar-tqdm

    pred = y_pred.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
    correct += pred.eq(target.view_as(pred)).sum().item()
    processed += len(data)

    pbar.set_description(desc= f'Loss={loss.item()} Batch_id={batch_idx} Accuracy={100*correct/processed:0.2f}')
    train_acc.append(100*correct/processed)

def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

    test_acc.append(100. * correct / len(test_loader.dataset))

# Train and test model
#from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import OneCycleLR

#optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
EPOCHS = 60

# Create OneCycleLR scheduler once (it expects to be stepped every batch)
scheduler = OneCycleLR(
    optimizer,
    max_lr=0.01,
    epochs=EPOCHS,
    steps_per_epoch=len(train_loader),
    pct_start=0.3,
    div_factor=25,
    final_div_factor=10000.0
)

for epoch in range(EPOCHS):
    print("EPOCH:", epoch)
    train(model, device, train_loader, optimizer, epoch, scheduler=scheduler)
    test(model, device, test_loader)

t = [t_items.item() for t_items in train_losses]

import matplotlib.pyplot as plt
fig, axs = plt.subplots(2,2,figsize=(15,10))
axs[0, 0].plot(t)
axs[0, 0].set_title("Training Loss")
axs[1, 0].plot(train_acc)
axs[1, 0].set_title("Training Accuracy")
axs[0, 1].plot(test_losses)
axs[0, 1].set_title("Test Loss")
axs[1, 1].plot(test_acc)
axs[1, 1].set_title("Test Accuracy")