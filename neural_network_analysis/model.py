
import torch.nn as nn
import torch.nn.functional as F
from residual_block import ResidualBlock

# The model
class Net(nn.Module):
    # Initialize the ResNet model with block type, layer counts, and output classes
    def __init__(self, block, layers, num_classes=100):
        super(Net, self).__init__()
        # Set initial number of feature channels after first conv layer
        self.in_channels = 16

        # First convolutional layer: processes input image (3 channels)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        # Batch normalization to stabilize training
        self.bn1 = nn.BatchNorm2d(16)
        # ReLU activation for non-linearity
        self.relu = nn.ReLU()
        # Initial max-pooling layer to reduce spatial size
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Build series of residual layers stacking blocks
        self.layer1 = self._make_layer(block, 16, layers[0])
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)
        #self.layer4 = self._make_layer(block, 128, layers[3], stride=2)

        # Global Average Pooling shrinks feature maps to 1x1 per channel
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # Final linear layer: transforms pooled features to output logits
        self.fc = nn.Linear(64, num_classes)
        self.dropout_fc = nn.Dropout(0.4)

    # Helper function to stack blocks into a layer
    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        # Downsample input if changing feature channels or spatial size
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        layers = []
        # First block may need downsampling
        layers.append(ResidualBlock(self.in_channels, out_channels, stride, downsample))
        # Update in_channels for next blocks
        self.in_channels = out_channels
        # Add remaining blocks (same size)
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        # Pack blocks into a sequential container
        return nn.Sequential(*layers)

    # Defines how data passes through the network (forward pass)
    def forward(self, x):
        x = self.conv1(x)         # First convolution
        x = self.bn1(x)           # Batch normalization
        x = self.relu(x)          # ReLU activation
        x = self.maxpool(x)       # Downsample spatial size

        x = self.layer1(x)        # First residual layer
        x = self.layer2(x)        # Second residual layer
        x = self.layer3(x)        # Third residual layer
        #x = self.layer4(x)        # Fourth residual layer

        x = self.avgpool(x)       # Global Average Pooling
        x = x.view(x.size(0), -1)
        x = self.dropout_fc(x)
        x = self.fc(x)            # Final linear (classification) layer

        return x