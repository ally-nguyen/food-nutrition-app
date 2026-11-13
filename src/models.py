# models.py
# The three models we compare:
#   1. SimpleCNN       - a small model we build and train from scratch
#   2. get_mobilenet() - MobileNetV3, already trained on ImageNet (1.2M photos)
#   3. get_efficientnet() - EfficientNet-B0, also already trained on ImageNet

import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """
    Our baseline: 3 convolution layers, trained from scratch on 128x128 images.
    Each conv layer looks for patterns (edges -> textures -> shapes), and each
    MaxPool halves the image size.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.layers = nn.Sequential(
            # input: 3 color channels, 128x128
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 128x128 -> 64x64

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 64x64 -> 32x32

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 32x32 -> 16x16

            nn.Flatten(),                        # 64 x 16 x 16 = 16,384 numbers
            nn.Dropout(0.3),                     # randomly ignore 30% to reduce overfitting
            nn.Linear(64 * 16 * 16, num_classes) # one score per food
        )

    def forward(self, x):
        return self.layers(x)


def freeze(model):
    """Freeze every layer so its weights do NOT change during training."""
    for param in model.parameters():
        param.requires_grad = False


def get_mobilenet(num_classes=10):
    """MobileNetV3 with its learned layers frozen and a new last layer for our foods."""
    model = models.mobilenet_v3_large(weights="DEFAULT")   # downloads pretrained weights (~20 MB)
    freeze(model)
    # The original last layer predicts 1,000 ImageNet classes.
    # Replace it with a new layer that predicts our 10 foods.
    # (New layers are trainable by default.)
    model.classifier[3] = nn.Linear(1280, num_classes)
    return model


def get_efficientnet(num_classes=10):
    """EfficientNet-B0 with its learned layers frozen and a new last layer for our foods."""
    model = models.efficientnet_b0(weights="DEFAULT")
    freeze(model)
    model.classifier[1] = nn.Linear(1280, num_classes)
    return model


def count_trainable(model):
    """How many numbers (weights) the model will actually learn."""
    total = 0
    for param in model.parameters():
        if param.requires_grad:
            total += param.numel()
    return total