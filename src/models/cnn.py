"""Backbone CNN: two 5x5 conv blocks (32, 64 channels) + FC-512 feature layer + linear head."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BackboneCNN(nn.Module):
    """theta = conv blocks + FC(512)+ReLU (feature extractor); phi = final linear head."""

    feat_dim = 512

    def __init__(self, in_channels: int, image_size: int, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=5, stride=1, padding=0)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=0)
        s = ((image_size - 4) // 2 - 4) // 2
        self.fc = nn.Linear(64 * s * s, self.feat_dim)
        self.head = nn.Linear(self.feat_dim, num_classes)
        self.in_channels, self.image_size, self.num_classes = in_channels, image_size, num_classes

    def features(self, x, return_acts: bool = False):
        x = x.to(self.conv1.weight.device)
        a1 = F.relu(self.conv1(x))
        a2 = F.relu(self.conv2(F.max_pool2d(a1, 2)))
        f = F.relu(self.fc(torch.flatten(F.max_pool2d(a2, 2), 1)))
        return (f, [a1, a2]) if return_acts else f

    def forward(self, x):
        return self.head(self.features(x))


class FemnistCNN(BackboneCNN):
    """FEMNIST: 28x28 grayscale, 62 classes."""

    def __init__(self, num_classes: int = 62):
        super().__init__(1, 28, num_classes)
