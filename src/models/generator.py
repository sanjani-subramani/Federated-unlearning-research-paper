"""Pseudo-sample generator DG for data-free unlearning (noise -> image).

Layers follow the paper's description (linear, reshape, batch-norm, up-sampling, conv, batch-norm,
LeakyReLU). Widths, noise size and the tanh output are my choices (not given in the paper).
"""
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, out_channels: int, image_size: int, z_dim: int = 100, width: int = 64):
        super().__init__()
        assert image_size % 4 == 0
        self.z_dim, self.init = z_dim, image_size // 4
        self.fc = nn.Linear(z_dim, width * 2 * self.init ** 2)
        self.net = nn.Sequential(
            nn.BatchNorm2d(width * 2), nn.Upsample(scale_factor=2),
            nn.Conv2d(width * 2, width * 2, 3, padding=1), nn.BatchNorm2d(width * 2), nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(width * 2, width, 3, padding=1), nn.BatchNorm2d(width), nn.LeakyReLU(0.2),
            nn.Conv2d(width, out_channels, 3, padding=1), nn.Tanh())
        self.width = width

    def forward(self, z):
        z = z.to(self.fc.weight.device)
        h = self.fc(z).view(z.size(0), self.width * 2, self.init, self.init)
        return self.net(h)
