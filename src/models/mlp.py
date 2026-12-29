"""Small MLP for Fed-Heart-Disease tabular data (13 features, binary label)."""
import torch.nn as nn


class HeartMLP(nn.Module):
    feat_dim = 32

    def __init__(self, in_features: int = 13, num_classes: int = 2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, self.feat_dim), nn.ReLU())
        self.head = nn.Linear(self.feat_dim, num_classes)

    def features(self, x, return_acts: bool = False):
        f = self.body(x.to(self.body[0].weight.device))
        return (f, []) if return_acts else f

    def forward(self, x):
        return self.head(self.features(x))
