"""CIFAR-10 / Fashion-MNIST models.

The Mimir paper uses the same small CNN backbone for every dataset (a ResNet is only named as an
example), so following the paper this module returns that CNN with the dataset's input geometry.
No ResNet is implemented here.
"""
from .cnn import BackboneCNN


def cifar10_model(num_classes: int = 10) -> BackboneCNN:
    return BackboneCNN(3, 32, num_classes)


def fmnist_model(num_classes: int = 10) -> BackboneCNN:
    return BackboneCNN(1, 28, num_classes)
