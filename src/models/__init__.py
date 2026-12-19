from .cnn import BackboneCNN, FemnistCNN
from .resnet import cifar10_model, fmnist_model
from .mlp import HeartMLP
from .generator import Generator
from .prompt import PromptGenerator, PromptedModel, new_descriptor, refine_features

DATASET_INFO = {  # in_channels, image_size, num_classes
    "femnist": (1, 28, 62), "cifar10": (3, 32, 10), "fmnist": (1, 28, 10)}


def get_model(dataset_name: str, num_classes: int = None):
    """Return the plain classifier (backbone + head) for a dataset."""
    n = dataset_name.lower()
    if n == "femnist":
        return FemnistCNN(num_classes or 62)
    if n == "cifar10":
        return cifar10_model(num_classes or 10)
    if n in ("fmnist", "fashion_mnist"):
        return fmnist_model(num_classes or 10)
    if n in ("heart", "fed_heart_disease"):
        return HeartMLP(13, num_classes or 2)
    raise ValueError(f"unknown dataset {dataset_name}")
