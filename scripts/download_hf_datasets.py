"""Download CIFAR-10 and Fashion-MNIST from their Hugging Face mirrors and cache them as data/cache/*.npz
(the format src/fl/data_loader.py reads). The original torchvision hosts are not used."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.fl.data_loader import _cached_split
for name in ("cifar10", "fmnist"):
    for split in ("train", "test"):
        x, y = _cached_split(name, split)
        print(f"{name}/{split}: x{tuple(x.shape)} y{tuple(y.shape)}")
print("HF datasets OK")
