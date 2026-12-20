"""Download FEMNIST (Hugging Face 'flwrlabs/femnist') into data/raw/hf_cache. Works on a fresh Colab VM.
Nothing is accepted or signed on your behalf; the dataset is public on the Hub (check its card for its terms)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from datasets import load_dataset
ds = load_dataset("flwrlabs/femnist", split="train", cache_dir="data/raw/hf_cache")
print("FEMNIST rows:", len(ds), "columns:", ds.column_names)
assert len(ds) > 100000, "unexpectedly small FEMNIST download"
print("FEMNIST OK")
