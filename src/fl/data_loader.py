"""Per-client data for FEMNIST (natural writers), CIFAR-10 / Fashion-MNIST (Dirichlet) and Fed-Heart-Disease.

Every client's samples are split 80/20 into local train/test with a fixed seed; the indices are saved
under data/splits/. Images are held in memory as normalised float tensors in [-1, 1].
"""
import json, os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

SPLIT_DIR = "data/splits"
CACHE_DIR = "data/cache"
HF_CACHE = "data/raw/hf_cache"
HF_REPOS = {"cifar10": ("uoft-cs/cifar10", "img"), "fmnist": ("zalando-datasets/fashion_mnist", "image")}
INFO = {"femnist": (1, 28, 62), "cifar10": (3, 32, 10), "fmnist": (1, 28, 10)}


def _norm(x_uint8):
    x = torch.from_numpy(x_uint8).float() / 255.0
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    return (x - 0.5) / 0.5


def _local_split(n, seed, cid, frac=0.8):
    perm = np.random.RandomState(seed * 1000 + cid).permutation(n)
    k = int(round(frac * n))
    return np.sort(perm[:k]), np.sort(perm[k:])


def _images(hf_ds, col):
    return np.stack([np.array(im) for im in hf_ds[col]])


def _cached_split(name, split, seed=None):
    """Decode a whole HF split once and cache it as .npz."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = f"{CACHE_DIR}/{name}_{split}.npz"
    if not os.path.exists(path):
        from datasets import load_dataset
        repo, col = HF_REPOS[name]
        ds = load_dataset(repo, split=split, cache_dir=HF_CACHE)
        np.savez(path, x=_images(ds, col), y=np.array(ds["label"]))
    z = np.load(path)
    return z["x"], z["y"]


def _save_local_split(path, d):
    os.makedirs(SPLIT_DIR, exist_ok=True)
    json.dump(d, open(path, "w"))


def load_femnist(num_clients, seed):
    from datasets import load_dataset
    meta = json.load(open(f"{SPLIT_DIR}/femnist_clients.json"))
    writers = meta["writer_ids"][:num_clients]
    ds = load_dataset("flwrlabs/femnist", split="train", cache_dir=HF_CACHE)
    split_path = f"{SPLIT_DIR}/femnist_local_split_seed{seed}.json"
    if os.path.exists(split_path):
        local = json.load(open(split_path))
    else:  # indices into each writer's row list, for all 100 writers
        local = {}
        for cid, w in enumerate(meta["writer_ids"]):
            tr, te = _local_split(len(meta["row_indices"][str(w)]), seed, cid)
            local[str(w)] = {"train": tr.tolist(), "test": te.tolist()}
        _save_local_split(split_path, local)
    clients = []
    for w in writers:
        rows = np.array(meta["row_indices"][str(w)])
        sub = ds.select(rows.tolist())
        x, y = _norm(_images(sub, "image")), torch.tensor(sub["character"])
        tr, te = np.array(local[str(w)]["train"]), np.array(local[str(w)]["test"])
        clients.append((TensorDataset(x[tr], y[tr]), TensorDataset(x[te], y[te])))
    gx = torch.cat([c[1].tensors[0] for c in clients]); gy = torch.cat([c[1].tensors[1] for c in clients])
    return clients, TensorDataset(gx, gy)


def load_dirichlet(name, alpha, num_clients, seed):
    sp = json.load(open(f"{SPLIT_DIR}/{name}_dirichlet_alpha{alpha}.json"))["client_indices"]
    assert num_clients <= len(sp)
    x, y = _cached_split(name, "train")
    xt, yt = _cached_split(name, "test")
    split_path = f"{SPLIT_DIR}/{name}_alpha{alpha}_local_split_seed{seed}.json"
    if os.path.exists(split_path):
        local = json.load(open(split_path))
    else:
        local = {}
        for cid, idx in enumerate(sp):
            tr, te = _local_split(len(idx), seed, cid)
            local[str(cid)] = {"train": tr.tolist(), "test": te.tolist()}
        _save_local_split(split_path, local)
    clients = []
    for cid in range(num_clients):
        idx = np.array(sp[cid])
        tr, te = idx[local[str(cid)]["train"]], idx[local[str(cid)]["test"]]
        clients.append((TensorDataset(_norm(x[tr]), torch.tensor(y[tr])), TensorDataset(_norm(x[te]), torch.tensor(y[te]))))
    return clients, TensorDataset(_norm(xt), torch.tensor(yt))


def load_heart(seed):
    """Fed-Heart-Disease through FLamby. Returns None (with a warning) if the data is not downloaded."""
    try:
        from flamby.datasets.fed_heart_disease import FedHeartDisease
        clients, gx, gy = [], [], []
        for c in range(4):
            tr, te = FedHeartDisease(center=c, train=True), FedHeartDisease(center=c, train=False)
            f = lambda d: TensorDataset(*[torch.stack(t) for t in zip(*[(d[i][0], d[i][1].long().view(())) for i in range(len(d))])])
            clients.append((f(tr), f(te)))
        gx = torch.cat([c[1].tensors[0] for c in clients]); gy = torch.cat([c[1].tensors[1] for c in clients])
        return clients, TensorDataset(gx, gy)
    except Exception as e:  # not downloaded / license not accepted / import problem
        print(f"WARNING: Fed-Heart-Disease unavailable ({type(e).__name__}: {str(e)[:120]}). Skipping.")
        return None


def load_federated_data(dataset, num_clients=5, alpha=None, seed=42, batch_size=32):
    """Returns (list of (train_loader, test_loader), global_test_loader, info) or None if unavailable."""
    d = dataset.lower()
    if d == "femnist":
        out = load_femnist(num_clients, seed)
    elif d in ("cifar10", "fmnist"):
        out = load_dirichlet(d, 0.1 if alpha is None else alpha, num_clients, seed)
    elif d in ("heart", "fed_heart_disease"):
        out = load_heart(seed)
    else:
        raise ValueError(dataset)
    if out is None:
        return None
    clients, gtest = out
    mk = lambda ds, sh: DataLoader(ds, batch_size=batch_size, shuffle=sh)
    loaders = [(mk(a, True), mk(b, False)) for a, b in clients]
    info = {"num_clients": len(clients), "num_classes": INFO[d][2] if d in INFO else 2,
            "train_sizes": [len(a) for a, _ in clients], "test_sizes": [len(b) for _, b in clients]}
    return loaders, DataLoader(gtest, batch_size=256, shuffle=False), info
