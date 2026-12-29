import copy, os
import numpy as np
import torch
from ..fl import Client, load_federated_data, seed_everything
from ..models import get_model
from ..device import get_device


def build_world(cfg, exclude=()):
    """Load data, build all Client objects (ids = position in the saved split) and drop `exclude` ids."""
    out = load_federated_data(cfg.dataset, cfg.num_clients, cfg.alpha, cfg.seed, cfg.batch_size)
    if out is None:
        raise RuntimeError(f"dataset {cfg.dataset} is not available")
    loaders, gtest, info = out
    clients = [Client(i, tr, te) for i, (tr, te) in enumerate(loaders) if i not in set(exclude)]
    return clients, gtest, info


def init_model(cfg, info):
    seed_everything(cfg.seed)
    return get_model(cfg.dataset, info["num_classes"]).to(get_device())   # initialised on CPU (same weights), then moved


def client_correct(forward, client):
    """(num correct, num samples) of `forward(x)` on one client's local test set."""
    c = n = 0
    with torch.no_grad():
        for x, y in client.test_loader:
            out = forward(x)
            c += (out.argmax(1) == y.to(out.device)).sum().item(); n += len(y)
    return c, n


def pooled_acc(forward, clients):
    cs = [client_correct(forward, c) for c in clients]
    n = sum(b for _, b in cs)
    return sum(a for a, _ in cs) / n if n else float("nan")


def split_accuracy(forward_for, all_clients, forget_ids, global_forward=None, gtest=None):
    """forward_for(client) -> callable x->logits. Returns remaining / forgotten pooled accuracy."""
    rem = [c for c in all_clients if c.id not in set(forget_ids)]
    fgt = [c for c in all_clients if c.id in set(forget_ids)]
    def pooled(cl):
        cs = [client_correct(forward_for(c), c) for c in cl]; n = sum(b for _, b in cs)
        return sum(a for a, _ in cs) / n if n else float("nan")
    return {"acc_remaining": pooled(rem), "acc_forgotten": pooled(fgt)}


def ckpt_path(cfg, name):
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    return os.path.join(cfg.checkpoint_dir, f"{name}_{cfg.dataset}{cfg.tag}.pt")
