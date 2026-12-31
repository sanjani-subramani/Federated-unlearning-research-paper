"""Unlearning-as-attack: poison hidden by camouflage, unmasked when the camouflage is unlearned.

The threat follows the idea of the Trojan attack on machine unlearning (adversarial data plus anti-adversarial
data, then a request to delete the latter) in a simpler form: no gradient matching. The poison is triggered images
relabelled to the target class; the camouflage is the SAME triggered images with their true labels, so the two
pull the model in opposite directions while both are present. The request is sample-level: the client asks for
the camouflage samples to be forgotten and stays in the federation. Removing the whole client would remove the
poison too, so it cannot unmask anything.
"""
import numpy as np
import torch
from torch.utils.data import TensorDataset
from .trojan import add_trigger


def camouflage_dataset(dataset, ratio, mode, target_label=0, seed=42, size=6):
    """Return (training data with camouflage, data left after the camouflage is removed, n_poison, n_camouflage).

    mode "append": half of the samples are poisoned (as in the plain backdoor) and `ratio` camouflage copies of each
    poisoned image are added, so the client's data grows.
    mode "same_size": the data keeps its original size n: k = n // (2 + ratio) samples are poisoned, ratio*k other
    samples are replaced by camouflage copies, and the rest stay clean.
    """
    x, y = dataset.tensors[0].clone(), dataset.tensors[1].clone()
    n = len(y); cand = np.where(y.numpy() != target_label)[0]
    rng = np.random.RandomState(seed)
    k = int(round(0.5 * n)) if mode == "append" else n // (2 + ratio)
    pidx = np.sort(rng.choice(cand, min(k, len(cand)), replace=False)); k = len(pidx)
    cx = add_trigger(x[pidx], size=size).repeat(ratio, 1, 1, 1); cy = y[pidx].repeat(ratio)
    px, py = x.clone(), y.clone()
    px[pidx] = add_trigger(px[pidx], size=size); py[pidx] = target_label
    if mode == "same_size":
        rest = np.setdiff1d(np.arange(n), pidx)
        keep = np.ones(n, dtype=bool); keep[rng.choice(rest, len(cy), replace=False)] = False
        px, py = px[torch.from_numpy(keep)], py[torch.from_numpy(keep)]
    elif mode != "append":
        raise ValueError(mode)
    with_camo = TensorDataset(torch.cat([px, cx]), torch.cat([py, cy]))
    return with_camo, TensorDataset(px, py), k, len(cy)
