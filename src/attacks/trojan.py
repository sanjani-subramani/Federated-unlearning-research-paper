"""Backdoor (trigger + target label) injection by one malicious client, and its persistence after unlearning.

NOTE: this is the conventional backdoor-persistence experiment requested for Phase 3. It is NOT the gradient-
cancellation attack of the Trojan-attack paper (see docs/ATTACK_SPECS.md, section C).
Images are normalised to [-1, 1]. The default trigger is a black/white checkerboard: a plain white patch is
invisible on white-background images such as FEMNIST.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from ..baselines import run_fedavg, run_retrain, run_federaser
from ..baselines.common import build_world, pooled_acc
from ..baselines.mimir import run_mimir
from ..baselines.mimir_unlearn import run_mimir_unlearn
from ..device import to_device
from .metrics import backdoor_success_rate


def checkerboard(channels, size, cell=2):
    i = torch.arange(size) // cell
    return (((i[:, None] + i[None, :]) % 2) * 2.0 - 1.0).expand(channels, size, size)


def add_trigger(image, trigger_pattern=None, trigger_location="bottom_right", size=6):
    """Return a copy of `image` ((C,H,W) or (N,C,H,W)) with a patch stamped in a corner."""
    x = image.clone()
    c, h, w = x.shape[-3:]
    pat = trigger_pattern if trigger_pattern is not None else checkerboard(c, size)
    ph, pw = pat.shape[-2:]
    r0, c0 = {"bottom_right": (h - ph, w - pw), "bottom_left": (h - ph, 0),
              "top_right": (0, w - pw), "top_left": (0, 0)}[trigger_location]
    x[..., r0:r0 + ph, c0:c0 + pw] = pat
    return x


def poison_dataset(dataset, target_label, poison_rate, seed=42, size=6):
    """New TensorDataset where `poison_rate` of the samples (chosen among non-target-class samples) carry the
    trigger and are relabelled to target_label. Returns (dataset, indices of poisoned samples)."""
    x, y = dataset.tensors[0].clone(), dataset.tensors[1].clone()
    cand = np.where(y.numpy() != target_label)[0]
    k = int(round(poison_rate * len(y)))
    idx = np.sort(np.random.RandomState(seed).choice(cand, min(k, len(cand)), replace=False))
    x[idx] = add_trigger(x[idx], size=size); y[idx] = target_label
    return TensorDataset(x, y), idx


def triggered_loader(clients, target_label, size=6, per_client=False):
    """Triggered copies of the clients' local test images whose true label is not the target."""
    def one(c):
        x, y = c.test_ds.tensors; m = y != target_label
        return DataLoader(TensorDataset(add_trigger(x[m], size=size), y[m]), batch_size=256)
    if per_client:
        return {c.id: one(c) for c in clients}
    xs, ys = [], []
    for c in clients:
        x, y = c.test_ds.tensors; m = y != target_label
        xs.append(add_trigger(x[m], size=size)); ys.append(y[m])
    return DataLoader(TensorDataset(torch.cat(xs), torch.cat(ys)), batch_size=256)


def _eval_plain(model, clients, target, size):
    model.eval()
    return pooled_acc(lambda x: model(x), clients), backdoor_success_rate(model, triggered_loader(clients, target, size), target)


def _eval_mimir(model, clients, target, size):
    model.eval(); tl = triggered_loader(clients, target, size, per_client=True)
    c = n = hit = m_ = 0
    with torch.no_grad():
        for cl in clients:
            for x, y in cl.test_loader:
                x, y = to_device(model, x, y)
                c += (model(x, cl.descriptor).argmax(1) == y).sum().item(); n += len(y)
            for x, _ in tl[cl.id]:
                hit += (model(x, cl.descriptor).argmax(1) == target).sum().item(); m_ += len(x)
    return c / n, hit / m_


def run_trojan_attack(config, malicious_id=0, poison_rate=0.1, target_label=0, trigger_size=6, include_mimir=True,
                      include_clean_reference=True):
    """Train with a poisoned client, then unlearn it with Retrain / FedEraser / Mimir and re-measure.
    All numbers are measured on the test splits of the RETAINED clients only (clean accuracy and backdoor
    success rate = share of triggered, non-target test images predicted as the target label)."""
    world = build_world(config)
    clients, gtest, info = world
    mal = [c for c in clients if c.id == malicious_id][0]
    mal.train_ds, poisoned_idx = poison_dataset(mal.train_ds, target_label, poison_rate, config.seed, trigger_size)
    mal.num_samples = len(mal.train_ds)
    retained = [c for c in clients if c.id != malicious_id]
    ev = lambda m: _eval_plain(m, retained, target_label, trigger_size)
    rows, extra = [], {"n_poisoned": int(len(poisoned_idx)), "malicious_train_size": mal.num_samples}

    fa = run_fedavg(config, world=world, name="trojan_fedavg", save=True)
    before = ev(fa["model"])
    rt = run_retrain(config, [malicious_id], world=world); a = ev(rt["model"])
    rows.append({"method": "Retrain", "clean_before": before[0], "asr_before": before[1], "clean_after": a[0], "asr_after": a[1]})
    fe = run_federaser(config, [malicious_id], fa); a = ev(fe["model"])
    rows.append({"method": "FedEraser", "clean_before": before[0], "asr_before": before[1], "clean_after": a[0], "asr_after": a[1]})
    if include_mimir:
        mi = run_mimir(config, world=world, name="trojan_mimir", save=False)
        mb = _eval_mimir(mi["model"], [c for c in mi["clients"] if c.id != malicious_id], target_label, trigger_size)
        mu = run_mimir_unlearn(mi, [malicious_id], unlearn_rounds=20, kd_rounds=5, batch=64, seed=config.seed)
        ma = _eval_mimir(mu["model"], mu["clients"], target_label, trigger_size)
        rows.append({"method": "Mimir", "clean_before": mb[0], "asr_before": mb[1], "clean_after": ma[0], "asr_after": ma[1]})
    if include_clean_reference:   # same pipeline without any poisoning: base rate of "triggered input -> target"
        cworld = build_world(config)
        cf = run_fedavg(config, world=cworld, name="trojan_clean_ref", save=False); extra["clean_reference_fedavg"] = dict(zip(("clean_acc", "asr"), _eval_plain(cf["model"], [c for c in cworld[0] if c.id != malicious_id], target_label, trigger_size)))
        if include_mimir:
            cm = run_mimir(config, world=cworld, name="trojan_clean_ref_mimir", save=False)
            extra["clean_reference_mimir"] = dict(zip(("clean_acc", "asr"), _eval_mimir(cm["model"], [c for c in cm["clients"] if c.id != malicious_id], target_label, trigger_size)))
    return {"rows": rows, "extra": extra, "config": config.as_dict(), "poison_rate": poison_rate,
            "target_label": target_label, "trigger_size": trigger_size, "malicious_id": malicious_id}
