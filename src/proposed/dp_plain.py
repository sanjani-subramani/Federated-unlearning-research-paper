"""Ablation (d): DP-only unlearning on a plain FedAvg model (no Mimir personalization / descriptors).

Calibrated replay as in the FedEraser baseline, but every retained client's calibrated update is clipped to
norm C and the averaged step gets Gaussian noise N(0, (sigma C / n)^2) (client-level DP over the replay steps,
sampling rate 1, tracked with the same RDP accountant). Own implementation; no code from FedEraser.
"""
import copy, time
import numpy as np
import torch
from ..fl import Server, apply_model_diff
from .rdp_accountant import RDPAccountant, calibrate_noise_multiplier
from .update_log import flat


def dp_federaser(config, forget_client_ids, stored, epsilon, delta=1e-5, clip_norm=1.0, calib_epochs=None, seed=42):
    t0 = time.time(); forget = set(forget_client_ids); torch.manual_seed(seed)
    clients = [c for c in stored["clients"] if c.id not in forget]; by_id = {c.id: c for c in clients}
    calib_epochs = calib_epochs or max(1, config.local_epochs // 2)
    rounds = [r for r in stored["updates"] if any(i not in forget for i in r["selected"])]
    sigma = calibrate_noise_multiplier(epsilon, delta, len(rounds)); acct = RDPAccountant()
    model = copy.deepcopy(stored["model"]); model.load_state_dict(stored["init_state"])
    for t, rec in enumerate(stored["updates"]):
        ids = [i for i in rec["selected"] if i not in forget]
        if not ids: continue
        if acct.exhausted(epsilon, delta, sigma): break
        new = [by_id[i].local_train(model, calib_epochs, config.lr, config.batch_size, seed=config.seed + 5000 + 1000 * t + i) for i in ids]
        old = [rec["updates"][i] for i in ids]
        steps = []
        for n_, o_ in zip(new, old):
            d = n_[0]; step = {}
            for k in d:                                     # new direction, old per-layer magnitude (as in the baseline)
                step[k] = d[k] * (o_[k].norm() / (d[k].norm() + 1e-12))
            f = flat(step); step = {k: v * min(1.0, clip_norm / float(f.norm() + 1e-12)) for k, v in step.items()}
            steps.append(step)
        avg = {k: sum(s[k] for s in steps) / len(steps) + sigma * clip_norm / len(steps) * torch.randn_like(steps[0][k]) for k in steps[0]}
        model.load_state_dict(apply_model_diff(model, avg)); acct.step(sigma, 1.0)
    eps, _ = acct.get_epsilon(delta)
    return {"model": model, "epsilon_spent": eps, "epsilon_target": epsilon, "delta": delta, "noise_multiplier": sigma,
            "runtime_s": time.time() - t0, "clients": clients}
