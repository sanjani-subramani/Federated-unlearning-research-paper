"""DP-certified FedEraser: the base unlearner of the proposed method (also ablation (d), "DP only").

Calibrated replay as in src/baselines/federaser.py. Every retained client's step (new direction, old per-layer
magnitude) and every extra-round update is clipped to norm C; the uniform mean of the n clipped steps gets
Gaussian noise N(0, (sigma C / n)^2). Each noisy mean is one Gaussian mechanism at sampling rate 1, tracked by
the RDP accountant. Own implementation; no code from FedEraser.

SCOPE: the (epsilon, delta) statement is client-level DP for the RETAINED clients' contributions to the replay.
The forgotten client takes no part in the replay, so this is NOT a certificate about the forgotten client's data.
"""
import copy, time
import torch
from ..fl import apply_model_diff
from .rdp_accountant import RDPAccountant, calibrate_noise_multiplier
from .update_log import flat


def dp_federaser(config, forget_client_ids, stored, epsilon, delta=1e-5, clip_norm=1.0, calib_epochs=None, seed=42,
                 noise_multiplier=None, add_noise=True, extra_rounds=1):
    """`stored` is the dict returned by run_fedavg. `noise_multiplier` overrides the calibration from epsilon."""
    t0 = time.time(); forget = set(forget_client_ids); torch.manual_seed(seed)
    clients = [c for c in stored["clients"] if c.id not in forget]; by_id = {c.id: c for c in clients}
    calib_epochs = calib_epochs or max(1, config.local_epochs // 2)
    replay = [(t, r) for t, r in enumerate(stored["updates"]) if any(i not in forget for i in r["selected"])]
    planned = len(replay) + extra_rounds
    sigma = noise_multiplier if noise_multiplier is not None else calibrate_noise_multiplier(epsilon, delta, planned, lo=1e-3)
    acct = RDPAccountant()
    model = copy.deepcopy(stored["model"]); model.load_state_dict(stored["init_state"])
    exhausted = lambda: add_noise and noise_multiplier is None and acct.exhausted(epsilon, delta, sigma)

    def noisy_mean(steps):
        clipped = []
        for s in steps:
            sc = min(1.0, clip_norm / float(flat(s).norm() + 1e-12))
            clipped.append({k: v * sc for k, v in s.items()})
        n = len(clipped)
        avg = {k: sum(s[k] for s in clipped) / n for k in clipped[0]}
        if add_noise:
            avg = {k: v + sigma * clip_norm / n * torch.randn_like(v) for k, v in avg.items()}
            acct.step(sigma, 1.0)
        return avg

    taken = 0
    for t, rec in replay:
        if exhausted(): break
        ids = [i for i in rec["selected"] if i not in forget]
        steps = []
        for i in ids:
            d = by_id[i].local_train(model, calib_epochs, config.lr, config.batch_size, seed=config.seed + 5000 + 1000 * t + i)[0]
            old = rec["updates"][i]
            steps.append({k: d[k] * (old[k].norm() / (d[k].norm() + 1e-12)) for k in d})
        model.load_state_dict(apply_model_diff(model, noisy_mean(steps))); taken += 1
    for e in range(extra_rounds):
        if exhausted(): break
        steps = [c.local_train(model, config.local_epochs, config.lr, config.batch_size, seed=config.seed + 1000 * (10_000 + e) + c.id)[0]
                 for c in clients]
        model.load_state_dict(apply_model_diff(model, noisy_mean(steps))); taken += 1
    eps = acct.get_epsilon(delta)[0] if add_noise else None
    model.eval()
    return {"model": model, "clients": clients, "forgotten": [c for c in stored["clients"] if c.id in forget],
            "epsilon_spent": eps, "epsilon_target": None if noise_multiplier is not None else epsilon, "delta": delta,
            "noise_multiplier": sigma if add_noise else 0.0, "clip_norm": clip_norm, "add_noise": add_noise,
            "steps_taken": taken, "steps_planned": planned, "budget_exhausted": taken < planned,
            "runtime_s": time.time() - t0}
