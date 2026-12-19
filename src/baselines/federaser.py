"""FedEraser-style unlearning (own implementation from the paper's idea; no code copied).

1. Naive reconstruction: replay the stored rounds, averaging only the retained clients' stored updates.
2. Calibration: replay again, but at each stored round the retained clients do a short fresh local
   training from the *new* model; the stored old update only supplies the per-layer step length
   (new direction, old magnitude).
3. Optional extra plain FedAvg rounds over the retained clients.
"""
import copy
import numpy as np
import torch
from ..fl import Server, apply_model_diff
from .common import ckpt_path


def _wavg(diffs, weights):
    w = np.array(weights, dtype=np.float64); w = w / w.sum()
    return {k: sum(float(wi) * d[k] for wi, d in zip(w, diffs)) for k in diffs[0]}


def run_federaser(config, forget_client_ids, stored, calib_epochs=None, extra_rounds=1):
    """`stored` is the dict returned by run_fedavg (needs updates, init_state, clients, global_test, model)."""
    forget = set(forget_client_ids)
    clients = [c for c in stored["clients"] if c.id not in forget]
    by_id = {c.id: c for c in clients}
    calib_epochs = calib_epochs or max(1, config.local_epochs // 2)
    # (1) naive reconstruction from stored retained updates
    naive = copy.deepcopy(stored["model"]); naive.load_state_dict(stored["init_state"])
    for rec in stored["updates"]:
        ids = [i for i in rec["selected"] if i not in forget]
        if ids:
            naive.load_state_dict(apply_model_diff(naive, _wavg([rec["updates"][i] for i in ids], [rec["weights"][i] for i in ids])))
    srv = Server(copy.deepcopy(naive), clients, stored["global_test"], config.frac_selected, calib_epochs, config.lr, config.batch_size, config.seed)
    naive_acc = srv.global_eval()[0]
    # (2) calibrated replay
    model = copy.deepcopy(stored["model"]); model.load_state_dict(stored["init_state"])
    history = []
    for t, rec in enumerate(stored["updates"]):
        ids = [i for i in rec["selected"] if i not in forget]
        if not ids:
            continue
        new = [by_id[i].local_train(model, calib_epochs, config.lr, config.batch_size, seed=config.seed + 5000 + 1000 * t + i) for i in ids]
        w = [n[2] for n in new]
        new_avg = _wavg([n[0] for n in new], w)
        old_avg = _wavg([rec["updates"][i] for i in ids], w)
        step = {}
        for k in new_avg:
            nn_, no_ = new_avg[k].norm(), old_avg[k].norm()
            step[k] = new_avg[k] * (no_ / (nn_ + 1e-12))     # new direction, old per-layer magnitude
        model.load_state_dict(apply_model_diff(model, step))
        srv.model = model
        acc, loss = srv.global_eval()
        history.append({"round": t, "global_acc": acc, "global_loss": loss})
        print(f"[federaser] calibrated round {t+1}/{len(stored['updates'])} global_acc={acc:.4f}")
    # (3) extra plain FedAvg rounds with retained clients only
    srv = Server(model, clients, stored["global_test"], config.frac_selected, config.local_epochs, config.lr, config.batch_size, config.seed)
    for e in range(extra_rounds):
        m = srv.train_one_round(10_000 + e); history.append(m)
        print(f"[federaser] extra FedAvg round {e+1}/{extra_rounds} global_acc={m['global_acc']:.4f}")
    torch.save({"model": model.state_dict(), "history": history, "naive_acc": naive_acc, "config": config.as_dict()}, ckpt_path(config, "federaser"))
    return {"model": model, "history": history, "naive_acc": naive_acc, "clients": clients}
