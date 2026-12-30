"""Layer 2: screen unlearning requests by the requester's training-time update history.

Per round the target client's update is compared with the other participants of that round:
  (a) norm check   : ||update|| > median + k * MAD of the participants' norms
  (b) cosine check : cosine(update, mean of the OTHER participants' updates) is more than `cos_drop` below the
      median of that value over the round's participants. (A fixed cutoff flagged most honest clients on non-IID
      data, because every client's cosine falls as training proceeds.)
A client is rejected when the share of its rounds flagged by either check reaches `min_round_frac`.
(Requiring more than one flagged round avoids rejecting an honest client for one noisy round.)
"""
from dataclasses import dataclass
import numpy as np
import torch
from .update_log import UpdateLog, flat
from .dp_unlearn import dp_unlearn, DPUnlearnConfig


@dataclass
class DefenseConfig:
    k_mad: float = 3.0
    cos_drop: float = 0.07
    min_round_frac: float = 0.6
    min_participants: int = 3
    policy: str = "reject"       # "reject" or "sanitize"
    subspace_rank: int = 4


def _round_stats(stored):
    """Normalise input to a list of {'selected', 'norm', 'cos_mean'} dicts (UpdateLog or raw round records)."""
    if isinstance(stored, UpdateLog):
        return stored.rounds
    out = []
    for r in stored:
        ids = sorted(r["updates"]); vecs = {c: flat(r["updates"][c]) for c in ids}
        total = sum(vecs.values()); rec = {"selected": ids, "norm": {}, "cos_mean": {}}
        for c in ids:
            ref = (total - vecs[c]) / (len(ids) - 1) if len(ids) >= 3 else total / len(ids)
            rec["norm"][c] = float(vecs[c].norm())
            rec["cos_mean"][c] = float(torch.nn.functional.cosine_similarity(vecs[c], ref, dim=0)) if ref.norm() > 0 else 0.0
        out.append(rec)
    return out


def detect_malicious(client_id, stored_updates, all_client_updates=None, config=None):
    """Returns (is_malicious, score, reason). `stored_updates`: UpdateLog or list of round records
    ({'updates': {cid: diff}}). `all_client_updates` (optional) is used instead of `stored_updates` if given."""
    cfg = config or DefenseConfig()
    rounds = _round_stats(all_client_updates if all_client_updates is not None else stored_updates)
    n_part = n_norm = n_cos = n_any = 0; details = []
    for r in rounds:
        if client_id not in r["selected"] or len(r["selected"]) < cfg.min_participants:
            continue
        norms = np.array([r["norm"][c] for c in r["selected"]])
        med = np.median(norms); mad = np.median(np.abs(norms - med)) + 1e-12
        f_norm = r["norm"][client_id] > med + cfg.k_mad * mad
        f_cos = r["cos_mean"][client_id] < np.median([r["cos_mean"][c] for c in r["selected"]]) - cfg.cos_drop
        n_part += 1; n_norm += f_norm; n_cos += f_cos; n_any += (f_norm or f_cos)
        details.append({"norm": r["norm"][client_id], "median_norm": float(med), "mad": float(mad), "cos": r["cos_mean"][client_id]})
    if n_part == 0:
        return False, 0.0, "no round with enough participants to judge (not flagged)"
    score = n_any / n_part
    flagged = score >= cfg.min_round_frac
    reason = (f"{n_any}/{n_part} rounds flagged (norm check: {n_norm}, cosine check: {n_cos}); "
              f"mean cos={np.mean([d['cos'] for d in details]):.3f}, mean norm/median={np.mean([d['norm']/d['median_norm'] for d in details]):.3f}; "
              + ("REJECT" if flagged else "accept"))
    return bool(flagged), float(score), reason


def sanitize_request(client_updates, global_updates, rank=4):
    """For a flagged-but-not-rejected client. `client_updates`: list of update dicts (one per round).
    `global_updates`: list of update dicts of honest clients. Clip each to the honest median norm, then project
    onto the span of the top-`rank` principal directions of the honest updates."""
    H = torch.stack([flat(u) for u in global_updates])
    med = H.norm(dim=1).median()
    _, _, Vh = torch.linalg.svd(H - 0, full_matrices=False)
    V = Vh[:min(rank, Vh.shape[0])]
    out = []
    for u in client_updates:
        v = flat(u); v = v * min(1.0, float(med / (v.norm() + 1e-12)))
        v = V.t() @ (V @ v)
        d, i = {}, 0
        for k in sorted(u):
            n = u[k].numel(); d[k] = v[i:i + n].reshape(u[k].shape).clone(); i += n
        out.append(d)
    return out


def run_defended_unlearn(trained, forget_ids, stored_updates, epsilon=10.0, delta=1e-5, dp_config=None, config=None, unlearn=None):
    """Check every requester; reject the whole request if any requester is flagged, else run DP unlearning.
    Returns (result, report). On rejection `result` is `trained` unchanged."""
    cfg = config or DefenseConfig()
    report = {"requests": {}, "rejected": False, "warning": None}
    for f in forget_ids:
        flagged, score, reason = detect_malicious(f, stored_updates, config=cfg)
        report["requests"][int(f)] = {"flagged": flagged, "score": score, "reason": reason}
        if flagged and cfg.policy == "reject":
            report["rejected"] = True
            report["warning"] = f"unlearning request from client {f} rejected: {reason}"
    if report["rejected"]:
        return trained, report
    res = (unlearn or dp_unlearn)(trained, list(forget_ids), epsilon, delta, dp_config)
    return res, report
