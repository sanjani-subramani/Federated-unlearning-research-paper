"""Membership inference against (un)trained models.

Three attacks (own implementation):
  threshold  : member if the model's loss on the sample is low; threshold picked on one half, tested on the other
  classifier : logistic regression on [loss, confidence, entropy] of ONE model
  paired     : logistic regression on the outputs of the model BEFORE and AFTER unlearning (the attack
               style used in the Game-Theoretic MU paper); also reports a privacy-attack-advantage value
Members and non-members are balanced by sub-sampling; every attack is trained on a stratified half and
scored on the other half, so reported numbers are held-out numbers (chance level = 0.5).
"""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from ..device import to_device
from .metrics import auc_score, attack_accuracy, precision_recall


@dataclass
class MIAConfig:
    seed: int = 42
    train_frac: float = 0.5
    balance: bool = True


@torch.no_grad()
def sample_features(model, loader, forward=None):
    model.eval(); L, C, E, P = [], [], [], []
    for x, y in loader:
        x, y = to_device(model, x, y)
        out = forward(x) if forward else model(x)
        p = F.softmax(out, 1)
        L.append(F.cross_entropy(out, y, reduction="none")); C.append(p.max(1).values)
        E.append(-(p * torch.log(p + 1e-12)).sum(1)); P.append(p.topk(3, dim=1).values)
    return {"loss": torch.cat(L).cpu().numpy(), "conf": torch.cat(C).cpu().numpy(), "entropy": torch.cat(E).cpu().numpy(),
            "top3": torch.cat(P).cpu().numpy()}


def _balance_idx(n_m, n_n, seed):
    k = min(n_m, n_n); rng = np.random.RandomState(seed)
    return np.sort(rng.choice(n_m, k, replace=False)), np.sort(rng.choice(n_n, k, replace=False))


def _simple(f):
    return np.stack([f["loss"], f["conf"], f["entropy"]], 1)


def _paired(fo, fu):
    return np.concatenate([fo["top3"], fu["top3"], np.stack([fo["loss"], fu["loss"], fo["loss"] - fu["loss"],
                           fo["conf"] - fu["conf"]], 1)], 1)


def _fit_eval(X, y, cfg, extra=None):
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=cfg.train_frac, stratify=y, random_state=cfg.seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    pr, sc = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
    prec, rec = precision_recall(pr, yte)
    out = {"accuracy": attack_accuracy(pr, yte), "auc": auc_score(sc, yte), "precision": prec, "recall": rec,
           "n_test": int(len(yte))}
    out["mean_member_prob_on_members"] = float(sc[yte == 1].mean())
    out["priaa"] = abs(out["mean_member_prob_on_members"] - 0.5)   # |attack output on forgotten samples - 0.5|
    return out


def _threshold(loss_m, loss_n, cfg):
    s = np.concatenate([-loss_m, -loss_n]); y = np.concatenate([np.ones(len(loss_m)), np.zeros(len(loss_n))])
    def best(scores, labels):
        cand = np.unique(scores)
        accs = [((scores >= t) == labels).mean() for t in cand]
        i = int(np.argmax(accs)); return cand[i], accs[i]
    _, oracle = best(s, y)                                         # optimistic: threshold tuned on the evaluated data
    str_, ste, ytr, yte = train_test_split(s, y, train_size=cfg.train_frac, stratify=y, random_state=cfg.seed)
    t, _ = best(str_, ytr)
    pr = (ste >= t).astype(int); prec, rec = precision_recall(pr, yte)
    return {"accuracy": attack_accuracy(pr, yte), "auc": auc_score(ste, yte), "precision": prec, "recall": rec,
            "oracle_best_accuracy": float(oracle), "n_test": int(len(yte))}


def run_mia(model, member_loader, non_member_loader, config=None, forward=None):
    """Single-model attacks. Returns {"threshold": {...}, "classifier": {...}, "n_per_class": int}."""
    cfg = config or MIAConfig()
    fm, fn = sample_features(model, member_loader, forward), sample_features(model, non_member_loader, forward)
    im, inn = _balance_idx(len(fm["loss"]), len(fn["loss"]), cfg.seed) if cfg.balance else (slice(None), slice(None))
    sel = lambda f, i: {k: v[i] for k, v in f.items()}
    fm, fn = sel(fm, im), sel(fn, inn)
    X = np.concatenate([_simple(fm), _simple(fn)]); y = np.concatenate([np.ones(len(fm["loss"])), np.zeros(len(fn["loss"]))])
    return {"threshold": _threshold(fm["loss"], fn["loss"], cfg), "classifier": _fit_eval(X, y, cfg),
            "n_per_class": int(len(fm["loss"]))}


def run_paired_mia(model_before, model_after, member_loader, non_member_loader, config=None,
                   forward_before=None, forward_after=None):
    """Attack that sees the posteriors of both the original and the unlearned model for each sample."""
    cfg = config or MIAConfig()
    fo_m, fo_n = sample_features(model_before, member_loader, forward_before), sample_features(model_before, non_member_loader, forward_before)
    fu_m, fu_n = sample_features(model_after, member_loader, forward_after), sample_features(model_after, non_member_loader, forward_after)
    im, inn = _balance_idx(len(fo_m["loss"]), len(fo_n["loss"]), cfg.seed)
    sel = lambda f, i: {k: v[i] for k, v in f.items()}
    X = np.concatenate([_paired(sel(fo_m, im), sel(fu_m, im)), _paired(sel(fo_n, inn), sel(fu_n, inn))])
    y = np.concatenate([np.ones(len(im)), np.zeros(len(inn))])
    out = _fit_eval(X, y, cfg); out["n_per_class"] = int(len(im)); return out
