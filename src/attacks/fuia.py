"""FUIA-style model inversion against client unlearning (own implementation from the paper's description).

Target gradient = cosine-matched mix of (a) the target client's "clean" gradient separated from the logged
per-round updates and (b) the original-minus-unlearned model difference. A dummy image is optimised so that
its gradient on the ORIGINAL model points in that direction (negative cosine + total variation).
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .metrics import mse, psnr, ssim
from ..device import device_of


@dataclass
class FUIAConfig:
    steps: int = 300
    lr: float = 0.1
    tv_weight: float = 1e-4
    gamma: float = 0.1          # weight of the model-difference term (paper: 0.1)
    grad_sign: float = -1.0     # updates ~ -lr * gradient, so flip to compare with real gradients
    seed: int = 42
    input_range: tuple = (-1.0, 1.0)   # how the model expects inputs; dummy lives in [0,1] and is mapped


def clean_client_gradient(round_records, client_id):
    """Gradient separation. `round_records`: list of {"updates": {cid: diff}} (as stored by run_fedavg).
    Weight each of the client's per-round updates by its share of the round's total L1 update norm."""
    total, used = None, 0
    for rec in round_records:
        ups = rec["updates"]
        if client_id not in ups:
            continue
        l1 = {c: sum(v.abs().sum() for v in d.values()) for c, d in ups.items()}
        g = float(l1[client_id] / sum(l1.values()))
        d = ups[client_id]
        total = {k: g * v for k, v in d.items()} if total is None else {k: total[k] + g * v for k, v in d.items()}
        used += 1
    if total is None:
        raise ValueError("client never participated")
    return total


def model_difference(model_before, model_after):
    a, b = model_before.state_dict(), model_after.state_dict()
    return {k: (a[k] - b[k]).detach().cpu() for k in a if a[k].is_floating_point()}


def total_variation(x):
    dh = x[..., 1:, :-1] - x[..., :-1, :-1]
    dw = x[..., :-1, 1:] - x[..., :-1, :-1]
    return torch.sqrt(dh ** 2 + dw ** 2 + 1e-12).sum()


def _flat(d, names):
    return torch.cat([d[n].reshape(-1) for n in names])


def run_fuia(model_before, model_after, target_shape, config=None, labels=None, round_records=None,
             client_id=None, target_gradient=None, originals=None):
    """Reconstruct len(labels) images of shape target_shape=(C,H,W). Returns dict with images in [0,1],
    the final cosine similarities, and (if originals given, in [0,1]) the quality metrics."""
    cfg = config or FUIAConfig()
    torch.manual_seed(cfg.seed)
    model = model_before; model.eval()
    dev = device_of(model)
    names = [n for n, p in model.named_parameters()]
    params = [dict(model.named_parameters())[n] for n in names]
    # ---- build the attacker's target direction(s)
    s = cfg.grad_sign
    if target_gradient is not None:                        # oracle / known-gradient mode (used for sanity checks)
        targets = [(1.0, _flat(target_gradient, names))]
    else:
        diff = _flat({k: s * v for k, v in model_difference(model_before, model_after).items()}, names)
        if round_records is not None and client_id is not None:
            clean = _flat({k: s * v for k, v in clean_client_gradient(round_records, client_id).items()}, names)
            targets = [(1 - cfg.gamma, clean), (cfg.gamma, diff)]
        else:
            targets = [(1.0, diff)]
    targets = [(w, t.to(dev)) for w, t in targets]          # logged updates live on the CPU
    labels = torch.as_tensor(labels).long().to(dev)
    n = len(labels)
    x = torch.rand(n, *target_shape).to(dev).requires_grad_(True)     # drawn on CPU: same start on any device
    opt = torch.optim.Adam([x], lr=cfg.lr)
    lo, hi = cfg.input_range
    hist = []
    for step in range(cfg.steps):
        opt.zero_grad()
        inp = x * (hi - lo) + lo
        loss_ce = F.cross_entropy(model(inp), labels)
        g = torch.autograd.grad(loss_ce, params, create_graph=True)
        gf = torch.cat([t.reshape(-1) for t in g])
        cos = [F.cosine_similarity(gf, t, dim=0) for _, t in targets]
        obj = -sum(w * c for (w, _), c in zip(targets, cos)) + cfg.tv_weight * total_variation(x)
        obj.backward(); opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
        if step % max(1, cfg.steps // 10) == 0 or step == cfg.steps - 1:
            hist.append({"step": step, "objective": obj.item(), "cos": [c.item() for c in cos]})
    rec = x.detach().cpu().clone()
    out = {"reconstructed": rec, "history": hist, "final_cos": hist[-1]["cos"]}
    if originals is not None:
        out["metrics"] = evaluate_fuia(rec, originals)
    return out


def evaluate_fuia(reconstructed, originals):
    """MSE / PSNR / SSIM between reconstructed and original images (both in [0,1], same shape)."""
    return {"mse": mse(originals, reconstructed), "psnr": psnr(originals, reconstructed),
            "ssim": ssim(originals, reconstructed)}
