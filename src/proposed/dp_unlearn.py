"""DP-certified version of Mimir's data-free unlearning.

Same objective as src/baselines/mimir_unlearn.py (student: L_F + beta L_K + gamma L_att, generator maximises
L_F + beta L_K) with DP-SGD on every gradient that touches the teacher models:
  * student step : per-pseudo-sample gradients (torch.func.vmap) are clipped to norm C, summed, Gaussian noise
                   N(0, (sigma C)^2) is added, divided by the batch size;
  * generator step: the batch gradient is clipped to C_g and noised with N(0, (sigma C_g)^2).
Every noisy gradient is one Gaussian-mechanism application (sampling rate 1: pseudo-samples are fresh draws)
and is tracked in an RDP accountant. sigma is calibrated for the planned number of steps so that the
target epsilon is met; the loop also stops early if the accountant says the next step would exceed it.

SCOPE OF THE GUARANTEE (be careful when quoting it): the certificate is for the *distillation queries*
(each pseudo-sample's / each batch's contribution to the released student weights). It is the standard
DP-SGD guarantee with the pseudo-sample set as the protected dataset. It does not by itself bound the
influence of one *record of the forgotten client's real data* on the teacher models.
"""
import copy, time
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap, grad
from ..models import Generator, refine_features
from ..device import device_of
from .rdp_accountant import RDPAccountant, calibrate_noise_multiplier


@dataclass
class DPUnlearnConfig:
    unlearn_rounds: int = 20
    kd_rounds: int = 5
    batch: int = 64
    beta: float = 5.0
    gamma: float = 2.0
    tau: float = 2.0
    lr_student: float = 0.005
    lr_gen: float = 1e-3
    z_dim: int = 100
    clip_norm: float = 1.0
    clip_norm_gen: float = 1.0
    fed_clip_norm: float = 10.0       # per-client step bound of the FedEraser base (dp_plain.py)
    seed: int = 42
    noise_multiplier: float = None    # if None: calibrated from epsilon
    forget_weight: float = 1.0        # multiplies L_F (1 = paper, 0 = removed, -1 = reversed)
    add_noise: bool = True            # False = clipping only (ablation: "no DP")


class _StudentFwd(nn.Module):
    def __init__(self, backbone):
        super().__init__(); self.backbone = backbone

    def forward(self, x, prompt):
        f, acts = self.backbone.features(x, return_acts=True)
        fp = refine_features(f, prompt)
        return self.backbone.head(fp), fp, acts


def _att(a):
    return F.normalize((a ** 2).mean(-3).flatten(-2), dim=-1)


def _loss_one(params, fwd, x, prompt, f_tf, lg_tr, acts_tr, beta, gamma, tau, w_f):
    lg, fp, acts = functional_call(fwd, params, (x[None], prompt))
    l_f = 1 - F.cosine_similarity(fp, f_tf[None], dim=1).mean()
    pt, ls = F.softmax(lg_tr / tau, -1), F.log_softmax(lg[0] / tau, -1)
    l_k = tau ** 2 * (pt * (torch.log(pt + 1e-12) - ls)).sum()
    l_a = sum(((_att(t) - _att(a[0])) ** 2).sum() for t, a in zip(acts_tr, acts)) / len(acts)   # squared: see mimir_unlearn.att_loss
    return w_f * l_f + beta * l_k + gamma * l_a


def dp_unlearn(trained, forget_client_ids, epsilon, delta=1e-5, config=None):
    """trained: result of run_mimir (model, clients with descriptors). Returns dict with the unlearned model
    ('model'), retained clients, and the privacy accounting ('epsilon_spent', 'delta', 'noise_multiplier', ...)."""
    cfg = config or DPUnlearnConfig()
    t0 = time.time(); torch.manual_seed(cfg.seed); rng = np.random.RandomState(cfg.seed)
    teacher = trained["model"]; teacher.eval()
    _flags = [p.requires_grad for p in teacher.parameters()]
    for p in teacher.parameters(): p.requires_grad_(False)
    forget = [c for c in trained["clients"] if c.id in set(forget_client_ids)]
    retained = [c for c in trained["clients"] if c.id not in set(forget_client_ids)]
    assert forget and retained
    dev = device_of(teacher)
    d_f = forget[0].descriptor.to(dev)
    student = copy.deepcopy(teacher)
    for p in student.parameters(): p.requires_grad_(False)
    bb = student.backbone
    for p in bb.parameters(): p.requires_grad_(True)
    fwd = _StudentFwd(bb)
    ch, size = bb.in_channels, bb.image_size
    gen = Generator(ch, size, cfg.z_dim).to(dev)
    opt_s = torch.optim.SGD(bb.parameters(), lr=cfg.lr_student, momentum=0.9)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.lr_gen, betas=(0.5, 0.999))
    steps_student, steps_gen = cfg.unlearn_rounds * cfg.kd_rounds, cfg.unlearn_rounds
    planned = steps_student + steps_gen
    sigma = cfg.noise_multiplier if cfg.noise_multiplier is not None else calibrate_noise_multiplier(epsilon, delta, planned)
    acct = RDPAccountant(); exhausted = False; taken = 0; log = []
    per_sample = vmap(grad(_loss_one), in_dims=(None, None, 0, None, 0, 0, 0, None, None, None, None))
    for u in range(cfg.unlearn_rounds):
        gen.train()
        for _ in range(cfg.kd_rounds):
            if acct.exhausted(epsilon, delta, sigma): exhausted = True; break
            d_r = retained[rng.randint(len(retained))].descriptor.to(dev)
            prompt = student.prompt_gen(d_r).detach()
            x = gen(torch.randn(cfg.batch, cfg.z_dim).to(dev)).detach()
            with torch.no_grad():
                _, f_tf, _ = teacher(x, d_f, return_acts=True)
                lg_tr, _, acts_tr = teacher(x, d_r, return_acts=True)
            params = {k: v.detach() for k, v in fwd.named_parameters()}
            g = per_sample(params, fwd, x, prompt, f_tf, lg_tr, acts_tr, cfg.beta, cfg.gamma, cfg.tau, cfg.forget_weight)
            norms = torch.sqrt(sum((v.flatten(1) ** 2).sum(1) for v in g.values()))
            scale = (cfg.clip_norm / (norms + 1e-12)).clamp(max=1.0)
            for (k, p) in fwd.named_parameters():
                gs = (g[k] * scale.view(-1, *[1] * (g[k].dim() - 1))).sum(0)
                if cfg.add_noise: gs = gs + sigma * cfg.clip_norm * torch.randn_like(gs)
                p.grad = gs / cfg.batch
            opt_s.step(); acct.step(sigma, 1.0); taken += 1
        if exhausted or acct.exhausted(epsilon, delta, sigma): exhausted = True; break
        # generator step (maximise L_F + beta L_K through the frozen-in-this-step student)
        d_r = retained[rng.randint(len(retained))].descriptor.to(dev)
        x = gen(torch.randn(cfg.batch, cfg.z_dim).to(dev))
        lg_s, f_s, _ = student(x, d_r, return_acts=True)
        with torch.no_grad():
            _, f_tf, _ = teacher(x, d_f, return_acts=True); lg_tr, _, _ = teacher(x, d_r, return_acts=True)
        l_f = (1 - F.cosine_similarity(f_s, f_tf, dim=1)).mean()
        l_k = cfg.tau ** 2 * F.kl_div(F.log_softmax(lg_s / cfg.tau, 1), F.softmax(lg_tr / cfg.tau, 1), reduction="batchmean")
        opt_g.zero_grad(); (-(cfg.forget_weight * l_f + cfg.beta * l_k)).backward()
        gp = [p for p in gen.parameters() if p.grad is not None]
        gn = torch.sqrt(sum((p.grad ** 2).sum() for p in gp))
        sc = min(1.0, cfg.clip_norm_gen / (float(gn) + 1e-12))
        for p in gp:
            p.grad = p.grad * sc + (sigma * cfg.clip_norm_gen * torch.randn_like(p.grad) if cfg.add_noise else 0.0)
        opt_g.step(); acct.step(sigma, 1.0); taken += 1
        log.append({"round": u, "L_F": float(l_f.detach()), "L_K": float(l_k.detach())})
    for p, fl in zip(teacher.parameters(), _flags): p.requires_grad_(fl)      # do not leave the caller's model frozen
    eps_spent, order = acct.get_epsilon(delta)
    student.eval()
    return {"model": student, "clients": retained, "forgotten": forget, "log": log, "runtime_s": time.time() - t0,
            "epsilon_spent": eps_spent, "epsilon_target": epsilon, "delta": delta, "noise_multiplier": sigma,
            "rdp_best_order": order, "steps_taken": taken, "steps_planned": planned, "budget_exhausted": exhausted,
            "config": asdict(cfg), "add_noise": cfg.add_noise}
