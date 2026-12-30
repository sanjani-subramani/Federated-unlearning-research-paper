"""Mimir data-free unlearning: adversarial generator + knowledge distillation (own implementation).

No client data is touched. Only the trained model, the descriptors and a noise-driven generator are used.
"""
import copy, time
import numpy as np
import torch
import torch.nn.functional as F
from ..models import Generator
from ..device import device_of


def _att_map(a):
    m = (a ** 2).mean(1).flatten(1)          # channel-averaged squared activation
    return F.normalize(m, dim=1)


def att_loss(acts_t, acts_s):
    # SQUARED distance (the paper writes the plain L2 norm). The student starts identical to the teacher, where the
    # plain norm still has a unit-length gradient; those kicks with momentum destroyed the whole model. The squared
    # distance has a gradient that vanishes when the maps agree.
    return sum(((_att_map(t) - _att_map(s)) ** 2).sum(dim=1).mean() for t, s in zip(acts_t, acts_s)) / len(acts_t)


def kd_loss(logits_t, logits_s, tau):
    return tau ** 2 * F.kl_div(F.log_softmax(logits_s / tau, 1), F.softmax(logits_t / tau, 1), reduction="batchmean")


def run_mimir_unlearn(trained, forget_client_ids, unlearn_rounds=20, kd_rounds=5, batch=64, beta=5.0, gamma=2.0,
                      tau=2.0, lr_student=0.005, lr_gen=1e-3, z_dim=100, seed=42,
                      forget_weight=1.0):
    """forget_weight multiplies L_F: 1 = the paper's objective, 0 = term removed, -1 = sign reversed."""
    t0 = time.time()
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    teacher = trained["model"]; teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    all_clients = trained["clients"]
    forget = [c for c in all_clients if c.id in set(forget_client_ids)]
    retained = [c for c in all_clients if c.id not in set(forget_client_ids)]
    assert forget and retained
    d_f = forget[0].descriptor                      # one forgotten client at a time (as in the paper)
    student = copy.deepcopy(teacher)
    for p in student.parameters(): p.requires_grad_(False)
    for p in student.backbone.parameters(): p.requires_grad_(True)   # only theta and phi are trained
    ch, size = trained["model"].backbone.in_channels, trained["model"].backbone.image_size
    dev = device_of(teacher)
    gen = Generator(ch, size, z_dim).to(dev)
    opt_s = torch.optim.SGD(student.backbone.parameters(), lr=lr_student, momentum=0.9)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_gen, betas=(0.5, 0.999))
    log = []

    def losses(x, d_r):
        with torch.no_grad():
            _, f_tf, _ = teacher(x, d_f, return_acts=True)                      # forgotten teacher feature
            lg_tr, _, acts_tr = teacher(x, d_r, return_acts=True)               # retained teacher
        lg_s, f_s, acts_s = student(x, d_r, return_acts=True)
        l_f = (1 - F.cosine_similarity(f_s, f_tf, dim=1)).mean()
        l_k = kd_loss(lg_tr, lg_s, tau)
        return l_f, l_k, att_loss(acts_tr, acts_s)

    for u in range(unlearn_rounds):
        gen.train(); student.train()
        for _ in range(kd_rounds):                                              # student steps on fixed pseudo-samples
            d_r = retained[rng.randint(len(retained))].descriptor
            x = gen(torch.randn(batch, z_dim).to(dev)).detach()
            l_f, l_k, l_a = losses(x, d_r)
            opt_s.zero_grad(); (forget_weight * l_f + beta * l_k + gamma * l_a).backward(); opt_s.step()
        d_r = retained[rng.randint(len(retained))].descriptor                   # generator step: maximise L_F + beta L_K
        x = gen(torch.randn(batch, z_dim).to(dev))
        l_f, l_k, _ = losses(x, d_r)
        opt_g.zero_grad(); (-(forget_weight * l_f + beta * l_k)).backward(); opt_g.step()
        log.append({"round": u, "L_F": l_f.item(), "L_K": l_k.item(), "L_att": l_a.item()})
    student.eval()
    out = {"model": student, "clients": retained, "forgotten": forget, "log": log, "runtime_s": time.time() - t0}
    return out
