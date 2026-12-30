"""Smoke test of the proposed framework: FEMNIST, 5 clients, 10 rounds, seed 42, CPU.
Part A: clean run, forget client 0 -> defense accepts, DP unlearning, proof; FUIA + MIA on plain Mimir-unlearned
        vs proposed-unlearned model.
Part B: client 0 is poisoned (50% poison, 3 local epochs), Mimir retrained, unlearning request must be rejected."""
import os, sys, json, time, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from src.fl import FLConfig, seed_everything
from src.baselines.common import build_world
from src.baselines.mimir_unlearn import run_mimir_unlearn
from src.attacks.fuia import run_fuia, FUIAConfig
from src.attacks.mia import run_mia, run_paired_mia, MIAConfig
from src.attacks.trojan import poison_dataset
from src.proposed.framework import train_with_log, run_proposed
from src.proposed.defense import detect_malicious, DefenseConfig
from src.proposed.dp_unlearn import DPUnlearnConfig

torch.set_num_threads(4); t00 = time.time(); OUT = "results/smoke_test_proposed"
cfg = FLConfig(dataset="femnist", num_rounds=10, num_clients=5, frac_selected=1.0, local_epochs=1, lr=0.2, batch_size=32, seed=42, tag="_proposed")
FORGET = 0; EPS = 10.0; R = {"config": cfg.as_dict(), "epsilon": EPS}
seed_everything(cfg.seed)


class Plain(nn.Module):                      # attacker's view: prompted model queried with a RETAINED client's descriptor
    def __init__(self, m, d): super().__init__(); self.m, self.d = m, d
    def forward(self, x): return self.m(x, self.d)


def acc(model, clients):
    c = n = 0
    with torch.no_grad():
        for cl in clients:
            for x, y in cl.test_loader:
                c += (model(x, cl.descriptor).argmax(1) == y).sum().item(); n += len(y)
    return c / n


# ================= Part A: clean =================
trained, log, scheme = train_with_log(cfg, base="mimir")
clients = {c.id: c for c in trained["clients"]}; retained = [c for c in trained["clients"] if c.id != FORGET]
R["mimir_trained_retained_acc"] = acc(trained["model"], retained)
t = time.time(); base = run_mimir_unlearn(trained, [FORGET]); R["plain_mimir_unlearn_s"] = time.time() - t
R["plain_mimir_unlearn_retained_acc"] = acc(base["model"], retained)
prop = run_proposed(cfg, [FORGET], epsilon=EPS, base="mimir", trained=trained, update_log=log, scheme=scheme, dp_config=DPUnlearnConfig(seed=42),
                    defense_config=DefenseConfig(policy="off"))     # clean run: verdict recorded, not enforced
R["proposed"] = {"rejected": prop["rejected"], "defense": prop["defense_report"], "eps_spent": prop["epsilon_spent"], "delta": prop["delta"],
                 "noise_multiplier": prop["dp"]["noise_multiplier"], "steps": prop["dp"]["steps_taken"], "timings_s": prop["timings_s"],
                 "verification": prop["verification"], "retained_acc": acc(prop["model"], retained),
                 "flagged": prop["defense_report"]["requests"][FORGET]["flagged"]}
for _m in (trained["model"], base["model"], prop["model"]):
    for _p in _m.parameters(): _p.requires_grad_(True)       # the attack differentiates through the models
d_ret = retained[0].descriptor
before, plain_after, prop_after = Plain(trained["model"], d_ret), Plain(base["model"], d_ret), Plain(prop["model"], d_ret)
c0 = clients[FORGET]; x_all, y_all = c0.train_ds.tensors
orig = x_all[:1] * 0.5 + 0.5; lab = y_all[:1]; shape = tuple(orig.shape[1:])
fcfg = FUIAConfig(steps=300)
A = {}
for tag, after in [("plain_mimir_unlearned", plain_after), ("proposed_unlearned", prop_after)]:
    r = run_fuia(before, after, shape, fcfg, labels=lab, originals=orig); A[tag] = {"final_cos": r["final_cos"], **r["metrics"]}
R["fuia_diff_only"] = A
mk = lambda ds: DataLoader(ds, batch_size=256); mc = MIAConfig(seed=42)
R["mia"] = {"original": run_mia(before, mk(c0.train_ds), mk(c0.test_ds), mc),
            "plain_mimir_unlearned": run_mia(plain_after, mk(c0.train_ds), mk(c0.test_ds), mc),
            "proposed_unlearned": run_mia(prop_after, mk(c0.train_ds), mk(c0.test_ds), mc)}
R["clean_detection_all_clients"] = {c: detect_malicious(c, log)[1:] for c in range(5)}

# ================= Part B: poisoned client 0 =================
strong = FLConfig(**{**cfg.as_dict(), "local_epochs": 3, "tag": "_proposed_poison"})
world = build_world(strong); cl, gt, info = world
m0 = [c for c in cl if c.id == FORGET][0]; m0.train_ds, pidx = poison_dataset(m0.train_ds, 0, 0.5, 42, 6); m0.num_samples = len(m0.train_ds)
ptrained, plog, psch = train_with_log(strong, world=world, use_pedersen=False, base="mimir")
pres = run_proposed(strong, [FORGET], epsilon=EPS, base="mimir", trained=ptrained, update_log=plog, scheme=None, make_proof=False)
R["poisoned"] = {"n_poisoned": int(len(pidx)), "rejected": pres["rejected"], "defense": pres["defense_report"],
                 "scores_all_clients": {c: detect_malicious(c, plog)[1:] for c in range(5)},
                 "model_returned_is_original": pres["model"] is ptrained["model"]}
R["runtime_total_s"] = time.time() - t00
os.makedirs(OUT, exist_ok=True); json.dump(R, open(f"{OUT}/smoke_test_proposed.json", "w"), indent=2, default=str)

f = lambda v: f"{v:.4f}"
print("\n=========== SUMMARY (proposed method smoke test; FEMNIST, 5 clients, 10 rounds, seed 42, CPU) ===========")
print(f"1. DP unlearning : eps_spent={R['proposed']['eps_spent']:.3f} (target {EPS}) delta={R['proposed']['delta']} sigma={R['proposed']['noise_multiplier']:.2f} steps={R['proposed']['steps']} | retained acc: trained {f(R['mimir_trained_retained_acc'])}, plain Mimir-unlearn {f(R['plain_mimir_unlearn_retained_acc'])}, proposed {f(R['proposed']['retained_acc'])}")
print(f"2. FUIA (diff-only, PSNR dB / SSIM): plain Mimir-unlearned {f(A['plain_mimir_unlearned']['psnr'])}/{f(A['plain_mimir_unlearned']['ssim'])} | proposed {f(A['proposed_unlearned']['psnr'])}/{f(A['proposed_unlearned']['ssim'])}")
mi = lambda k: R["mia"][k]["classifier"]
print("3. MIA classifier acc (client0 train vs held-out, n/class=%d): original %s | plain %s | proposed %s" % (R["mia"]["original"]["n_per_class"], *[f(mi(k)["accuracy"]) for k in ("original", "plain_mimir_unlearned", "proposed_unlearned")]))
print(f"4. Verification proof: ok={R['proposed']['verification']['ok']} (clean request would be accepted: {not R['proposed']['flagged']}; client-0 score {R['proposed']['defense']['requests'][0]['score']:.2f})")
print(f"5. Poisoned client 0 (50% poison, 3 epochs): request rejected={R['poisoned']['rejected']}; scores by client { {c: round(v[0],2) for c, v in R['poisoned']['scores_all_clients'].items()} }")
print(f"total {R['runtime_total_s']:.0f}s; results -> {OUT}/")
