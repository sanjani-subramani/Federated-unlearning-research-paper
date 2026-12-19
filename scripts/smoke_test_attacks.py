"""CPU smoke test for the three attacks on 5 FEMNIST clients (seed 42). Run: python -I scripts/smoke_test_attacks.py"""
import json, math, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.fl import FLConfig, seed_everything
from src.baselines import run_fedavg, run_federaser
from src.attacks.fuia import run_fuia, FUIAConfig, evaluate_fuia
from src.attacks.mia import run_mia, run_paired_mia, MIAConfig
from src.attacks.trojan import run_trojan_attack
from src.attacks.metrics import psnr, ssim

t0 = time.time(); torch.set_num_threads(4)
cfg = FLConfig(dataset="femnist", num_rounds=10, num_clients=5, frac_selected=1.0, local_epochs=1, lr=0.2,
               batch_size=32, seed=42, tag="_attacks")
seed_everything(cfg.seed); results = {"config": cfg.as_dict()}; FORGET = 0

# ---------------- shared: FedAvg + FedEraser
fa = run_fedavg(cfg, name="attacks_fedavg")
fe = run_federaser(cfg, [FORGET], fa)
c0 = [c for c in fa["clients"] if c.id == FORGET][0]; c4 = [c for c in fa["clients"] if c.id == 4][0]
results["fedavg_global_acc"] = fa["history"][-1]["global_acc"]; results["federaser_global_acc"] = fe["history"][-1]["global_acc"]

# ---------------- Part A: FUIA
x_all, y_all = c0.train_ds.tensors
orig = (x_all[:1] * 0.5 + 0.5); lab = y_all[:1]                   # one real sample of client 0, in [0,1]
shape = tuple(orig.shape[1:]); A = {}
def fuia(name, **kw):
    r = run_fuia(fa["model"], fe["model"], shape, FUIAConfig(steps=300), labels=lab, originals=orig, **kw)
    A[name] = {"final_cos": r["final_cos"], **r["metrics"]}; return r
r_full = fuia("fuia_clean_grad_plus_difference", round_records=fa["updates"], client_id=FORGET)
r_diff = fuia("fuia_difference_only")
# oracle sanity check: exact gradient of this single sample at the original model
fa["model"].eval()
g = torch.autograd.grad(torch.nn.functional.cross_entropy(fa["model"](orig * 2 - 1), lab), list(fa["model"].parameters()))
tg = {n: gi for (n, _), gi in zip(fa["model"].named_parameters(), g)}
r_orc = fuia("oracle_exact_gradient_sanity", target_gradient=tg)
# trivial references for interpretation of PSNR/SSIM
rnd = torch.rand_like(orig); mean_img = (x_all * 0.5 + 0.5).mean(0, keepdim=True)
A["ref_random_noise"] = {"psnr": psnr(orig, rnd), "ssim": ssim(orig, rnd)}
A["ref_mean_image_of_client0"] = {"psnr": psnr(orig, mean_img), "ssim": ssim(orig, mean_img)}
results["part_A_fuia"] = A
fig, ax = plt.subplots(1, 5, figsize=(10, 2.4))
for a, im, t in zip(ax, [orig, r_full["reconstructed"], r_diff["reconstructed"], r_orc["reconstructed"], mean_img],
                    ["original", "clean grad+diff", "diff only", "oracle grad", "client-0 mean img"]):
    a.imshow(im[0, 0], cmap="gray", vmin=0, vmax=1); a.set_title(t, fontsize=8); a.axis("off")
fig.tight_layout(); fig.savefig("figures/phase3/fuia_smoke.png", dpi=110); plt.close(fig)

# ---------------- Part B: MIA
mk = lambda ds: DataLoader(ds, batch_size=256)
mc = MIAConfig(seed=42); B = {}
for tag, model in [("before_unlearning(FedAvg)", fa["model"]), ("after_unlearning(FedEraser)", fe["model"])]:
    B[tag] = {"client0_train_vs_client0_heldout": run_mia(model, mk(c0.train_ds), mk(c0.test_ds), mc),
              "client0_train_vs_client4_train(caveat: client4 is also a training member)": run_mia(model, mk(c0.train_ds), mk(c4.train_ds), mc)}
B["paired_before_after"] = {"client0_train_vs_client0_heldout": run_paired_mia(fa["model"], fe["model"], mk(c0.train_ds), mk(c0.test_ds), mc)}
results["part_B_mia"] = B

# ---------------- Part C: Trojan
C = {}
C["spec_10pct_poison_1_local_epoch"] = run_trojan_attack(cfg, malicious_id=FORGET, poison_rate=0.1, target_label=0)
strong = FLConfig(**{**cfg.as_dict(), "local_epochs": 3, "tag": "_attacks_strong"})
C["sensitivity_50pct_poison_3_local_epochs"] = run_trojan_attack(strong, malicious_id=FORGET, poison_rate=0.5, target_label=0)
results["part_C_trojan"] = C

# ---------------- print
f = lambda v: "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"
print("\n=== PART A: FUIA (1 sample of client 0; metrics vs the true image) ===")
for k, v in A.items():
    print(f"  {k:<40} PSNR={f(v['psnr'])} SSIM={f(v['ssim'])}" + (f" MSE={f(v['mse'])} cos={[round(c,3) for c in v['final_cos']]}" if 'mse' in v else ""))
print("\n=== PART B: MIA (held-out accuracy / AUC; chance = 0.5) ===")
for tag in ["before_unlearning(FedAvg)", "after_unlearning(FedEraser)"]:
    for setting, r in B[tag].items():
        print(f"  {tag:<30} {setting[:44]:<46} thr acc={f(r['threshold']['accuracy'])} auc={f(r['threshold']['auc'])} | clf acc={f(r['classifier']['accuracy'])} auc={f(r['classifier']['auc'])} (n/class={r['n_per_class']})")
p = B["paired_before_after"]["client0_train_vs_client0_heldout"]
print(f"  paired(before,after) acc={f(p['accuracy'])} auc={f(p['auc'])} precision={f(p['precision'])} recall={f(p['recall'])} PriAA={f(p['priaa'])}")
print("\n=== PART C: Trojan/backdoor persistence (retained clients' test data) ===")
for name, r in C.items():
    print(f"  [{name}] poisoned samples={r['extra']['n_poisoned']}/{r['extra']['malicious_train_size']} target={r['target_label']}")
    print(f"  {'Method':<12}{'CleanBefore':>12}{'BackdoorSR_Before':>19}{'CleanAfter':>12}{'BackdoorSR_After':>18}")
    for x in r["rows"]:
        print(f"  {x['method']:<12}{f(x['clean_before']):>12}{f(x['asr_before']):>19}{f(x['clean_after']):>12}{f(x['asr_after']):>18}")
    print("  clean (unpoisoned) reference:", {k: {a: round(b, 4) for a, b in v.items()} for k, v in r["extra"].items() if k.startswith("clean_ref")})

# ---------------- checks
bad = []
def chk(name, v):
    if v is None or (isinstance(v, float) and math.isnan(v)): bad.append(name)
for k, v in A.items(): [chk(f"A.{k}.{m}", x) for m, x in v.items() if isinstance(x, float)]
for r in C.values():
    for x in r["rows"]: [chk(f"C.{x['method']}.{m}", x[m]) for m in ("clean_before", "asr_before", "clean_after", "asr_after")]
results["timing_s"] = round(time.time() - t0, 1); results["problems"] = bad
os.makedirs("results/smoke_test_attacks", exist_ok=True)
json.dump(results, open("results/smoke_test_attacks/results.json", "w"), indent=2, default=lambda o: float(o) if hasattr(o, "item") else str(o))
print("\ntotal time (s):", results["timing_s"])
if bad: print("PROBLEMS:", bad); sys.exit(1)
print("ATTACK SMOKE TEST PASSED (all three attacks ran, no NaN)")
