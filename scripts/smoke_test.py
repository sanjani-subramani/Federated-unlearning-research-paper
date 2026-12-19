"""CPU smoke test: FedAvg, Retrain, FedEraser, Mimir (+ Mimir retrain reference, Mimir unlearning) on 5 FEMNIST clients.
Run from anywhere:  python -I scripts/smoke_test.py   (needs the Phase 1 data in data/)"""
import json, math, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch
from src.fl import FLConfig, seed_everything
from src.baselines import run_fedavg, run_retrain, run_federaser
from src.baselines.common import split_accuracy
from src.baselines.mimir import run_mimir
from src.baselines.mimir_unlearn import run_mimir_unlearn

FORGET = [0]
cfg = FLConfig(dataset="femnist", num_rounds=5, num_clients=5, frac_selected=1.0, local_epochs=1, lr=0.2, batch_size=32, seed=42, tag="_smoke", checkpoint_dir="checkpoints")
seed_everything(cfg.seed); torch.set_num_threads(4)
t0 = time.time(); rows = []; times = {}

def timed(name, fn):
    t = time.time(); r = fn(); times[name] = round(time.time() - t, 1); return r

fa = timed("fedavg", lambda: run_fedavg(cfg))
world = (fa["clients"], fa["global_test"], fa["info"])
all_clients = fa["clients"]
def plain_row(name, res):
    m = res["model"]; m.eval()
    s = split_accuracy(lambda c: m, all_clients, FORGET)
    g = res["history"][-1]["global_acc"]
    rows.append({"method": name, "global_acc": g, **s})
plain_row("FedAvg (before unlearning)", fa)
rt = timed("retrain", lambda: run_retrain(cfg, FORGET, world=world)); plain_row("Retrain (gold standard)", rt)
fe = timed("federaser", lambda: run_federaser(cfg, FORGET, fa)); plain_row("FedEraser", fe)

def mimir_row(name, model, clients, descr_for_forgotten):
    model.eval(); cs, ns = {}, {}
    def acc(cl, d_of):
        c = n = 0
        with torch.no_grad():
            for k in cl:
                for x, y in k.test_loader:
                    c += (model(x, d_of(k)).argmax(1) == y).sum().item(); n += len(y)
        return c / n
    own = {k.id: k.descriptor for k in clients}
    rem = [k for k in all_clients if k.id not in FORGET]
    fgt = [k for k in all_clients if k.id in FORGET]
    d_rem = lambda k: own[k.id]
    mean_d = torch.stack([own[k.id] for k in rem]).mean(0)
    d_f = (lambda k: own[k.id]) if descr_for_forgotten == "own" else (lambda k: mean_d)
    a_rem, a_f = acc(rem, d_rem), acc(fgt, d_f)
    n_r = sum(len(k.test_ds) for k in rem); n_f = sum(len(k.test_ds) for k in fgt)
    rows.append({"method": name, "global_acc": (a_rem * n_r + a_f * n_f) / (n_r + n_f), "acc_remaining": a_rem, "acc_forgotten": a_f})

mi = timed("mimir_train", lambda: run_mimir(cfg, world=world))
# descriptors of all five clients (incl. forgotten) are needed to evaluate the original model
mimir_row("Mimir (before unlearning)", mi["model"], mi["clients"], "own")
mr = timed("mimir_retrain_ref", lambda: run_mimir(cfg, exclude_client_ids=FORGET, world=world, name="mimir_retrain"))
mimir_row("Mimir-Retrain (reference; forgotten client uses mean retained descriptor)", mr["model"], mr["clients"], "mean")
mu = timed("mimir_unlearn", lambda: run_mimir_unlearn(mi, FORGET, unlearn_rounds=20, kd_rounds=5, batch=64, seed=cfg.seed))
allc = mu["clients"] + mu["forgotten"]
mimir_row("Mimir (after data-free unlearning)", mu["model"], allc, "own")

print("\n" + "=" * 100)
print(f"{'Method':<76}{'GlobalAcc':>10}{'Remaining':>11}{'Forgotten':>11}")
bad = []
for r in rows:
    print(f"{r['method']:<76}{r['global_acc']:>10.4f}{r['acc_remaining']:>11.4f}{r['acc_forgotten']:>11.4f}")
    for k in ("global_acc", "acc_remaining", "acc_forgotten"):
        if math.isnan(r[k]): bad.append((r["method"], k, "NaN"))
    if r["global_acc"] == 0: bad.append((r["method"], "global_acc", "0"))
print("timings (s):", times, " total:", round(time.time() - t0, 1))
os.makedirs("results/smoke_test", exist_ok=True)
json.dump({"config": cfg.as_dict(), "forget_client_ids": FORGET, "table": rows, "timings_s": times,
           "client_train_sizes": fa["info"]["train_sizes"], "client_test_sizes": fa["info"]["test_sizes"],
           "federaser_naive_reconstruction_global_acc": fe["naive_acc"],
           "fedavg_history": [{k: v for k, v in h.items() if k != "per_client_acc"} for h in fa["history"]],
           "mimir_unlearn_log": mu["log"], "mimir_unlearn_runtime_s": mu["runtime_s"]},
          open("results/smoke_test/results.json", "w"), indent=2)
if bad:
    print("PROBLEMS:", bad); sys.exit(1)
print("SMOKE TEST PASSED (no NaN, no zero global accuracy)")
