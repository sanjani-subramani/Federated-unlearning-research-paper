"""Compare three forms of the forgetting term L_F (kept, removed, sign-reversed) for Mimir and the proposed method.

Needs a finished run_experiment.py run with the same settings, so that the cached models
(checkpoints/.../mimir_v2.pt) and the retraining references (retrain/, mimir_retrain/ JSONs) exist.

  python -I scripts/eval_forget_term.py --ck <checkpoint dir> --refs <results/femnist/seed_42> [--forget 0,1,2]
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.fl import seed_everything
from src.baselines.common import build_world
from src.baselines.mimir_unlearn import run_mimir_unlearn
from src.proposed.dp_unlearn import dp_unlearn, DPUnlearnConfig
from src.experiments.common import load_config, fl_config, setup_device, get_mimir, evaluate_models, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/femnist.yaml"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--ck", required=True); ap.add_argument("--refs", required=True)
ap.add_argument("--forget", default="0,1,2"); ap.add_argument("--epsilon", type=float, default=10.0)
ap.add_argument("--rounds", type=int, default=80); ap.add_argument("--clients", type=int, default=50)
ap.add_argument("--local-epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=0.1)
ap.add_argument("--out", default="results/forget_term/seed_42.json")
a = ap.parse_args()
cfg = load_config(a.config, {"num_rounds": a.rounds, "num_clients": a.clients, "local_epochs": a.local_epochs, "lr": a.lr})
setup_device(False); seed_everything(a.seed)
cfl = fl_config(cfg, a.seed); world = build_world(cfl)
assert os.path.exists(os.path.join(a.ck, "mimir_v2.pt")), "run run_experiment.py first"
mi = get_mimir(cfl, world, a.ck)[0]; mi["model"].eval()
VARIANTS = {"current": 1.0, "removed": 0.0, "reversed": -1.0}
rows = []
for f in [int(v) for v in a.forget.split(",")]:
    ref = {r: json.load(open(os.path.join(a.refs, r, f"forget{f}.json")))["accuracy"]["acc_forgotten"]
           for r in ("retrain", "mimir_retrain")}

    def add(method, variant, model):
        acc = evaluate_models(model, mi["clients"], f, True)
        row = {"forget_client": f, "method": method, "variant": variant, **acc,
               **{f"distance_to_{k}": abs(acc["acc_forgotten"] - v) for k, v in ref.items()}}
        rows.append(row)
        print(f"client {f} {method:8s} {variant:8s} acc_rem={row['acc_remaining']:.4f} acc_forgot={row['acc_forgotten']:.4f} "
              f"dist_retrain={row['distance_to_retrain']:.4f} dist_mimir_retrain={row['distance_to_mimir_retrain']:.4f}", flush=True)

    add("none", "before", mi["model"])
    for name, w in VARIANTS.items():
        for p in mi["model"].parameters(): p.requires_grad_(True)
        add("mimir", name, run_mimir_unlearn(mi, [f], seed=a.seed, forget_weight=w)["model"])
        for p in mi["model"].parameters(): p.requires_grad_(True)
        dpc = DPUnlearnConfig(seed=a.seed, forget_weight=w, **cfg.get("dp", {}))
        add("proposed", name, dp_unlearn(mi, [f], a.epsilon, config=dpc)["model"])

keys = ("acc_remaining", "acc_forgotten", "distance_to_retrain", "distance_to_mimir_retrain")
summary = {}
for m, v in dict.fromkeys((r["method"], r["variant"]) for r in rows):
    sel = [r for r in rows if r["method"] == m and r["variant"] == v]
    summary[f"{m}/{v}"] = {k: sum(r[k] for r in sel) / len(sel) for k in keys}
    print(f"MEAN {m}/{v}: " + " ".join(f"{k}={summary[f'{m}/{v}'][k]:.4f}" for k in keys))
save_json(a.out, {"seed": a.seed, "epsilon": a.epsilon, "clients": a.clients, "rounds": a.rounds,
                  "local_epochs": a.local_epochs, "lr": a.lr, "rows": rows, "mean": summary})
