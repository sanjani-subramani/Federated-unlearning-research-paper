"""Ablations of the proposed framework (results/<config>/ablations/<variant>_seed<seed>_forget<id>.json).

  full          : defense + DP unlearning + verification proof (reference)
                  (clean requests: the defense verdict is recorded, not enforced; see src/experiments/common.py)
  no_dp         : defense + plain Mimir unlearning (no clipping / noise / accounting) + proof
  no_defense    : DP unlearning + proof, defense switched off; also run on a poisoned requester (see 'poisoned')
  no_verification: defense + DP unlearning, no proof (runtime saved = proof generation + verification time)
  dp_only_fedavg: DP-noised calibrated replay on plain FedAvg (no Mimir personalization), see src/proposed/dp_plain.py

  python -I scripts/run_ablation.py --config configs/femnist.yaml --seed 42 [--epsilon 1.0] [--forget 0] [--no-poisoned]
Finished variants are skipped on a re-run. Same size overrides as run_experiment.py.
"""
import argparse, os, sys, time, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch
from src.fl import seed_everything
from src.baselines.common import build_world
from src.baselines.mimir_unlearn import run_mimir_unlearn
from src.proposed.framework import run_proposed
from src.proposed.dp_unlearn import DPUnlearnConfig
from src.proposed.defense import DefenseConfig, detect_malicious
from src.proposed.verify import generate_proof, verify_proof
from src.proposed.dp_plain import dp_federaser
from src.experiments.common import *

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--gpu", action="store_true")
ap.add_argument("--out", default="results"); ap.add_argument("--epsilon", type=float, default=1.0)
ap.add_argument("--forget", default=None); ap.add_argument("--attacks", default=None); ap.add_argument("--no-poisoned", action="store_true")
ap.add_argument("--rounds", type=int); ap.add_argument("--clients", type=int); ap.add_argument("--local-epochs", type=int); ap.add_argument("--lr", type=float)
ap.add_argument("--tag", default="")
a = ap.parse_args()
ov = {"num_rounds": a.rounds, "num_clients": a.clients, "local_epochs": a.local_epochs, "lr": a.lr}
if a.forget: ov["forget_clients"] = [int(v) for v in a.forget.split(",")]
if a.attacks: ov["attacks"] = a.attacks.split(",")
cfg = load_config(a.config, ov); attacks = [x for x in cfg["attacks"] if x != "trojan"]
setup_device(a.gpu); seed = a.seed; EPS = a.epsilon
cfl = fl_config(cfg, seed, tag=a.tag or f"_seed{seed}")
base = os.path.join(a.out, cfg["name"], "ablations")
ck = os.path.join("checkpoints", cfg["name"], f"seed_{seed}_r{cfg['num_rounds']}_c{cfg['num_clients']}_e{cfg['local_epochs']}_lr{cfg['lr']}{a.tag}")
forget_list = [f for f in cfg["forget_clients"] if f < cfg["num_clients"]]
seed_everything(seed)
try:
    world = build_world(cfl)
except RuntimeError as e:
    print(f"WARNING: {e}. Skipping {cfg['name']} (dataset not available)."); sys.exit(0)
clients, gtest, info = world
fa = get_fedavg(cfl, world, ck); fa["model"].eval()
mi, mlog, scheme = get_mimir(cfl, world, ck); mi["model"].eval()
dpc = DPUnlearnConfig(seed=seed, **cfg.get("dp", {}))
unfreeze = lambda *ms: [p.requires_grad_(True) for m in ms for p in m.parameters()]


def finish(variant, f, rec):
    rec.update(variant=variant, seed=seed, config_name=cfg["name"], forget_client=f, epsilon=EPS, fl_config=cfl.as_dict())
    save_json(os.path.join(base, f"{variant}_seed{seed}_forget{f}.json"), rec); print(one_line(f"[{cfg['name']} s{seed}] ablation {variant} f{f}", rec), flush=True)


def evaluate_mimir_model(model, f, ref_desc, fclient):
    unfreeze(mi["model"], model)
    return {"accuracy": evaluate_models(model, mi["clients"], f, True),
            "attacks": run_attack_suite(attacks, Plain(mi["model"], ref_desc), Plain(model, ref_desc), fclient, None, seed=seed)}


for f in forget_list:
    fclient = [c for c in clients if c.id == f][0]; ref = [c for c in mi["clients"] if c.id != f][0].descriptor
    todo = lambda v: not os.path.exists(os.path.join(base, f"{v}_seed{seed}_forget{f}.json"))
    try:
        if todo("full"):
            t = time.time(); r = run_proposed(cfl, [f], EPS, base="mimir", trained=mi, update_log=mlog, scheme=scheme, dp_config=dpc, defense_config=RECORD_ONLY); dt = time.time() - t
            finish("full", f, {"defense_flagged": r["defense_report"]["requests"][f]["flagged"], "runtime_s": dt, "timings_s": r["timings_s"], "rejected": r["rejected"], "dp": r["dp"] and {k: r["dp"][k] for k in ("epsilon_spent", "noise_multiplier", "steps_taken")},
                               "verification_ok": r["verification"] and r["verification"]["ok"], **evaluate_mimir_model(r["model"], f, ref, fclient)})
        if todo("no_dp"):
            t = time.time(); flagged, score, why = detect_malicious(f, mlog); td = time.time() - t
            tu = time.time(); mu = run_mimir_unlearn(mi, [f], seed=seed); tu = time.time() - tu
            tp = time.time(); pf = generate_proof(mi["model"], mu["model"], mlog.rounds, [f], scheme=scheme); ok, _ = verify_proof(pf, mlog.rounds, scheme=scheme, model_after=mu["model"]); tp = time.time() - tp
            finish("no_dp", f, {"runtime_s": td + tu + tp, "timings_s": {"defense": td, "unlearn": tu, "proof": tp}, "rejected": flagged, "dp": None, "verification_ok": ok,
                                **evaluate_mimir_model(mu["model"], f, ref, fclient)})
        if todo("no_verification"):
            t = time.time(); r = run_proposed(cfl, [f], EPS, base="mimir", trained=mi, update_log=mlog, scheme=scheme, dp_config=dpc, make_proof=False, defense_config=RECORD_ONLY); dt = time.time() - t
            finish("no_verification", f, {"defense_flagged": r["defense_report"]["requests"][f]["flagged"], "runtime_s": dt, "timings_s": r["timings_s"], "rejected": r["rejected"], "dp": r["dp"] and {k: r["dp"][k] for k in ("epsilon_spent", "noise_multiplier", "steps_taken")},
                                          **evaluate_mimir_model(r["model"], f, ref, fclient)})
        if todo("no_defense"):
            t = time.time(); r = run_proposed(cfl, [f], EPS, base="mimir", trained=mi, update_log=mlog, scheme=scheme, dp_config=dpc, defense_config=DefenseConfig(policy="off")); dt = time.time() - t
            rec = {"runtime_s": dt, "timings_s": r["timings_s"], "rejected": False, "dp": {k: r["dp"][k] for k in ("epsilon_spent", "noise_multiplier", "steps_taken")},
                   "verification_ok": r["verification"]["ok"], "clean_request_flagged_by_defense": r["defense_report"]["requests"][f]["flagged"], **evaluate_mimir_model(r["model"], f, ref, fclient)}
            if not a.no_poisoned:
                pm, plog, _, npois = poisoned_mimir(cfl, f, 0.5); ret = [c for c in pm["clients"] if c.id != f]
                on = run_proposed(cfl, [f], EPS, base="mimir", trained=pm, update_log=plog, scheme=None, make_proof=False, dp_config=dpc)
                off = run_proposed(cfl, [f], EPS, base="mimir", trained=pm, update_log=plog, scheme=None, make_proof=False, dp_config=dpc, defense_config=DefenseConfig(policy="off"))
                rec["poisoned"] = {"n_poisoned": npois, "before_unlearning": backdoor_eval_mimir(pm["model"], ret),
                                   "defense_on": {"rejected": on["rejected"], "score": on["defense_report"]["requests"][f]["score"], **backdoor_eval_mimir(on["model"], ret)},
                                   "defense_off": {"rejected": off["rejected"], **backdoor_eval_mimir(off["model"], ret)}}
            finish("no_defense", f, rec)
        if todo("dp_only_fedavg"):
            t = time.time(); d = dp_federaser(cfl, [f], fa, EPS, seed=seed); dt = time.time() - t
            unfreeze(fa["model"], d["model"]); fa["model"].eval()
            diverged = any(not torch.isfinite(p).all().item() for p in d["model"].parameters())
            rec = {"runtime_s": dt, "dp": {k: d[k] for k in ("epsilon_spent", "noise_multiplier")}, "accuracy": evaluate_models(d["model"], clients, f, False), "diverged_to_nan": diverged}
            rec["attacks"] = {"skipped": "model weights are NaN/inf (noise destroyed the model)"} if diverged else run_attack_suite(attacks, fa["model"], d["model"], fclient, fa["updates"], seed=seed)
            finish("dp_only_fedavg", f, rec)
    except Exception:
        print("FAILED ablation for forget client", f); traceback.print_exc()
print(f"[{cfg['name']} seed {seed}] ablations finished. Results under {base}")
