"""Main experiment runner.

  python -I scripts/run_experiment.py --config configs/femnist.yaml --seed 42 [--gpu]
         [--methods retrain,federaser,proposed,mimir_retrain,mimir,proposed_mimir] [--attacks fuia,mia,trojan]
         [--forget 0,1,2] [--rounds N --clients N --local-epochs N --lr X --epsilons 0.1,1,10] [--out results]

Per seed: trains FedAvg and Mimir once (cached under checkpoints/<config>/seed_<seed>/), then for every forget
client runs Retrain, FedEraser, Mimir retrain (reference for the personalized methods; the forgotten client gets the
mean retained descriptor), Mimir unlearning, the proposed method on FedEraser and, as a hard case, on Mimir
(one run per epsilon each), attacks every unlearned model and writes results/<config>/seed_<seed>/<method>/forget<id>[_eps<e>].json.
Every finished job is skipped on a re-run (resume after a Colab timeout). FedEraser needs every stored
client update of the FedAvg run in memory/disk: rounds x selected clients x model size (about 13 GB for the
FEMNIST config); use a high-RAM runtime or a smaller --rounds.
--gpu puts the models on CUDA (data stays on the CPU and is moved per forward pass, see src/device.py). EXPERIMENTAL:
not testable on the CPU-only machine used for development.
"""
import argparse, json, os, sys, time, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch
from torch.utils.data import DataLoader
from src.fl import seed_everything
from src.baselines.common import build_world
from src.baselines.retrain import run_retrain
from src.baselines.federaser import run_federaser
from src.baselines.mimir import run_mimir
from src.baselines.mimir_unlearn import run_mimir_unlearn
from src.proposed.framework import run_proposed, log_from_fedavg, train_with_log
from src.proposed.verify import PedersenScheme
from src.proposed.dp_unlearn import DPUnlearnConfig
from src.proposed.defense import DefenseConfig
from src.attacks.trojan import run_trojan_attack, poison_dataset, _eval_plain
from src.experiments.common import *

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--gpu", action="store_true"); ap.add_argument("--out", default="results")
ap.add_argument("--methods", default="retrain,federaser,proposed,mimir_retrain,mimir,proposed_mimir"); ap.add_argument("--attacks", default=None)
ap.add_argument("--forget", default=None); ap.add_argument("--epsilons", default=None)
ap.add_argument("--rounds", type=int); ap.add_argument("--clients", type=int); ap.add_argument("--local-epochs", type=int)
ap.add_argument("--lr", type=float); ap.add_argument("--tag", default="")
a = ap.parse_args()
ov = {"num_rounds": a.rounds, "num_clients": a.clients, "local_epochs": a.local_epochs, "lr": a.lr}
if a.forget: ov["forget_clients"] = [int(v) for v in a.forget.split(",")]
if a.epsilons: ov["dp_epsilons"] = [float(v) for v in a.epsilons.split(",")]
if a.attacks: ov["attacks"] = a.attacks.split(",")
cfg = load_config(a.config, ov); methods = a.methods.split(","); attacks = cfg["attacks"]
setup_device(a.gpu); seed = a.seed
cfl = fl_config(cfg, seed, tag=a.tag or f"_seed{seed}")
base = os.path.join(a.out, cfg["name"], f"seed_{seed}"); ck = os.path.join("checkpoints", cfg["name"], f"seed_{seed}_r{cfg['num_rounds']}_c{cfg['num_clients']}_e{cfg['local_epochs']}_lr{cfg['lr']}{a.tag}")
forget_list = [f for f in cfg["forget_clients"] if f < cfg["num_clients"]]
seed_everything(seed)
try:
    world = build_world(cfl)
except RuntimeError as e:
    print(f"WARNING: {e}. Skipping {cfg['name']} (dataset not available)."); sys.exit(0)
clients, gtest, info = world
meta = {"config_name": cfg["name"], "seed": seed, "fl_config": cfl.as_dict(), "attacks": attacks}


def done(method, fname): return os.path.exists(os.path.join(base, method, fname + ".json"))


def finish(method, fname, record):
    record.update(method=method, seed=seed, config_name=cfg["name"], fl_config=cfl.as_dict())
    if method != "trojan":
        for ref, key in (("retrain", "distance_to_retrain"), ("mimir_retrain", "distance_to_mimir_retrain")):
            path = os.path.join(base, ref, f"forget{record['forget_client']}.json")
            other = record["accuracy"] if method == ref else (json.load(open(path))["accuracy"] if os.path.exists(path) else None)
            record[key] = None if other is None else abs(record["accuracy"]["acc_forgotten"] - other["acc_forgotten"])
    save_json(os.path.join(base, method, fname + ".json"), record); print(one_line(f"[{cfg['name']} s{seed}] {method}/{fname}", record), flush=True)


need_fedavg = any(m in methods for m in ("retrain", "federaser", "proposed"))
need_mimir = any(m in methods for m in ("mimir_retrain", "mimir", "proposed_mimir"))
if need_fedavg:
    fa = get_fedavg(cfl, world, ck); fa_pl = fa["model"]; fa_pl.eval()
if "proposed" in methods:
    fscheme = PedersenScheme(); flog = log_from_fedavg(fa, fscheme)
if need_mimir:
    mi, mlog, scheme = get_mimir(cfl, world, ck); mi["model"].eval()
for f in forget_list:
    fclient = [c for c in clients if c.id == f][0]
    if "retrain" in methods and not done("retrain", f"forget{f}"):
        try:
            t = time.time(); rt = run_retrain(cfl, [f], world=world); dt = time.time() - t
            att = run_attack_suite([x for x in attacks if x != "trojan"], fa_pl, rt["model"], fclient, fa["updates"], seed=seed)
            finish("retrain", f"forget{f}", {"forget_client": f, "runtime_s": dt, "accuracy": evaluate_models(rt["model"], clients, f, False), "accuracy_before": evaluate_models(fa_pl, clients, f, False), "attacks": att})
        except Exception: print("FAILED retrain", f); traceback.print_exc()
    if "federaser" in methods and not done("federaser", f"forget{f}"):
        try:
            t = time.time(); fe = run_federaser(cfl, [f], fa); dt = time.time() - t
            att = run_attack_suite([x for x in attacks if x != "trojan"], fa_pl, fe["model"], fclient, fa["updates"], seed=seed)
            att["fuia_diff_only"] = run_attack_suite([x for x in attacks if x == "fuia"], fa_pl, fe["model"], fclient, None, seed=seed).get("fuia")
            finish("federaser", f"forget{f}", {"forget_client": f, "runtime_s": dt, "accuracy": evaluate_models(fe["model"], clients, f, False), "accuracy_before": evaluate_models(fa_pl, clients, f, False), "attacks": att})
        except Exception: print("FAILED federaser", f); traceback.print_exc()
    if "mimir_retrain" in methods and not done("mimir_retrain", f"forget{f}"):
        try:
            t = time.time(); mr = run_mimir(cfl, [f], world=world, name="mimir_retrain", save=False); dt = time.time() - t
            newcomer = MimirClient(f, DataLoader(fclient.train_ds, batch_size=cfl.batch_size), DataLoader(fclient.test_ds, batch_size=256),
                                   mr["model"].backbone.feat_dim, cfl.seed)
            # a client that never took part gets the mean retained descriptor (a zero one gives an unusable prompt)
            newcomer.descriptor = torch.stack([c.descriptor for c in mr["clients"]]).mean(0)
            for p in mi["model"].parameters(): p.requires_grad_(True)
            ref = [c for c in mi["clients"] if c.id != f][0]
            att = run_attack_suite([x for x in attacks if x != "trojan"], Plain(mi["model"], ref.descriptor), Plain(mr["model"], ref.descriptor), fclient, None, seed=seed)
            finish("mimir_retrain", f"forget{f}", {"forget_client": f, "runtime_s": dt, "accuracy": evaluate_models(mr["model"], mr["clients"] + [newcomer], f, True),
                                                   "accuracy_before": evaluate_models(mi["model"], mi["clients"], f, True), "attacks": att})
        except Exception: print("FAILED mimir_retrain", f); traceback.print_exc()
    if "mimir" in methods and not done("mimir", f"forget{f}"):
        try:
            t = time.time(); mu = run_mimir_unlearn(mi, [f], seed=seed); dt = time.time() - t
            for p in mi["model"].parameters(): p.requires_grad_(True)
            ref = [c for c in mi["clients"] if c.id != f][0]
            att = run_attack_suite([x for x in attacks if x != "trojan"], Plain(mi["model"], ref.descriptor), Plain(mu["model"], ref.descriptor), fclient, None, seed=seed)
            acc = evaluate_models(mu["model"], mi["clients"], f, True)
            finish("mimir", f"forget{f}", {"forget_client": f, "runtime_s": dt, "accuracy": acc, "accuracy_before": evaluate_models(mi["model"], mi["clients"], f, True), "attacks": att})
        except Exception: print("FAILED mimir", f); traceback.print_exc()
    if "proposed" in methods:
        for eps in cfg["dp_epsilons"]:
            fname = f"forget{f}_eps{eps}"
            if done("proposed", fname): continue
            try:
                t = time.time()
                res = run_proposed(cfl, [f], epsilon=eps, trained=fa, update_log=flog, scheme=fscheme, dp_config=DPUnlearnConfig(seed=seed, **cfg.get("dp", {})), defense_config=RECORD_ONLY)
                dt = time.time() - t
                for p in list(fa_pl.parameters()) + list(res["model"].parameters()): p.requires_grad_(True)
                att = run_attack_suite([x for x in attacks if x != "trojan"], fa_pl, res["model"], fclient, fa["updates"], seed=seed)
                att["fuia_diff_only"] = run_attack_suite([x for x in attacks if x == "fuia"], fa_pl, res["model"], fclient, None, seed=seed).get("fuia")
                dpi = {k: res["dp"][k] for k in ("epsilon_spent", "epsilon_target", "delta", "noise_multiplier", "steps_taken", "steps_planned", "budget_exhausted")}
                finish("proposed", fname, {"forget_client": f, "epsilon": eps, "base": "federaser", "runtime_s": dt, "rejected": res["rejected"], "dp": dpi,
                       "defense_flagged": res["defense_report"]["requests"][f]["flagged"],
                       "defense": res["defense_report"], "verification": res["verification"], "timings_s": res["timings_s"],
                       "accuracy": evaluate_models(res["model"], clients, f, False),
                       "accuracy_before": evaluate_models(fa_pl, clients, f, False), "attacks": att})
            except Exception: print("FAILED proposed", f, eps); traceback.print_exc()
    if "proposed_mimir" in methods:
        for eps in cfg["dp_epsilons"]:
            fname = f"forget{f}_eps{eps}"
            if done("proposed_mimir", fname): continue
            try:
                t = time.time()
                res = run_proposed(cfl, [f], epsilon=eps, base="mimir", trained=mi, update_log=mlog, scheme=scheme, dp_config=DPUnlearnConfig(seed=seed, **cfg.get("dp", {})), defense_config=RECORD_ONLY)
                dt = time.time() - t
                for p in mi["model"].parameters(): p.requires_grad_(True)
                for p in res["model"].parameters(): p.requires_grad_(True)
                ref = [c for c in mi["clients"] if c.id != f][0]
                att = run_attack_suite([x for x in attacks if x != "trojan"], Plain(mi["model"], ref.descriptor), Plain(res["model"], ref.descriptor), fclient, None, seed=seed)
                dpi = res["dp"] and {k: res["dp"][k] for k in ("epsilon_spent", "epsilon_target", "delta", "noise_multiplier", "steps_taken", "steps_planned", "budget_exhausted")}
                finish("proposed_mimir", fname, {"forget_client": f, "epsilon": eps, "runtime_s": dt, "rejected": res["rejected"], "dp": dpi,
                       "defense_flagged": res["defense_report"]["requests"][f]["flagged"],
                       "defense": res["defense_report"], "verification": res["verification"], "timings_s": res["timings_s"],
                       "accuracy": evaluate_models(res["model"], mi["clients"], f, True),
                       "accuracy_before": evaluate_models(mi["model"], mi["clients"], f, True), "attacks": att})
            except Exception: print("FAILED proposed", f, eps); traceback.print_exc()
    if "trojan" in attacks and not done("trojan", f"forget{f}"):
        try:
            t = time.time()
            pr, ts = cfg.get("poison_rate", 0.5), cfg.get("trigger_size", 6)
            rec = run_trojan_attack(cfl, malicious_id=f, poison_rate=pr, target_label=0, trigger_size=ts)
            pworld = build_world(cfl)
            m0 = [c for c in pworld[0] if c.id == f][0]
            m0.train_ds, pidx = poison_dataset(m0.train_ds, 0, pr, cfl.seed, ts); m0.num_samples = len(m0.train_ds)
            pm, plog, _ = train_with_log(cfl, world=pworld, use_pedersen=False)
            ret = [c for c in pm["clients"] if c.id != f]
            ev = lambda m: dict(zip(("clean_acc", "backdoor_sr"), _eval_plain(m, ret, 0, ts)))
            eps = cfg["dp_epsilons"][-1]
            b = ev(pm["model"])
            rec["proposed"] = {"n_poisoned": int(len(pidx)), "base": "federaser", "epsilon": eps, "before_unlearning": b}
            for tag, key, dcfg in (("Proposed (defense on)", "defense_on", None), ("Proposed (defense off)", "defense_off", DefenseConfig(policy="off"))):
                out = run_proposed(cfl, [f], epsilon=eps, trained=pm, update_log=plog, scheme=None, make_proof=False, defense_config=dcfg)
                r_ = rec["proposed"][key] = {"rejected": out["rejected"], "report": out["defense_report"], **ev(out["model"])}
                rec["rows"].append({"method": tag, "clean_before": b["clean_acc"], "asr_before": b["backdoor_sr"],
                                    "clean_after": r_["clean_acc"], "asr_after": r_["backdoor_sr"], "rejected": r_["rejected"]})
            rec.update(forget_client=f, runtime_s=time.time() - t, accuracy={}, attacks={})
            finish("trojan", f"forget{f}", rec)
        except Exception: print("FAILED trojan", f); traceback.print_exc()
print(f"[{cfg['name']} seed {seed}] finished. Results under {base}")
