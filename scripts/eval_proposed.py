"""Measure the proposed method on its FedEraser base, with and without the DP noise.

  python -I scripts/eval_proposed.py --scenario backdoor
  python -I scripts/eval_proposed.py --scenario clean --config configs/femnist.yaml --clients 50 --rounds 80 \\
         --local-epochs 2 --lr 0.1 --forget 0,1,2 --ck <checkpoint dir> --refs <results/femnist/seed_42>

backdoor: one client is poisoned, forgotten; backdoor success / clean accuracy on the retained clients.
clean: honest clients; accuracy and distance to retraining (needs cached fedavg.pt and retrain/ JSONs).
FUIA uses only the model difference (no logged updates), on several images of the forgotten client.
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch
from src.fl import seed_everything
from src.baselines.common import build_world
from src.baselines.federaser import run_federaser
from src.baselines.fedavg import run_fedavg
from src.baselines.retrain import run_retrain
from src.attacks.fuia import run_fuia, FUIAConfig
from src.attacks.trojan import poison_dataset, _eval_plain
from src.proposed.framework import run_proposed, train_with_log, log_from_fedavg
from src.proposed.dp_unlearn import DPUnlearnConfig
from src.proposed.defense import DefenseConfig, detect_malicious
from src.proposed.verify import PedersenScheme
from src.experiments.common import load_config, fl_config, setup_device, save_json, get_fedavg, evaluate_models

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", choices=("backdoor", "clean"), required=True)
ap.add_argument("--config", default="configs/femnist_backdoor.yaml"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--forget", default="0"); ap.add_argument("--ck"); ap.add_argument("--refs")
ap.add_argument("--clients", type=int); ap.add_argument("--rounds", type=int); ap.add_argument("--local-epochs", type=int); ap.add_argument("--lr", type=float)
ap.add_argument("--fuia-images", type=int, default=5); ap.add_argument("--clip", type=float, default=10.0); ap.add_argument("--out", default="results/proposed_federaser")
a = ap.parse_args()
cfg = load_config(a.config, {"num_clients": a.clients, "num_rounds": a.rounds, "local_epochs": a.local_epochs, "lr": a.lr})
setup_device(False); seed_everything(a.seed)
cfl = fl_config(cfg, a.seed, "_eval_proposed")
backdoor = a.scenario == "backdoor"
ts = cfg.get("trigger_size", 6)
# DP settings: target epsilon 10 (calibrated), then fixed smaller noise multipliers, then clipping only
VARIANTS = {"eps10": {}, "sigma0.1": {"noise_multiplier": 0.1}, "sigma0.01": {"noise_multiplier": 0.01},
            "sigma0.001": {"noise_multiplier": 0.001}, "clip_only": {"add_noise": False}}


def fuia(before, after, fclient):
    x, y = fclient.train_ds.tensors; vals = []
    for i in range(a.fuia_images):
        for p in list(before.parameters()) + list(after.parameters()): p.requires_grad_(True)
        orig = x[i:i + 1] * 0.5 + 0.5
        r = run_fuia(before, after, tuple(orig.shape[1:]), FUIAConfig(steps=300, seed=a.seed), labels=y[i:i + 1], originals=orig)
        vals.append(r["metrics"]["psnr"])
    return {"psnr_mean": sum(vals) / len(vals), "psnr_per_image": vals}


out = {"scenario": a.scenario, "seed": a.seed, "fl_config": cfl.as_dict(), "clip_norm": a.clip, "forget": {}}
for f in [int(v) for v in a.forget.split(",")]:
    world = build_world(cfl)
    if backdoor:
        mal = [c for c in world[0] if c.id == f][0]
        mal.train_ds, _ = poison_dataset(mal.train_ds, 0, cfg.get("poison_rate", 0.5), a.seed, ts); mal.num_samples = len(mal.train_ds)
        fa, log, scheme = train_with_log(cfl, world=world)
    else:
        fa = get_fedavg(cfl, world, a.ck); scheme = PedersenScheme(); log = log_from_fedavg(fa, scheme)
    fa["model"].eval()
    fclient = [c for c in fa["clients"] if c.id == f][0]; retained = [c for c in fa["clients"] if c.id != f]
    if backdoor:
        rt = run_retrain(cfl, [f], world=world)["model"]
        ref = evaluate_models(rt, fa["clients"], f, False)["acc_forgotten"]
    else:
        ref = json.load(open(os.path.join(a.refs, "retrain", f"forget{f}.json")))["accuracy"]["acc_forgotten"]

    def measure(model, with_fuia=True):
        model.eval(); m = evaluate_models(model, fa["clients"], f, False)
        m["distance_to_retrain"] = abs(m["acc_forgotten"] - ref)
        if backdoor: m["clean_acc"], m["backdoor_sr"] = _eval_plain(model, retained, 0, ts)
        if with_fuia: m["fuia"] = fuia(fa["model"], model, fclient)
        m["finite_weights"] = all(torch.isfinite(p).all().item() for p in model.parameters())
        return m

    rec = {"retrain_acc_forgotten": ref, "no_unlearning": measure(fa["model"], with_fuia=False)}
    if backdoor: rec["retrain"] = measure(rt)
    rec["federaser"] = measure(run_federaser(cfl, [f], fa)["model"])
    for name, kw in VARIANTS.items():
        r = run_proposed(cfl, [f], 10.0, trained=fa, update_log=log, scheme=scheme, defense_config=DefenseConfig(policy="off"),
                         dp_config=DPUnlearnConfig(seed=a.seed, fed_clip_norm=a.clip, **kw))
        rec[f"proposed_{name}"] = {**measure(r["model"]), "epsilon_spent": r["epsilon_spent"], "noise_multiplier": r["dp"]["noise_multiplier"],
                                   "verification": r["verification"]}
    # defense enforced: does the request go through?
    on = run_proposed(cfl, [f], 10.0, trained=fa, update_log=log, scheme=scheme, dp_config=DPUnlearnConfig(seed=a.seed, fed_clip_norm=a.clip, add_noise=False), make_proof=False)
    rec["defense"] = {"rejected": on["rejected"], "scores_all_clients": {c.id: detect_malicious(c.id, log)[1] for c in fa["clients"][:10]},
                      "flagged_clients": [c.id for c in fa["clients"] if detect_malicious(c.id, log)[0]], "forgotten_is_poisoned": backdoor}
    out["forget"][f] = rec
    for k, v in rec.items():
        if not isinstance(v, dict) or "acc_remaining" not in v: continue
        print(f"RESULT client {f} {k:20s} acc_rem={v['acc_remaining']:.4f} acc_forgot={v['acc_forgotten']:.4f} dist={v['distance_to_retrain']:.4f}"
              + (f" asr={v['backdoor_sr']:.4f} clean={v['clean_acc']:.4f}" if backdoor else "")
              + (f" fuia_psnr={v['fuia']['psnr_mean']:.2f}" if "fuia" in v else "")
              + (f" eps={v['epsilon_spent']:.3g} sigma={v['noise_multiplier']:.3g}" if v.get("epsilon_spent") is not None else "")
              + (f" proof_ok={v['verification']['ok']}" if v.get("verification") else ""), flush=True)
    print(f"DEFENSE client {f}: rejected={rec['defense']['rejected']} flagged={rec['defense']['flagged_clients']} scores={rec['defense']['scores_all_clients']}", flush=True)
    save_json(os.path.join(a.out, f"{a.scenario}_seed{a.seed}.json"), out)
