"""False-positive rate and detection of the malicious-request defense.

  python -I scripts/eval_defense.py [--base federaser|mimir] [--clients 50 --rounds 80 --local-epochs 2 --lr 0.1 --poisoned 0,1,2,3]

Trains the base model (FedAvg for the FedEraser base, the default, or Mimir) once with honest clients and once per poisoned client (50% of its data triggered and relabelled),
then screens every client of every run with the default DefenseConfig. The thresholds were chosen using poisoned
clients 0 and 1; clients 2 and 3 are the held-out check. Also reports the backdoor success rate, to show whether
the poisoning actually took. Writes results/defense_eval/seed_<seed>_fedavg.json (FedEraser base) or seed_<seed>.json (Mimir base).
The thresholds were chosen on Mimir logs, so on FedAvg logs none of the four poisoned clients was used for tuning.
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.baselines.common import build_world
from src.proposed.defense import detect_malicious, DefenseConfig
from src.proposed.framework import train_with_log
from src.attacks.trojan import poison_dataset, _eval_plain
from src.experiments.common import load_config, fl_config, setup_device, save_json, poisoned_mimir, backdoor_eval_mimir

ap = argparse.ArgumentParser()
ap.add_argument("--base", choices=("federaser", "mimir"), default="federaser")
ap.add_argument("--config", default="configs/femnist.yaml"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--gpu", action="store_true")
ap.add_argument("--clients", type=int, default=50); ap.add_argument("--rounds", type=int, default=80)
ap.add_argument("--local-epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=0.1)
ap.add_argument("--poisoned", default="0,1,2,3"); ap.add_argument("--out", default="results/defense_eval")
a = ap.parse_args()
setup_device(a.gpu)
cfl = fl_config(load_config(a.config, {"num_clients": a.clients, "num_rounds": a.rounds, "local_epochs": a.local_epochs, "lr": a.lr}), a.seed, "_defense")


def screen(log, clients, poisoned=None):
    res = {c.id: detect_malicious(c.id, log) for c in clients}
    honest = [i for i in res if i != poisoned]
    out = {"honest_flagged": [i for i in honest if res[i][0]], "honest_total": len(honest),
           "false_positive_rate": sum(res[i][0] for i in honest) / len(honest), "scores": {i: res[i][1] for i in res}}
    if poisoned is not None:
        out.update(poisoned_client=poisoned, detected=res[poisoned][0], poisoned_score=res[poisoned][1], reason=res[poisoned][2])
    return out


def poisoned(mid):
    """(trained, log, backdoor result on the other clients, number of poisoned samples)."""
    if a.base == "mimir":
        pm, plog, _, n = poisoned_mimir(cfl, mid, 0.5)
        return pm, plog, backdoor_eval_mimir(pm["model"], [c for c in pm["clients"] if c.id != mid]), n
    world = build_world(cfl)
    mal = [c for c in world[0] if c.id == mid][0]
    mal.train_ds, idx = poison_dataset(mal.train_ds, 0, 0.5, cfl.seed, 6); mal.num_samples = len(mal.train_ds)
    pm, plog, _ = train_with_log(cfl, world=world, use_pedersen=False)
    acc, sr = _eval_plain(pm["model"], [c for c in pm["clients"] if c.id != mid], 0, 6)
    return pm, plog, {"clean_acc": acc, "backdoor_sr": sr}, int(len(idx))


trained, log, _ = train_with_log(cfl, world=build_world(cfl), use_pedersen=False, base=a.base)
report = {"base": a.base, "fl_config": cfl.as_dict(), "defense": vars(DefenseConfig()), "honest_run": screen(log, trained["clients"]), "poisoned_runs": []}
for mid in [int(v) for v in a.poisoned.split(",")]:
    pm, plog, bd, npois = poisoned(mid)
    report["poisoned_runs"].append({"n_poisoned": npois, "backdoor": bd, **screen(plog, pm["clients"], mid)})
save_json(os.path.join(a.out, f"seed_{a.seed}{'' if a.base == 'mimir' else '_fedavg'}.json"), report)
h = report["honest_run"]
print(f"honest run: {len(h['honest_flagged'])}/{h['honest_total']} honest clients flagged")
for r in report["poisoned_runs"]:
    print(f"poisoned client {r['poisoned_client']}: detected={r['detected']} score={r['poisoned_score']:.2f} | "
          f"other clients flagged {len(r['honest_flagged'])}/{r['honest_total']} | backdoor success {r['backdoor']['backdoor_sr']:.4f}")
