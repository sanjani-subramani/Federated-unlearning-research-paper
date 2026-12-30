"""False-positive rate and detection of the malicious-request defense.

  python -I scripts/eval_defense.py [--clients 50 --rounds 80 --local-epochs 2 --lr 0.1 --poisoned 0,1,2,3]

Trains Mimir once with honest clients and once per poisoned client (50% of its data triggered and relabelled),
then screens every client of every run with the default DefenseConfig. The thresholds were chosen using poisoned
clients 0 and 1; clients 2 and 3 are the held-out check. Also reports the backdoor success rate, to show whether
the poisoning actually took. Writes results/defense_eval/seed_<seed>.json.
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.baselines.common import build_world
from src.proposed.defense import detect_malicious, DefenseConfig
from src.proposed.framework import train_with_log
from src.experiments.common import load_config, fl_config, setup_device, save_json, poisoned_mimir, backdoor_eval_mimir

ap = argparse.ArgumentParser()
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


trained, log, _ = train_with_log(cfl, world=build_world(cfl), use_pedersen=False)
report = {"fl_config": cfl.as_dict(), "defense": vars(DefenseConfig()), "honest_run": screen(log, trained["clients"]), "poisoned_runs": []}
for mid in [int(v) for v in a.poisoned.split(",")]:
    pm, plog, _, npois = poisoned_mimir(cfl, mid, 0.5)
    ret = [c for c in pm["clients"] if c.id != mid]
    report["poisoned_runs"].append({"n_poisoned": npois, "backdoor": backdoor_eval_mimir(pm["model"], ret), **screen(plog, pm["clients"], mid)})
save_json(os.path.join(a.out, f"seed_{a.seed}.json"), report)
h = report["honest_run"]
print(f"honest run: {len(h['honest_flagged'])}/{h['honest_total']} honest clients flagged")
for r in report["poisoned_runs"]:
    print(f"poisoned client {r['poisoned_client']}: detected={r['detected']} score={r['poisoned_score']:.2f} | "
          f"other clients flagged {len(r['honest_flagged'])}/{r['honest_total']} | backdoor success {r['backdoor']['backdoor_sr']:.4f}")
