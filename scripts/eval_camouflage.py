"""Test the request screen against an unlearning-as-attack (src/attacks/camouflage.py).

  python -I scripts/eval_camouflage.py --setting five      (5 clients, 10 rounds; every client as the attacker)
  python -I scripts/eval_camouflage.py --setting fifty     (50 clients, 80 rounds; clients 0-3 as the attacker)

For each attacker, mode and camouflage ratio: train FedAvg with poison + camouflage, then honour the request
"forget my camouflage samples" with (a) FedEraser-style calibrated replay, (b) the proposed noise-free replay
and (c) retraining from scratch. Controls: the replay with nothing removed, and removing the whole client.
Backdoor success (ASR) is measured on the triggered test images of the OTHER clients.
The screen runs with its DEFAULT settings on the training log; nothing is tuned here. Screen on: a rejected request
leaves the trained model, so the ASR is the "before" value; an accepted one gives the "after" value.
Every cell of the grid is run and written. Writes results/camouflage/<setting>_seed<seed>.json after each run.
"""
import argparse, json, os, sys, time, contextlib, io
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.baselines.common import build_world
from src.baselines.fedavg import run_fedavg
from src.baselines.federaser import run_federaser
from src.attacks.camouflage import camouflage_dataset
from src.attacks.trojan import _eval_plain
from src.proposed.defense import detect_malicious, DefenseConfig
from src.proposed.dp_plain import dp_federaser
from src.proposed.update_log import UpdateLog
from src.experiments.common import load_config, fl_config, setup_device, save_json

SETTINGS = {"five": dict(over={}, attackers=[0, 1, 2, 3, 4], ratios=[1, 2]),
            "fifty": dict(over={"num_clients": 50, "num_rounds": 80, "local_epochs": 2, "lr": 0.1, "frac_selected": 0.1},
                          attackers=[0, 1, 2, 3], ratios=[1])}
ap = argparse.ArgumentParser()
ap.add_argument("--setting", choices=tuple(SETTINGS), required=True); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--config", default="configs/femnist_backdoor.yaml"); ap.add_argument("--out", default="results/camouflage")
a = ap.parse_args()
setup_device(False)
S = SETTINGS[a.setting]
cfl = fl_config(load_config(a.config, S["over"]), a.seed, f"_camo_{a.setting}")
path = os.path.join(a.out, f"{a.setting}_seed{a.seed}.json")
quiet = lambda: contextlib.redirect_stdout(io.StringIO())


def train(world, exclude=()):
    log = UpdateLog(store_full=False)
    with quiet():
        res = run_fedavg(cfl, exclude, world=world, name="camo", save=False, update_log=log)
    return res, log


def screen(log, clients):
    out = {}
    for c in clients:
        flagged, score, reason = detect_malicious(c.id, log)
        out[c.id] = {"flagged": bool(flagged), "score": score, "reason": reason}
    return out


def measure(model, others):
    acc, sr = _eval_plain(model, others, 0, 6)
    return {"clean_acc": acc, "backdoor_sr": sr}


# honest run without any attack: the screen's verdict on every client, and the base rate of trigger -> target
world = build_world(cfl)
clean, clog = train(world)
out = {"setting": a.setting, "seed": a.seed, "fl_config": cfl.as_dict(), "defense": vars(DefenseConfig()),
       "honest_run": {"screen": screen(clog, clean["clients"]), **measure(clean["model"], clean["clients"])}, "runs": []}
save_json(path, out)

for attacker in S["attackers"]:
    for mode in ("append", "same_size"):
        for ratio in S["ratios"]:
            t0 = time.time()
            world = build_world(cfl)
            bad = [c for c in world[0] if c.id == attacker][0]
            n_orig = bad.num_samples
            with_camo, without_camo, n_p, n_c = camouflage_dataset(bad.train_ds, ratio, mode, 0, a.seed)
            bad.train_ds, bad.num_samples = with_camo, len(with_camo)
            trained, log = train(world)
            others = [c for c in trained["clients"] if c.id != attacker]
            rec = {"attacker": attacker, "mode": mode, "ratio": ratio, "n_original": n_orig, "n_train": len(with_camo),
                   "n_poison": n_p, "n_camouflage": n_c, "before": measure(trained["model"], others)}
            verdicts = screen(log, trained["clients"])
            rec["screen_attacker"] = verdicts[attacker]
            rec["honest_rejected"] = [i for i, v in verdicts.items() if i != attacker and v["flagged"]]
            rec["honest_total"] = len(others)

            def replays():
                with quiet():
                    fe = run_federaser(cfl, [], trained)["model"]
                    ours = dp_federaser(cfl, [], trained, None, seed=a.seed, clip_norm=10.0, noise_multiplier=0.0, add_noise=False)["model"]
                return {"federaser": measure(fe, others), "proposed_noise_free": measure(ours, others)}

            rec["control_replay_nothing_removed"] = replays()
            with quiet():
                wc = run_federaser(cfl, [attacker], trained)["model"]
            rec["control_whole_client_removed"] = measure(wc, others)
            bad.train_ds, bad.num_samples = without_camo, len(without_camo)     # honour the request
            rec["after"] = replays()
            rt, _ = train(world)
            rec["after"]["retrain"] = measure(rt["model"], others)
            rec["runtime_s"] = time.time() - t0
            out["runs"].append(rec); save_json(path, out)
            f = lambda m: m["backdoor_sr"]
            print(f"attacker {attacker} {mode} r={ratio}: ASR before {f(rec['before']):.3f} | after "
                  + " ".join(f"{k} {f(v):.3f}" for k, v in rec["after"].items())
                  + f" | screen score {verdicts[attacker]['score']:.2f} rejected={verdicts[attacker]['flagged']}"
                  + f" | honest rejected {len(rec['honest_rejected'])}/{rec['honest_total']} ({rec['runtime_s']:.0f}s)", flush=True)
print("done", path)
