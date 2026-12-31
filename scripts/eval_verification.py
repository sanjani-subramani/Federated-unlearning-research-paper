"""Tamper tests and limits of the verification layer (hash chain + Pedersen commitments) on the FedEraser base.

  python -I scripts/eval_verification.py

Trains a small logged FedAvg run (FEMNIST, 5 clients, 3 rounds, seed 42), unlearns client 0 with the noise-free
calibrated replay, builds the proof, and then verifies altered copies. In every altered case that edits the proof,
the proof's own hash is recomputed, so detection has to come from the other checks. Two further cases record what
the proof does NOT catch. Writes results/verification/seed_<seed>.json.
"""
import argparse, copy, hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch
from src.baselines.common import build_world
from src.proposed.dp_plain import dp_federaser
from src.proposed.framework import train_with_log
from src.proposed.verify import generate_proof, verify_proof
from src.experiments.common import load_config, fl_config, setup_device, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/femnist_backdoor.yaml"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--out", default="results/verification")
a = ap.parse_args()
setup_device(False)
cfl = fl_config(load_config(a.config, {"num_rounds": a.rounds, "local_epochs": 1}), a.seed, "_verify")

t0 = time.time(); trained, log, scheme = train_with_log(cfl, world=build_world(cfl)); train_s = time.time() - t0
res = dp_federaser(cfl, [0], trained, None, seed=a.seed, clip_norm=10.0, noise_multiplier=0.0, add_noise=False)
before, after = trained["model"], res["model"]
t0 = time.time(); proof = generate_proof(before, after, log.rounds, [0], scheme=scheme, updates_getter=log.get_updates); gen_s = time.time() - t0
t0 = time.time(); ok, rep = verify_proof(proof, log.rounds, scheme=scheme, model_after=after, model_before=before); ver_s = time.time() - t0


def rehash(p):
    body = {k: v for k, v in p.items() if k != "proof_hash"}
    p["proof_hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    return p


def check(p=None, rounds=None, model_after=None):
    ok_, rep_ = verify_proof(p or proof, rounds or log.rounds, scheme=scheme, model_after=model_after or after, model_before=before)
    return {"accepted": ok_, "failed_checks": [k for k, v in rep_.items() if not v]}


def perturbed(model, eps=1e-3):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for q in m.parameters(): q.add_(eps * torch.randn_like(q))
    return m


tampered = {}
r = copy.deepcopy(log.rounds); r[1]["digest"][1] = "0" * 64; tampered["changed_update_digest"] = check(rounds=r)
r = copy.deepcopy(log.rounds); r[1]["commit"][1]["com"][0] = hex((int(r[1]["commit"][1]["com"][0], 16) * scheme.g) % scheme.p); tampered["changed_commitment"] = check(rounds=r)
r = copy.deepcopy(log.rounds); tampered["dropped_round"] = check(rounds=r[:-1])
p = copy.deepcopy(proof); p["pedersen"][1]["retained"] = [0] + p["pedersen"][1]["retained"]; tampered["forgotten_client_in_aggregate"] = check(rehash(p))
p = copy.deepcopy(proof); p["pedersen"][1]["X"][0] += 1; tampered["wrong_aggregate"] = check(rehash(p))
p = copy.deepcopy(proof); p["model_after_hash"] = "0" * 64; tampered["changed_model_hash"] = check(rehash(p))
tampered["swapped_model"] = check(model_after=perturbed(after))

torch.manual_seed(a.seed)
not_caught = {}
# 1) no unlearning at all: the server releases a slightly perturbed copy of the ORIGINAL model with an honest-looking proof
fake = perturbed(before, 1e-6)
p = generate_proof(before, fake, log.rounds, [0], scheme=scheme, updates_getter=log.get_updates)
not_caught["no_unlearning_perturbed_original"] = check(p, model_after=fake)
# 2) history rewritten BEFORE any chain head was published: the proof built on the rewritten log verifies against it
r = copy.deepcopy(log.rounds); r[1]["digest"][1] = "0" * 64
p = generate_proof(before, after, r, [0], scheme=scheme, updates_getter=log.get_updates)
not_caught["log_rewritten_before_publication"] = check(p, rounds=r)

out = {"seed": a.seed, "fl_config": cfl.as_dict(), "honest_proof": {"accepted": ok, "checks": rep},
       "tampered": tampered, "not_caught": not_caught,
       "timings_s": {"train_with_log": train_s, "proof_generation": gen_s, "proof_verification": ver_s}}
save_json(os.path.join(a.out, f"seed_{a.seed}.json"), out)
print("honest proof accepted:", ok)
for name, group in (("tampered", tampered), ("not caught", not_caught)):
    for k, v in group.items(): print(f"{name}: {k}: accepted={v['accepted']} failed={v['failed_checks']}")
