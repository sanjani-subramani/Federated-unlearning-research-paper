"""Unified proposed framework: defense check -> DP-certified unlearning -> verifiable proof.

Base unlearner (`base`): "federaser" (default; DP-certified calibrated replay on a FedAvg model, see dp_plain.py)
or "mimir" (DP data-free distillation on a Mimir model, see dp_unlearn.py; kept as a studied hard case, where
unlearning is unstable). The defense and the proof are the same for both.
"""
import copy, time
from ..fl import apply_model_diff
from .update_log import UpdateLog
from .defense import DefenseConfig, run_defended_unlearn
from .dp_unlearn import DPUnlearnConfig
from .dp_plain import dp_federaser
from .verify import PedersenScheme, generate_proof, verify_proof


def train_with_log(config, world=None, use_pedersen=True, name="proposed", save=False, base="federaser"):
    """Train the base model while logging every round's updates (statistics, digests, optional Pedersen commitments)."""
    from ..baselines.fedavg import run_fedavg
    from ..baselines.mimir import run_mimir
    scheme = PedersenScheme() if use_pedersen else None
    log = UpdateLog(scheme=scheme)
    trained = {"federaser": run_fedavg, "mimir": run_mimir}[base](config, world=world, name=name, save=save, update_log=log)
    return trained, log, scheme


def log_from_fedavg(fedavg, scheme=None):
    """Rebuild the round log from a stored FedAvg run (replays the aggregation to get each round's model hash)."""
    model = copy.deepcopy(fedavg["model"]); model.load_state_dict(fedavg["init_state"])
    log = UpdateLog(scheme=scheme)
    for t, rec in enumerate(fedavg["updates"]):
        w = {c: rec["weights"][c] for c in rec["selected"]}; total = sum(w.values())
        avg = {k: sum(w[c] / total * rec["updates"][c][k] for c in rec["selected"]) for k in rec["updates"][rec["selected"][0]]}
        model.load_state_dict(apply_model_diff(model, avg))
        log.add_round(t, {c: rec["updates"][c] for c in rec["selected"]}, rec["weights"], model)
    return log


def _federaser_unlearner(config):
    def unlearn(trained, ids, epsilon, delta, dp_config):
        c = dp_config or DPUnlearnConfig()
        return dp_federaser(config, ids, trained, epsilon, delta, clip_norm=c.fed_clip_norm, seed=c.seed,
                            noise_multiplier=c.noise_multiplier, add_noise=c.add_noise)
    return unlearn


def run_proposed(config, forget_client_ids, epsilon=10.0, delta=1e-5, trained=None, update_log=None, scheme=None,
                 defense_config=None, dp_config=None, make_proof=True, world=None, base="federaser"):
    """If `trained`/`update_log` are not given, the base model is trained (and logged) first with `config`.
    Returns dict: model (unlearned model, or the ORIGINAL model if the request was rejected), rejected,
    defense_report, proof, verification, epsilon_spent, delta, dp (full DP result), timings (seconds)."""
    tm = {}
    if trained is None or update_log is None:
        t0 = time.time(); trained, update_log, scheme = train_with_log(config, world=world, base=base); tm["train_with_log"] = time.time() - t0
    ids = list(forget_client_ids)
    t0 = time.time()
    res, report = run_defended_unlearn(trained, ids, update_log, epsilon, delta, dp_config, defense_config,
                                       unlearn=_federaser_unlearner(config) if base == "federaser" else None)
    tm["defense_plus_unlearn"] = time.time() - t0
    out = {"rejected": report["rejected"], "defense_report": report, "proof": None, "verification": None,
           "epsilon_spent": 0.0, "delta": delta, "timings_s": tm}
    if report["rejected"]:
        out.update(model=trained["model"], dp=None, warning=report["warning"]); return out
    out.update(model=res["model"], dp=res, epsilon_spent=res["epsilon_spent"])
    tm["dp_unlearn_only"] = res["runtime_s"]
    if make_proof:
        t0 = time.time()
        dp = {k: res[k] for k in ("epsilon_spent", "epsilon_target", "delta", "noise_multiplier", "steps_taken", "budget_exhausted")}
        out["proof"] = generate_proof(trained["model"], res["model"], update_log.rounds, ids, scheme=scheme,
                                      updates_getter=update_log.get_updates if (scheme and update_log.store_full) else None, dp=dp)
        tm["proof_gen"] = time.time() - t0; t0 = time.time()
        ok, rep = verify_proof(out["proof"], update_log.rounds, scheme=scheme, model_after=res["model"], model_before=trained["model"])
        tm["proof_verify"] = time.time() - t0
        out["verification"] = {"ok": ok, **rep}
    return out
