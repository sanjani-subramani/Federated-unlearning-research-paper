"""Unified proposed framework: defense check -> DP-certified unlearning -> verifiable proof."""
import time
from .update_log import UpdateLog
from .defense import DefenseConfig, run_defended_unlearn
from .dp_unlearn import DPUnlearnConfig
from .verify import PedersenScheme, generate_proof, verify_proof


def train_with_log(config, world=None, use_pedersen=True, name="mimir_proposed", save=False):
    """Train Mimir while logging every round's updates (statistics, digests, optional Pedersen commitments)."""
    from ..baselines.mimir import run_mimir
    scheme = PedersenScheme() if use_pedersen else None
    log = UpdateLog(scheme=scheme)
    trained = run_mimir(config, world=world, name=name, save=save, update_log=log)
    return trained, log, scheme


def run_proposed(config, forget_client_ids, epsilon=10.0, delta=1e-5, trained=None, update_log=None, scheme=None,
                 defense_config=None, dp_config=None, make_proof=True, world=None):
    """If `trained`/`update_log` are not given, Mimir is trained (and logged) first with `config`.
    Returns dict: model (unlearned model, or the ORIGINAL model if the request was rejected), rejected,
    defense_report, proof, verification, epsilon_spent, delta, dp (full DP result), timings (seconds)."""
    tm = {}
    if trained is None or update_log is None:
        t0 = time.time(); trained, update_log, scheme = train_with_log(config, world=world); tm["train_with_log"] = time.time() - t0
    ids = list(forget_client_ids)
    t0 = time.time()
    res, report = run_defended_unlearn(trained, ids, update_log, epsilon, delta, dp_config, defense_config)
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
