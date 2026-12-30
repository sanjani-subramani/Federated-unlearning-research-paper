"""Shared helpers of the experiment runner and the ablation runner."""
import json, math, os, time
import numpy as np
import torch, torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from ..fl import FLConfig, seed_everything
from ..device import set_device, to_device
from ..baselines.common import build_world, init_model, pooled_acc
from ..baselines.fedavg import run_fedavg
from ..baselines.mimir import run_mimir, MimirClient, MimirServer
from ..models import PromptedModel
from ..attacks.fuia import run_fuia, FUIAConfig
from ..attacks.mia import run_mia, run_paired_mia, MIAConfig
from ..proposed.update_log import UpdateLog
from ..proposed.verify import PedersenScheme
from ..proposed.defense import DefenseConfig

# Clean forget requests: the defense scores the request and its verdict is stored, but unlearning still runs, so
# that the DP budget can be measured. A rejection would return the untouched model (identical for every epsilon).
# The defense is enforced only in the poisoned-client experiments.
RECORD_ONLY = DefenseConfig(policy="off")


def load_config(path, overrides=None):
    cfg = yaml.safe_load(open(path)); cfg["name"] = os.path.splitext(os.path.basename(path))[0]
    for k, v in (overrides or {}).items():
        if v is not None: cfg[k] = v
    return cfg


def fl_config(cfg, seed, tag=""):
    return FLConfig(dataset=cfg["dataset"], num_rounds=cfg["num_rounds"], num_clients=cfg["num_clients"],
                    frac_selected=cfg["frac_selected"], local_epochs=cfg["local_epochs"], lr=cfg["lr"],
                    batch_size=cfg["batch_size"], seed=seed, alpha=cfg.get("alpha"),
                    checkpoint_dir=os.path.join("checkpoints", cfg["name"]), tag=tag or f"_seed{seed}")


def setup_device(gpu):
    if gpu and torch.cuda.is_available():
        set_device("cuda"); print("device: cuda (EXPERIMENTAL path: never run on this CPU-only machine)")
    else:
        if gpu: print("WARNING: --gpu given but CUDA is not available; running on CPU")
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))


def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)): return None
    if isinstance(o, (str, int, float, bool)) or o is None: return o
    return str(o)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(jsonable(obj), open(path, "w"), indent=1)


# ------------------------------------------------------------------ cached training (resume after Colab timeouts)
def get_fedavg(cfg_fl, world, ck):
    path = os.path.join(ck, "fedavg.pt")
    if os.path.exists(path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        res = run_fedavg_stub(cfg_fl, world); res["model"].load_state_dict(d["model"])
        res.update(history=d["history"], updates=d["updates"], init_state=d["init_state"], train_time_s=d["train_time_s"])
        print(f"[cache] loaded FedAvg from {path}"); return res
    t = time.time(); res = run_fedavg(cfg_fl, world=world, name="fedavg", save=False); res["train_time_s"] = time.time() - t
    os.makedirs(ck, exist_ok=True)
    torch.save({"model": res["model"].state_dict(), "history": res["history"], "updates": res["updates"],
                "init_state": res["init_state"], "train_time_s": res["train_time_s"]}, path)
    return res


def run_fedavg_stub(cfg_fl, world):
    clients, gtest, info = world
    return {"model": init_model(cfg_fl, info), "clients": clients, "global_test": gtest, "info": info, "config": cfg_fl.as_dict()}


def get_mimir(cfg_fl, world, ck, pedersen=True):
    path = os.path.join(ck, "mimir_v2.pt")      # v2: descriptor enters the prompt additively
    if os.path.exists(path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        clients, gtest, info = world
        model = PromptedModel(init_model(cfg_fl, info)); model.load_state_dict(d["model"])
        mc = []
        for c in clients:
            m = MimirClient(c.id, DataLoader(c.train_ds, batch_size=cfg_fl.batch_size), DataLoader(c.test_ds, batch_size=256), model.backbone.feat_dim, cfg_fl.seed)
            m.descriptor = d["descriptors"][c.id]; mc.append(m)
        scheme = PedersenScheme(master_key=d["master_key"]) if pedersen else None
        log = UpdateLog(store_full=False, scheme=scheme); log.rounds = d["log_rounds"]
        print(f"[cache] loaded Mimir from {path}")
        return {"model": model, "clients": mc, "history": d["history"], "update_log": log, "info": info, "global_test": gtest,
                "train_time_s": d["train_time_s"]}, log, scheme
    scheme = PedersenScheme() if pedersen else None
    log = UpdateLog(store_full=False, scheme=scheme)
    t = time.time(); res = run_mimir(cfg_fl, world=world, name="mimir", save=False, update_log=log); res["train_time_s"] = time.time() - t
    os.makedirs(ck, exist_ok=True)
    torch.save({"model": res["model"].state_dict(), "descriptors": {c.id: c.descriptor for c in res["clients"]},
                "history": res["history"], "log_rounds": log.rounds, "master_key": scheme.master_key if scheme else None,
                "train_time_s": res["train_time_s"]}, path)
    return res, log, scheme


# ------------------------------------------------------------------ evaluation
class Plain(nn.Module):
    """Attacker's view of a personalized model: queried with a fixed (retained) client's descriptor."""
    def __init__(self, m, d): super().__init__(); self.m, self.d = m, d
    def forward(self, x): return self.m(x, self.d)


def acc_plain(model, clients):
    model.eval(); return pooled_acc(lambda x: model(x), clients) if clients else float("nan")


def acc_mimir(model, clients):
    model.eval(); c = n = 0
    with torch.no_grad():
        for cl in clients:
            for x, y in cl.test_loader:
                x, y = to_device(model, x, y)
                c += (model(x, cl.descriptor).argmax(1) == y).sum().item(); n += len(y)
    return c / n if n else float("nan")


def evaluate_models(model, clients, forget_id, personalized, gtest=None):
    f = acc_mimir if personalized else acc_plain
    rem = [c for c in clients if c.id != forget_id]; fgt = [c for c in clients if c.id == forget_id]
    out = {"acc_remaining": f(model, rem), "acc_forgotten": f(model, fgt)}
    out["acc_all_clients"] = f(model, clients)
    return out


def run_attack_suite(attacks, before, after, forget_client, fedavg_updates=None, ref_client=None, seed=42, fuia_steps=300):
    """`before`/`after`: modules x -> logits (use Plain(...) for personalized models). Returns {attack: result}."""
    out = {}
    x_all, y_all = forget_client.train_ds.tensors
    mk = lambda ds: DataLoader(ds, batch_size=256)
    if "mia" in attacks:
        mc = MIAConfig(seed=seed)
        try:
            out["mia"] = {"single_after": run_mia(after, mk(forget_client.train_ds), mk(forget_client.test_ds), mc),
                          "paired": run_paired_mia(before, after, mk(forget_client.train_ds), mk(forget_client.test_ds), mc)}
        except Exception as e: out["mia"] = {"error": f"{type(e).__name__}: {e}"}
    if "fuia" in attacks:
        if x_all.ndim != 4:
            out["fuia"] = {"skipped": "FUIA reconstructs images; this dataset is tabular"}
        else:
            try:
                orig = x_all[:1] * 0.5 + 0.5; lab = y_all[:1]; shape = tuple(orig.shape[1:])
                for p in list(before.parameters()) + list(after.parameters()): p.requires_grad_(True)
                kw = {"round_records": fedavg_updates, "client_id": forget_client.id} if fedavg_updates is not None else {}
                r = run_fuia(before, after, shape, FUIAConfig(steps=fuia_steps, seed=seed), labels=lab, originals=orig, **kw)
                out["fuia"] = {"final_cos": r["final_cos"], **r["metrics"], "used_clean_gradient": bool(kw)}
            except Exception as e: out["fuia"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def one_line(tag, d):
    a = d.get("accuracy", {}); at = d.get("attacks", {})
    dist = d.get("distance_to_retrain"); dm = d.get("distance_to_mimir_retrain")
    m = at.get("mia", {}).get("paired", {}) if isinstance(at.get("mia"), dict) else {}
    fu = at.get("fuia", {}) if isinstance(at.get("fuia"), dict) else {}
    g = lambda v: "n/a" if v is None else f"{v:.4f}"
    return (f"{tag}: acc_rem={g(a.get('acc_remaining'))} acc_forgot={g(a.get('acc_forgotten'))} "
            f"dist_retrain={g(dist) if dist is not None else 'n/a'} dist_mimir_retrain={g(dm) if dm is not None else 'n/a'} "
            f"time={d.get('runtime_s', float('nan')):.1f}s mia_paired_acc={g(m.get('accuracy'))} fuia_psnr={g(fu.get('psnr'))}"
            + (f" eps_spent={d['dp']['epsilon_spent']:.3f}" if d.get("dp") else "")
            + (" defense=WOULD_REJECT" if d.get("defense_flagged") else "")
            + (" REJECTED(no unlearning)" if d.get("rejected") is True else ""))


# ------------------------------------------------------------------ poisoned-client scenario (backdoor / malicious request)
def poisoned_mimir(cfg_fl, malicious_id, poison_rate=0.5, target_label=0, trigger_size=6, pedersen=False):
    from ..attacks.trojan import poison_dataset
    from ..proposed.framework import train_with_log
    world = build_world(cfg_fl)
    m0 = [c for c in world[0] if c.id == malicious_id][0]
    m0.train_ds, idx = poison_dataset(m0.train_ds, target_label, poison_rate, cfg_fl.seed, trigger_size)
    m0.num_samples = len(m0.train_ds)
    trained, log, scheme = train_with_log(cfg_fl, world=world, use_pedersen=pedersen, base="mimir")
    return trained, log, scheme, int(len(idx))


def backdoor_eval_mimir(model, clients, target_label=0, trigger_size=6):
    from ..attacks.trojan import _eval_mimir
    acc, sr = _eval_mimir(model, clients, target_label, trigger_size); return {"clean_acc": acc, "backdoor_sr": sr}
