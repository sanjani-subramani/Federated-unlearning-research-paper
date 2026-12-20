"""Verify the client splits in data/splits (they are committed to git); regenerate them with the Phase 1
scripts (same seed 42) if any file is missing or invalid."""
import json, os, runpy, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np


def ok():
    try:
        m = json.load(open("data/splits/femnist_clients.json"))
        if len(m["writer_ids"]) != 100: return False
        for name in ("cifar10", "fmnist"):
            for al in (0.01, 0.1, 0.5):
                sp = json.load(open(f"data/splits/{name}_dirichlet_alpha{al}.json"))["client_indices"]
                allidx = np.concatenate([np.array(p) for p in sp])
                if len(sp) != 10 or len(np.unique(allidx)) != len(allidx): return False
        return True
    except Exception as e:
        print("split check failed:", type(e).__name__, e); return False


if ok():
    print("splits present and valid (not regenerated)")
else:
    print("regenerating splits with the Phase 1 scripts (seed 42)")
    os.makedirs("data/splits", exist_ok=True); os.makedirs("results/phase1", exist_ok=True)
    runpy.run_path("src/prepare_femnist.py"); runpy.run_path("src/prepare_dirichlet.py")
    assert ok(), "splits are still invalid after regeneration"
print("splits OK")
