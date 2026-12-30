"""Aggregate results/<config>/... into LaTeX tables (results/tables) and PDF figures (results/figures).

  python -I scripts/aggregate_results.py [--results results] [--configs femnist,cifar10_alpha01]

Every number in a table/figure is read from the JSON files written by run_experiment.py / run_ablation.py.
Mean +- std is over seeds (each seed's value is first averaged over its forget clients); with a single seed
the std is shown as '--'. Missing entries are shown as '--'.
"""
import argparse, glob, json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--configs", default=None)
ap.add_argument("--tables", default=None); ap.add_argument("--figures", default=None)
a = ap.parse_args()
TAB = a.tables or os.path.join(a.results, "tables"); FIG = a.figures or os.path.join(a.results, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
COL = {"Retrain": "#4c78a8", "Mimir retrain": "#72b7b2", "FedEraser": "#f58518", "Mimir": "#54a24b", "Proposed": "#b279a2", "Proposed on Mimir": "#9d755d"}
NAMES = {"retrain": "Retrain", "federaser": "FedEraser", "mimir_retrain": "Mimir retrain", "mimir": "Mimir", "proposed_mimir": "Proposed on Mimir"}


def tex(s): return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
def load(p):
    try: return json.load(open(p))
    except Exception: return None
def dig(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d if isinstance(d, (int, float)) and not (isinstance(d, float) and math.isnan(d)) else None
def ms(vals, fmt="{:.3f}"):
    v = [x for x in vals if x is not None]
    if not v: return "--"
    if len(v) == 1: return fmt.format(v[0]) + r" $\pm$ --"
    return fmt.format(np.mean(v)) + r" $\pm$ " + fmt.format(np.std(v, ddof=1))
def mean_of(vals):
    v = [x for x in vals if x is not None]; return float(np.mean(v)) if v else None


def collect(cfg_dir):
    """rows[(method, eps)][seed] -> list of records (one per forget client)."""
    rows = {}
    for sd in sorted(glob.glob(os.path.join(cfg_dir, "seed_*"))):
        seed = os.path.basename(sd)[5:]
        for md in sorted(glob.glob(os.path.join(sd, "*"))):
            m = os.path.basename(md)
            for fp in sorted(glob.glob(os.path.join(md, "*.json"))):
                d = load(fp)
                if d is None: continue
                key = (m, d.get("epsilon") if m.startswith("proposed") else None)
                rows.setdefault(key, {}).setdefault(seed, []).append(d)
    return rows


def per_seed(recs_by_seed, getter):
    return [mean_of([getter(r) for r in recs]) for recs in recs_by_seed.values()]


def label(key):
    m, e = key
    if m.startswith("proposed"): return f"{'Proposed' if m == 'proposed' else NAMES[m]} ($\\epsilon$={e:g})"
    return NAMES.get(m, m)
def plain_label(key):
    m, e = key
    if m.startswith("proposed"): return f"{'Proposed' if m == 'proposed' else NAMES[m]} (eps={e:g})"
    return NAMES.get(m, m)
def order(keys):
    o = {"retrain": 0, "federaser": 1, "mimir_retrain": 2, "mimir": 3, "proposed": 4, "proposed_mimir": 5}
    return sorted([k for k in keys if k[0] in o], key=lambda k: (o[k[0]], k[1] or 0))


def write_table(name, header, body, caption):
    cols = "l" + "c" * (len(header) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", f"\\caption{{{caption}}}", f"\\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"] + [" & ".join(r) + r" \\" for r in body] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, name + ".tex"), "w", encoding="utf8").write("\n".join(lines) + "\n"); print("wrote", os.path.join(TAB, name + ".tex"))


def bar(ax, labels, vals, colors, ylabel, title):
    x = np.arange(len(labels)); v = [0 if y is None else y for y in vals]
    ax.bar(x, v, color=colors); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    for xi, y in zip(x, vals):
        if y is None: ax.text(xi, 0, "n/a", ha="center", va="bottom", fontsize=7)


def run_one(cfg_name):
    cfg_dir = os.path.join(a.results, cfg_name); rows = collect(cfg_dir); keys = order(rows)
    if not keys: print(f"[{cfg_name}] no results found, skipped"); return
    seeds = sorted({s for k in keys for s in rows[k]}); ns = f"{len(seeds)} seed(s)"
    # ---- Table 1: accuracy and distance to retraining (smaller = closer to a model that never saw the client)
    def refs(method):
        return {(s_, r["forget_client"]): r["accuracy"]["acc_forgotten"] for s_, recs in rows.get((method, None), {}).items() for r in recs}
    R1, R2 = refs("retrain"), refs("mimir_retrain")
    def dist(k, ref):
        out = []
        for s_, recs in rows[k].items():
            v = [abs(r["accuracy"]["acc_forgotten"] - ref[(s_, r["forget_client"])]) for r in recs if (s_, r["forget_client"]) in ref]
            out.append(mean_of(v))
        return out
    def acc_cells(k, field): return [ms(per_seed(rows[k], lambda r: dig(r, field, f))) for f in ("acc_remaining", "acc_forgotten")]
    body = []
    for method, name in (("retrain", "FedAvg, before unlearning"), ("mimir", "Mimir, before unlearning")):
        if (method, None) in rows:
            body.append([name] + acc_cells((method, None), "accuracy_before") + ["--", "--"])
    body += [[label(k)] + acc_cells(k, "accuracy") + [ms(dist(k, R1)), ms(dist(k, R2))] for k in keys]
    write_table(f"table1_accuracy_{cfg_name}", ["Method", "Acc. remaining", "Acc. forgotten", "Dist. to retrain", "Dist. to Mimir retrain"], body,
                f"Accuracy after unlearning on {tex(cfg_name)} (mean $\\pm$ std over {ns}). Distance is $|$forgotten-client accuracy $-$ that of the retrained model$|$; "
                "personalized methods should be compared with Mimir retrain.")
    # ---- Table 2: attacks
    def mia(k, f): return per_seed(rows[k], lambda r: dig(r, "attacks", "mia", "paired", f))
    def mia1(k, f): return per_seed(rows[k], lambda r: dig(r, "attacks", "mia", "single_after", "classifier", f))
    def fu(k, f): return per_seed(rows[k], lambda r: dig(r, "attacks", "fuia", f))
    body = [[label(k), ms(mia(k, "accuracy")), ms(mia(k, "auc")), ms(mia(k, "priaa")), ms(fu(k, "psnr"), "{:.2f}"), ms(fu(k, "ssim"))] for k in keys]
    tr = rows.get(("trojan", None), {})
    write_table(f"table2_attacks_{cfg_name}", ["Method", "MIA acc. (paired)", "MIA AUC", "PriAA", "FUIA PSNR (dB)", "FUIA SSIM"], body,
                f"Privacy attacks against the unlearned models on {tex(cfg_name)} (mean $\\pm$ std over {ns}). Lower MIA accuracy (towards 0.5) and lower FUIA PSNR/SSIM mean less leakage.")
    if tr:
        meths = {}
        for recs in tr.values():
            for r in recs:
                for row in r.get("rows", []): meths.setdefault(row["method"], []).append(row)
        cols = ("asr_before", "asr_after", "clean_before", "clean_after")
        body = [[tex(m)] + [ms([x.get(c) for x in v]) for c in cols] for m, v in meths.items()]
        write_table(f"table2b_backdoor_{cfg_name}", ["Method", "Backdoor before", "Backdoor after", "Clean acc. before", "Clean acc. after"], body,
                    f"Backdoor success rate and clean accuracy on the retained clients before and after unlearning the poisoned client on {tex(cfg_name)} "
                    "(mean $\\pm$ std over seeds and forget clients).")
    # ---- Table 3: ablations
    abl = {}
    for fp in sorted(glob.glob(os.path.join(cfg_dir, "ablations", "*.json"))):
        d = load(fp)
        if d: abl.setdefault(d["variant"], {}).setdefault(str(d["seed"]), []).append(d)
    if abl:
        names = {"full": "Full method", "no_dp": "(a) no DP", "no_defense": "(b) no defense", "no_verification": "(c) no verification", "dp_only_fedavg": "(d) DP only, plain FedAvg"}
        vs = [v for v in names if v in abl]
        body = [[names[v], ms(per_seed(abl[v], lambda r: dig(r, "accuracy", "acc_remaining"))), ms(per_seed(abl[v], lambda r: dig(r, "accuracy", "acc_forgotten"))),
                 ms(per_seed(abl[v], lambda r: dig(r, "attacks", "mia", "paired", "accuracy"))), ms(per_seed(abl[v], lambda r: dig(r, "runtime_s")), "{:.1f}"),
                 ms(per_seed(abl[v], lambda r: dig(r, "dp", "epsilon_spent")), "{:.2f}")] for v in vs]
        write_table(f"table3_ablations_{cfg_name}", ["Variant", "Acc. remaining", "Acc. forgotten", "MIA acc.", "Runtime (s)", "$\\epsilon$ spent"], body,
                    f"Ablations on {tex(cfg_name)}.")
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        bar(ax, [names[v] for v in vs], [mean_of(per_seed(abl[v], lambda r: dig(r, "accuracy", "acc_remaining"))) for v in vs], ["#4c78a8"] * len(vs), "accuracy (remaining clients)", f"Ablations ({cfg_name})")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, f"ablation_bars_{cfg_name}.pdf")); plt.close(fig)
    # ---- Table 4: runtime
    body = []
    for k in keys:
        rt = ms(per_seed(rows[k], lambda r: dig(r, "runtime_s")), "{:.1f}")
        tm = lambda f: ms(per_seed(rows[k], lambda r: dig(r, "timings_s", f)), "{:.1f}") if k[0].startswith("proposed") else "--"
        body.append([label(k), rt, tm("defense_plus_unlearn"), tm("proof_gen"), tm("proof_verify")])
    write_table(f"table4_runtime_{cfg_name}", ["Method", "Total (s)", "Defense+unlearn (s)", "Proof gen. (s)", "Proof verify (s)"], body,
                f"Wall-clock runtime of the unlearning step on {tex(cfg_name)} (excludes the one-off FedAvg/Mimir training).")
    # ---- figures
    prop = [k for k in keys if k[0] == "proposed"]
    if prop:
        fig, ax = plt.subplots(figsize=(4.8, 3.2)); eps = [k[1] for k in prop]
        ys = [mean_of(per_seed(rows[k], lambda r: dig(r, "accuracy", "acc_remaining"))) for k in prop]
        ax.plot(eps, [np.nan if y is None else y for y in ys], "o-", color=COL["Proposed"], label="Proposed")
        for k in keys:
            if not k[0].startswith("proposed"):
                y = mean_of(per_seed(rows[k], lambda r: dig(r, "accuracy", "acc_remaining")))
                if y is not None: ax.axhline(y, ls="--", color=COL[NAMES[k[0]]], label=NAMES[k[0]])
        ax.set_xscale("log"); ax.set_xlabel(r"privacy budget $\epsilon$"); ax.set_ylabel("accuracy (remaining clients)"); ax.set_title(f"Privacy-utility ({cfg_name})", fontsize=10)
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, f"privacy_utility_{cfg_name}.pdf")); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2)); labs = [plain_label(k) for k in keys]; cols = [COL["Proposed"] if k[0] == "proposed" else COL[NAMES[k[0]]] for k in keys]
    bar(axs[0], labs, [mean_of(mia(k, "accuracy")) for k in keys], cols, "MIA accuracy (paired)", "Membership inference")
    axs[0].axhline(0.5, ls=":", color="gray")
    bar(axs[1], labs, [mean_of(fu(k, "psnr")) for k in keys], cols, "FUIA PSNR (dB)", "Reconstruction (lower = better privacy)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"attack_bars_{cfg_name}.pdf")); plt.close(fig)
    print(f"[{cfg_name}] done ({len(keys)} method rows, {ns})")


cfgs = a.configs.split(",") if a.configs else sorted(d for d in os.listdir(a.results) if os.path.isdir(os.path.join(a.results, d)) and d not in ("tables", "figures", "phase1") and glob.glob(os.path.join(a.results, d, "seed_*")))
if not cfgs: print("no experiment results found under", a.results)
for c in cfgs: run_one(c)
