"""Build the tables and the figure of the paper from the saved result files. Every value is read from them.

  python -I scripts/make_paper_assets.py
"""
import json, os, statistics, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

load = lambda p: json.load(open(p))
BD = load("results/proposed_federaser/backdoor_seed42.json")["forget"]["0"]
BD1 = load("results/proposed_federaser/backdoor_seed42_clip1.json")["forget"]["0"]
CL = load("results/proposed_federaser/clean_seed42.json")["forget"]
TR = {r["method"]: r for r in load("results/femnist_backdoor/seed_42/trojan/forget0.json")["rows"]}
FT = load("results/forget_term/seed_42.json")["rows"]
DF = load("results/defense_eval/seed_42_fedavg.json")
DM = load("results/defense_eval/seed_42.json")
VR = load("results/verification/seed_42.json")
T, F = "paper/tables", "paper/figures"; os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
f3 = lambda v: f"{v:.3f}"
mean = statistics.mean


def table(name, caption, label, header, groups, spec, star=False):
    env = "table*" if star else "table"
    body = []
    for i, rows in enumerate(groups):
        body += ([r"\midrule"] if i else []) + [" & ".join(r) + r" \\" for r in rows]
    L = [f"\\begin{{{env}}}[t]", r"\centering", r"\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         r"\setlength{\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"] + \
        body + [r"\bottomrule", r"\end{tabular}", f"\\end{{{env}}}"]
    open(f"{T}/{name}.tex", "w", encoding="utf8", newline="\n").write("\n".join(L) + "\n")


def psnr(rec):
    v = rec.get("fuia", {}).get("psnr_mean")
    return "--" if v is None else f"{v:.2f}"


# ---- backdoor removal (5 clients) ------------------------------------------------------------
def bd_row(name, key):
    r = BD[key]
    return [name, f3(r["backdoor_sr"]), f3(r["clean_acc"]), f3(r["distance_to_retrain"]), psnr(r)]


def mimir_row(name, key, when="after"):
    r = TR[key]
    return [name, f3(r[f"asr_{when}"]), f3(r[f"clean_{when}"]), "--", "--"]


table("backdoor", "Backdoor removal (FEMNIST, 5 clients, client~0 poisoned and forgotten, seed 42, CPU; single run). ASR: share of triggered test images of the retained clients classified as the target. Dist.: absolute difference from Retrain in accuracy on the forgotten client's test data. PSNR: FUIA with the parameter difference only, mean of 5 images.",
      "tab:backdoor", ["Model", "ASR", "Clean acc.", "Dist.", "PSNR"],
      [[bd_row("No unlearning", "no_unlearning"), bd_row("Retrain", "retrain"), bd_row("FedEraser", "federaser"),
        bd_row("Proposed base, no noise", "proposed_clip_only")],
       [mimir_row("Mimir, no unlearning", "Mimir", "before"), mimir_row("Mimir unlearning", "Mimir"),
        mimir_row("DP distillation on Mimir", "Proposed (defense off)")]], "lcccc")


# ---- honest forget requests (50 clients) -----------------------------------------------------
def cl_row(name, key):
    rs = [CL[c][key] for c in CL]
    p = [r["fuia"]["psnr_mean"] for r in rs if "fuia" in r]
    return [name, f3(mean(r["acc_remaining"] for r in rs)), "/".join(f"{r['acc_remaining']:.2f}" for r in rs), f3(mean(r["distance_to_retrain"] for r in rs)),
            f"{mean(p):.2f}" if p else "--"]


def ft_row(name, method, variant):
    rs = sorted([r for r in FT if r["method"] == method and r["variant"] == variant], key=lambda r: r["forget_client"])
    return [name, f3(mean(r["acc_remaining"] for r in rs)), "/".join(f"{r['acc_remaining']:.2f}" for r in rs),
            f3(mean(r["distance_to_retrain"] for r in rs)), "--"]


table("honest", "Honest forget requests (FEMNIST, 50 clients, 80 rounds, seed 42, CPU): means over forgetting clients 0, 1 and 2 one at a time. The two blocks use different model architectures, each with its own retraining reference.",
      "tab:honest", ["Model", "Retained acc.", "Per client 0/1/2", "Dist.", "PSNR"],
      [[cl_row("No unlearning", "no_unlearning"), cl_row("FedEraser", "federaser"), cl_row("Proposed base, no noise", "proposed_clip_only")],
       [ft_row("Mimir, no unlearning", "none", "before"), ft_row("Mimir unlearning", "mimir", "current"),
        ft_row("DP distillation on Mimir", "proposed", "current")]], "lcccc")


# ---- differential privacy --------------------------------------------------------------------
def sci(v):
    if v is None: return r"$\infty$"
    if v < 100: return f"{v:.1f}"
    m, e = f"{v:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


KEYS = ["proposed_clip_only", "proposed_sigma0.001", "proposed_sigma0.01", "proposed_sigma0.1", "proposed_eps10"]
rows = []
for k in KEYS:
    c = [CL[i][k] for i in CL]; b, b1 = BD[k], BD1[k]
    cp = [r["fuia"]["psnr_mean"] for r in c if r["fuia"]["psnr_mean"] is not None]
    dead = not b["finite_weights"]
    rows.append([f"{b['noise_multiplier']:g}" if k != "proposed_eps10" else f"{b['noise_multiplier']:.2f}/{c[0]['noise_multiplier']:.2f}",
                 sci(b["epsilon_spent"]), sci(c[0]["epsilon_spent"]), f3(mean(r["acc_remaining"] for r in c)),
                 f3(b["clean_acc"]), "--" if dead else f3(b["backdoor_sr"]), f3(b1["clean_acc"]),
                 f"{mean(cp):.2f}" if cp else "--", psnr(b)])
table("dp", "Privacy--utility tradeoff of the noisy replay (FEMNIST, seed 42, CPU, single run per cell). $\\delta=10^{-5}$. $\\sigma$: noise multiplier (the last row is calibrated to $\\epsilon=10$, giving one value per setting). 50: 50-client honest requests (mean of clients 0--2); 5: 5-client backdoor run. $C$: clip bound. Accuracy near 0.035--0.037 means non-finite weights; no ASR or PSNR is reported there.",
      "tab:dp", ["$\\sigma$ (5/50)", "$\\epsilon$ (5)", "$\\epsilon$ (50)", "Acc.\\ 50, $C{=}10$", "Acc.\\ 5, $C{=}10$", "ASR 5, $C{=}10$", "Acc.\\ 5, $C{=}1$", "PSNR 50", "PSNR 5"],
      [rows], "lcccccccc", star=True)

fig, ax = plt.subplots(figsize=(3.4, 2.5))
for label, get, color, marker in (("50 clients, C=10", lambda k: (CL["0"][k]["epsilon_spent"], mean(CL[i][k]["acc_remaining"] for i in CL)), "#4c78a8", "o"),
                                  ("5 clients, C=10", lambda k: (BD[k]["epsilon_spent"], BD[k]["clean_acc"]), "#e45756", "s"),
                                  ("5 clients, C=1", lambda k: (BD1[k]["epsilon_spent"], BD1[k]["clean_acc"]), "#72b7b2", "^")):
    pts = sorted(get(k) for k in KEYS[1:])
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ms=4, color=color, label=label)
    ax.axhline(get("proposed_clip_only")[1], color=color, ls=":", lw=1)
ax.set_xscale("log"); ax.set_xlabel(r"$\epsilon$ (log scale)"); ax.set_ylabel("retained-client accuracy"); ax.set_ylim(0, 1)
ax.legend(fontsize=7, loc="upper left"); fig.tight_layout(); fig.savefig(f"{F}/privacy_utility.png", dpi=300); plt.close(fig)

# ---- defense ---------------------------------------------------------------------------------
yn = lambda v: "yes" if v else "no"
rows = [[str(a["poisoned_client"]), f"{a['poisoned_score']:.2f}", yn(a["detected"]), f"{len(a['honest_flagged'])}/{a['honest_total']}",
         f3(a["backdoor"]["backdoor_sr"]), f"{m['poisoned_score']:.2f}", yn(m["detected"])]
        for a, m in zip(DF["poisoned_runs"], DM["poisoned_runs"])]
hon = lambda D: f"{len(D['honest_run']['honest_flagged'])}/{D['honest_run']['honest_total']}"
table("defense", f"Request screen on poisoned requesters (FEMNIST, 50 clients, 80 rounds, seed 42). Score: share of participated rounds flagged; rejected at $\\geq{DF['defense']['min_round_frac']}$. Honest run without poisoning: {hon(DF)} honest clients flagged on FedAvg logs and {hon(DM)} on Mimir logs. The thresholds were chosen on Mimir-log runs with clients 0 and 1.",
      "tab:defense", [r" & \multicolumn{4}{c}{FedAvg logs (proposed)} & \multicolumn{2}{c}{Mimir logs} \\ " + "\n" + "Poisoned", "Score", "Rejected", "Honest flagged", "ASR", "Score", "Rejected"],
      [rows], "ccccccc")

# ---- verification ----------------------------------------------------------------------------
NAMES = {"changed_update_digest": "Update digest changed in log", "changed_commitment": "Commitment changed in log",
         "dropped_round": "Round removed from log", "forgotten_client_in_aggregate": "Forgotten client put in aggregate",
         "wrong_aggregate": "Claimed aggregate altered", "changed_model_hash": "Model hash altered in proof",
         "swapped_model": "Released model swapped", "no_unlearning_perturbed_original": "No unlearning: perturbed original released",
         "log_rewritten_before_publication": "Log rewritten before head is published"}
row = lambda k, v: [NAMES[k], "accepted" if v["accepted"] else "rejected"]
table("verification", "Verifier outcome on an honest proof and on manipulated cases (FedAvg log, 5 clients, 3 rounds, seed 42).",
      "tab:verify", ["Case", "Verifier"],
      [[["Honest proof", "accepted" if VR["honest_proof"]["accepted"] else "rejected"]],
       [row(k, v) for k, v in VR["tampered"].items()], [row(k, v) for k, v in VR["not_caught"].items()]], "lc")
# ---- unlearning-as-attack (camouflage) -------------------------------------------------------
UN = ("federaser", "proposed_noise_free", "retrain")


def harmed(r, u):
    """Harm: backdoor hidden before (ASR <= 0.2), exposed after (>= 0.5), in a model that still works (clean >= 0.5)."""
    return r["before"]["backdoor_sr"] <= 0.2 and r["after"][u]["backdoor_sr"] >= 0.5 and r["after"][u]["clean_acc"] >= 0.5


groups, summary = [], {}
for setting, label in (("five", "5"), ("fifty", "50")):
    D = load(f"results/camouflage/{setting}_seed42.json")
    rows = []
    for r in D["runs"]:
        cell = lambda u: f3(r["after"][u]["backdoor_sr"]) + (r"$^\dagger$" if r["after"][u]["clean_acc"] < 0.5 else "")
        ctl = r["control_replay_nothing_removed"]
        rows.append([label, str(r["attacker"]), "add" if r["mode"] == "append" else "same", str(r["ratio"]), f3(r["before"]["backdoor_sr"]),
                     f3(ctl["federaser"]["backdoor_sr"]), cell("federaser"), cell("proposed_noise_free"), cell("retrain"),
                     f"{r['screen_attacker']['score']:.2f}", yn(r["screen_attacker"]["flagged"])])
    groups.append(rows)
    hr = D["honest_run"]["screen"]
    S = {"runs": len(D["runs"]), "rejected": sum(r["screen_attacker"]["flagged"] for r in D["runs"]),
         "honest_rejected_in_attack_runs": sum(len(r["honest_rejected"]) for r in D["runs"]),
         "honest_total_in_attack_runs": sum(r["honest_total"] for r in D["runs"]),
         "honest_run_rejected": [int(i) for i, v in hr.items() if v["flagged"]], "honest_run_total": len(hr),
         "base_asr": D["honest_run"]["backdoor_sr"], "unlearners": {}}
    for u in UN:
        g = [r for r in D["runs"] if harmed(r, u)]
        on = lambda r: (r["before"] if r["screen_attacker"]["flagged"] else r["after"][u])["backdoor_sr"]
        honest_flag = set(S["honest_run_rejected"])
        S["unlearners"][u] = {"harm": len(g), "rejected": sum(r["screen_attacker"]["flagged"] for r in g),
                              "harm_not_flagged_when_honest": sum(r["attacker"] not in honest_flag for r in g),
                              "rejected_not_flagged_when_honest": sum(r["screen_attacker"]["flagged"] and r["attacker"] not in honest_flag for r in g),
                              "asr_before": mean(r["before"]["backdoor_sr"] for r in g) if g else None,
                              "asr_off": mean(r["after"][u]["backdoor_sr"] for r in g) if g else None,
                              "asr_on": mean(on(r) for r in g) if g else None}
    summary[setting] = S
json.dump(summary, open("results/camouflage/summary_seed42.json", "w"), indent=1)
table("camouflage", "Unlearning-as-attack: every cell of the grid (FEMNIST, seed 42). $N$: clients; Att.: attacking client; Data: camouflage added to the data, or replacing clean samples (same size); $r$: camouflage copies per poisoned image. ASR: backdoor success on the other clients before the request, after a replay with nothing removed (Ctl.), and after honouring the request with FedEraser (FE), our noise-free replay (Ours) and retraining (RT). $^\\dagger$: clean accuracy below 0.5. Score and Rej.: the screen at its unchanged settings.",
      "tab:camo", ["$N$", "Att.", "Data", "$r$", "Before", "Ctl.", "FE", "Ours", "RT", "Score", "Rej."], groups, "ccccccccccc", star=True)

print("wrote tables: backdoor, honest, dp, defense, verification, camouflage; figure: privacy_utility")
