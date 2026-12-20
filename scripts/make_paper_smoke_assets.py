"""Build the preliminary tables/figure of the paper from results/smoke_test_proposed/smoke_test_proposed.json
(CPU smoke test: FEMNIST, 5 clients, 10 rounds, seed 42). Every value is read from that file."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
R = json.load(open("results/smoke_test_proposed/smoke_test_proposed.json")); P = R["proposed"]
T = "paper/tables"; F = "paper/figures"; os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)


def table(name, caption, label, header, rows, spec):
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\setlength{\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{spec}}}", r"\toprule",
         " & ".join(header) + r" \\", r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{T}/{name}.tex", "w", encoding="utf8").write("\n".join(L) + "\n")


f3 = lambda v: f"{v:.3f}"
table("smoke_utility", "Preliminary CPU smoke test (FEMNIST, 5 clients, 10 rounds, seed 42): accuracy on the retained clients and privacy budget.",
      "tab:utility", ["Model", "Retained acc.", "$\\epsilon$ spent", "$\\sigma$", "Steps"],
      [["Mimir, before unlearning", f3(R["mimir_trained_retained_acc"]), "--", "--", "--"],
       ["Mimir unlearning (no DP)", f3(R["plain_mimir_unlearn_retained_acc"]), "--", "--", "--"],
       [f"Proposed ($\\epsilon$={R['epsilon']:g}, $\\delta$={P['delta']:g})", f3(P["retained_acc"]), f"{P['eps_spent']:.3f}", f"{P['noise_multiplier']:.2f}", str(P["steps"])]], "lcccc")
A = R["fuia_diff_only"]; M = R["mia"]
rows = [["Mimir (no DP)", f"{A['plain_mimir_unlearned']['psnr']:.2f}", f3(A["plain_mimir_unlearned"]["ssim"]), f3(M["plain_mimir_unlearned"]["classifier"]["accuracy"]), f3(M["plain_mimir_unlearned"]["classifier"]["auc"])],
        ["Proposed", f"{A['proposed_unlearned']['psnr']:.2f}", f3(A["proposed_unlearned"]["ssim"]), f3(M["proposed_unlearned"]["classifier"]["accuracy"]), f3(M["proposed_unlearned"]["classifier"]["auc"])],
        ["Mimir, before unlearning", "--", "--", f3(M["original"]["classifier"]["accuracy"]), f3(M["original"]["classifier"]["auc"])]]
table("smoke_attacks", f"Preliminary smoke-test attacks. FUIA (PSNR/SSIM) uses the parameter difference only (one image, 300 steps). MIA is a loss/confidence/entropy classifier on client~0 training vs held-out samples ({M['original']['n_per_class']} per class).",
      "tab:attacks", ["Model", "PSNR (dB)", "SSIM", "MIA acc.", "MIA AUC"], rows, "lcccc")
C, Pz = R["clean_detection_all_clients"], R["poisoned"]["scores_all_clients"]
rows = [[str(c), f"{C[str(c)][0]:.2f}", "accept" if C[str(c)][0] < 0.5 else "reject", f"{Pz[str(c)][0]:.2f}", "accept" if Pz[str(c)][0] < 0.5 else "reject"] for c in range(5)]
table("smoke_defense", f"Preliminary smoke-test defense: share of rounds flagged per requester (reject at $\\geq 0.5$). In the poisoned run client~0 holds {R['poisoned']['n_poisoned']} poisoned samples (50\\% rate, 3 local epochs).",
      "tab:defense", ["Client", "Clean", "Decision", "Poisoned", "Decision"], rows, "ccccc")
tm = P["timings_s"]
table("smoke_runtime", "Preliminary smoke-test wall-clock time (CPU, seconds).", "tab:runtime", ["Step", "Time (s)"],
      [["Mimir unlearning (no DP)", f"{R['plain_mimir_unlearn_s']:.1f}"], ["DP-certified unlearning", f"{tm['dp_unlearn_only']:.1f}"],
       ["Proof generation", f"{tm['proof_gen']:.2f}"], ["Proof verification", f"{tm['proof_verify']:.2f}"]], "lc")
fig, ax = plt.subplots(figsize=(3.4, 2.3)); x = np.arange(5); w = 0.38
ax.bar(x - w / 2, [C[str(c)][0] for c in range(5)], w, label="clean run", color="#4c78a8")
ax.bar(x + w / 2, [Pz[str(c)][0] for c in range(5)], w, label="client 0 poisoned", color="#e45756")
ax.axhline(0.5, ls="--", color="gray", lw=1); ax.set_xticks(x); ax.set_xlabel("requesting client"); ax.set_ylabel("share of rounds flagged")
ax.legend(fontsize=7, loc="upper right"); fig.tight_layout(); fig.savefig(f"{F}/smoke_defense.png", dpi=300); plt.close(fig)
print("wrote smoke tables and figure")
