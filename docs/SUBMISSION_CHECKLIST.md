# Submission checklist

Author: Sanjani Subramani.

## (a) Paper status
The draft (`paper/main.tex`) was reframed as an empirical study: request screen, verification, backdoor removal and a negative result on certified DP, with Mimir as a hard case. All reported numbers are preliminary (FEMNIST only, seed 42, CPU); planned runs are marked "[pending full-scale runs]". Tables and the figure are built from `results/` by `scripts/make_paper_assets.py`.

Known weak points (state these honestly, do not hide them):
- **The screen does not reliably prevent harm.** In the unlearning-as-attack (`scripts/eval_camouflage.py`) it rejected the attacker in 6 of 10 harmful five-client runs and 1 of 1 harmful fifty-client run (FedEraser). Client 0 is flagged even without an attack. The attack is simplified (no gradient matching), rarely works with 50 clients (1 of 8), and the harm rule's clean-accuracy condition was added after seeing results.
- The verifier checks a log, not forgetting: it accepts a model that was never unlearned, and a log rewritten before chain heads are published. No heads are published during training.
- DP at eps=10 gives non-finite weights; with C=10 useful accuracy remains only at eps above 10^5 (C=1 keeps 0.42 at eps 1.1e3); the guarantee covers retained clients only.
- The noise-free replay is a FedEraser variant, not a new unlearner. Its clip bound (C=10) was chosen after seeing the C=1 result.
- Honest forget requests barely change forgotten-client accuracy, so distance-to-retrain does not separate methods.
- FUIA reconstructions are poor for every model, retraining included.
- Screen on FedAvg logs: 3 of 4 poisoned clients detected (client 0 missed, 0.57 against 0.6), 1 of 50 honest flagged; thresholds were chosen on Mimir logs.
- One seed, one dataset, small cohorts, no adaptive attacker, simplified attacks rather than the gradient-matched Trojan.

## (b) Steps before submission
1. Run the full experiments on Colab/Kaggle: all configs, seeds 42/123/456, 200 rounds (`scripts/colab_setup.sh`, then `run_experiment.py`, `run_ablation.py`). The `--gpu` path is untested. Check the learning rate (0.005 from the Mimir paper vs 0.2 in the short CPU runs). Before the ablations, move `run_ablation.py` to the FedEraser base (only its "DP only" variant uses it now). The DP budgets in the configs are expected to fail; that has only been measured at eps=10 on small cohorts.
2. Extend the unlearning-as-attack to gradient matching and to an adaptive attacker that keeps its updates within the honest range; test the screen against both over several seeds.
3. Accept the Fed-Heart-Disease terms yourself (`docs/MANUAL_STEPS.md`) if that dataset is to be included; otherwise remove it from the paper.
4. Fill the "[pending full-scale runs]" items and update abstract and conclusion to whatever the data show.
5. Recompile (`pdflatex`, `bibtex`, `pdflatex` x2) and check the page limit of the target venue.
6. Fill in the affiliation, remove the "Draft manuscript" running head, and complete the author block per venue rules.
7. Verify the bibliography: the five base papers, FedMUA, VeriFi and FedEraser entries were read from the PDFs / their reference lists. **Not verified against a primary source:** PrivEraserVerify (ICCIT 2025; authors and arXiv id from the arXiv listing, no pages) and UnlearnGuard (the entry is the arXiv paper "Poisoning Attacks and Defenses to Federated Unlearning", 2501.17396; its ACM Web Conference companion venue should be confirmed). Several standard references (page numbers of FedAvg, DP-SGD, RDP, subsampled RDP, Paillier, Pedersen, BadNets, SISA, Shokri et al.) were written from memory and must be checked. The early-access papers need volume/page numbers once published; Mimir, the game-theoretic paper and FUIA need page ranges.
8. Check the comparison table (the related-work table of the paper): the rows for PrivEraserVerify, UnlearnGuard and FedMUA come from abstracts and summaries only; read those papers fully and correct the rows if needed.
9. Plagiarism check (Turnitin, or IEEE PDF eXpress for format compliance).
10. Disclose AI assistance in the paper and the submission form per the venue's policy. (Commit messages and code headers in this repository carry only the author's name by the author's instruction; follow the venue's disclosure rules separately.)

## (c) Suggested venues
- IEEE Transactions on Information Forensics and Security (TIFS): fits the privacy-attack and defense framing (FUIA and the game-theoretic paper appeared there).
- IEEE Transactions on Dependable and Secure Computing (TDSC): fits the verification and malicious-request parts (Trojan, PVFUnlearn, VeriFi).
- IEEE Transactions on Mobile Computing (TMC): venue of the Mimir base paper.
- Conferences: IEEE S&P, NDSS, ACSAC (security-focused; need much stronger evidence, adaptive attacks and full-scale results).
Check each venue's scope, page limit and review model before choosing; journals accept longer papers than conference drafts, conferences usually do not.

## (d) Repository preparation
- Keep the repository **private** until submission.
- Add a LICENSE (MIT or Apache-2.0; your choice, it is not added automatically) after deciding with your institution/advisor.
- `README.md` was rewritten (Phase 7); update the abstract and the citation block after acceptance.
- Never commit raw data, checkpoints, PDFs of the base papers, `.env` or `.claude/` (all in `.gitignore`).
