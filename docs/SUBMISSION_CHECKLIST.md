# Submission checklist

Author: Sanjani Subramani.

## (a) Paper status
Draft complete (`paper/main.tex`, compiles to 8 pages with IEEEtran). Full-scale results are **pending**: Section VI contains a CPU smoke test (5 FEMNIST clients, 10 rounds) and placeholders for Tables I-IV and the figures. The abstract and conclusion already say so.

Known weak points of the current evidence (state these honestly, do not hide them):
- **Blocker:** unlearning does not move the model towards retraining. On a 50-client local run, distance to retrain on the forgotten client is 0.027 before unlearning, 0.137 after Mimir unlearning and 0.151 after the proposed method (eps=10), with retained accuracy down from 0.822 to 0.756 and 0.724.
- **Blocker:** no backdoor removal is shown for Mimir or the proposed method (5-client run: 0.040 before; 0.037 after Mimir, 0.059 after the proposed method with the defense off), and the backdoor is weak (under 1% with 50 clients).
- Defense: 2 of 50 honest clients flagged and 4 of 4 poisoned clients detected on the 50-client runs (`scripts/eval_defense.py`; lowest detected score 0.64 against a cut-off of 0.6), but honest client 0 is rejected in the 5-client smoke test (score 0.70). Single seed, no adaptive attacker.
- DP noise at eps=10 lowered retained accuracy to 0.417 (0.481 for plain Mimir unlearning) in the smoke test.
- The backdoor experiment is a poisoned-client backdoor, not the gradient-matched Trojan attack of Zhang et al.
- The verification proves log integrity, not forgetting.

## (b) Steps before submission
1. Run the full experiments on Colab/Kaggle: all configs, seeds 42/123/456, 200 rounds (`scripts/colab_setup.sh`, then `run_experiment.py`, `run_ablation.py`). The `--gpu` path is untested; the first Colab smoke job (see the commands in the chat history / README) must succeed first. Check the learning rate (0.005 from the Mimir paper vs 0.2 that worked in short CPU runs).
2. Accept the Fed-Heart-Disease terms yourself (`docs/MANUAL_STEPS.md`) if that dataset is to be included; otherwise remove it from the paper (abstract, Section V, Table II of hyperparameters, appendix).
3. Run `python -I scripts/aggregate_results.py` to regenerate tables and figures; copy `results/tables/*.tex` and `results/figures/*.pdf` into `paper/tables` and `paper/figures`.
4. Replace the `\pending` placeholders in Section VI with `\input{}` of the real tables and `\includegraphics` of the real figures; rewrite the "Expected Trends" subsection as measured findings; update the abstract and conclusion to match whatever the data show (including negative results).
5. Recompile (`pdflatex`, `bibtex`, `pdflatex` x2) and check the page limit of the target venue.
6. Fill in the affiliation, remove the "Draft manuscript" running head, and complete the author block per venue rules.
7. Verify the bibliography: the five base papers, FedMUA, VeriFi and FedEraser entries were read from the PDFs / their reference lists. **Not verified against a primary source:** PrivEraserVerify (ICCIT 2025; authors and arXiv id from the arXiv listing, no pages) and UnlearnGuard (the entry is the arXiv paper "Poisoning Attacks and Defenses to Federated Unlearning", 2501.17396; its ACM Web Conference companion venue should be confirmed). Several standard references (page numbers of FedAvg, DP-SGD, RDP, subsampled RDP, Paillier, Pedersen, BadNets, SISA, Shokri et al.) were written from memory and must be checked. The early-access papers need volume/page numbers once published; Mimir, the game-theoretic paper and FUIA need page ranges.
8. Check the comparison table (Table I of the paper): the rows for PrivEraserVerify, UnlearnGuard and FedMUA come from abstracts and summaries only; read those papers fully and correct the rows if needed.
9. Plagiarism check (Turnitin, or IEEE PDF eXpress for format compliance).
10. Disclose AI assistance in the paper and the submission form per the venue's policy. (Commit messages and code headers in this repository carry only the author's name by the author's instruction; follow the venue's disclosure rules separately.)

## (c) Suggested venues
- IEEE Transactions on Information Forensics and Security (TIFS): fits the privacy-attack and defense framing (FUIA and the game-theoretic paper appeared there).
- IEEE Transactions on Dependable and Secure Computing (TDSC): fits the verification and malicious-request parts (Trojan, PVFUnlearn, VeriFi).
- IEEE Transactions on Mobile Computing (TMC): venue of the Mimir base paper.
- Conferences: IEEE S&P, NDSS, ACSAC (security-focused; need much stronger evidence, adaptive attacks and full-scale results).
Check each venue's scope, page limit and review model before choosing; journals accept longer papers than the current 8 pages, conferences usually do not.

## (d) Repository preparation
- Keep the repository **private** until submission.
- Add a LICENSE (MIT or Apache-2.0; your choice, it is not added automatically) after deciding with your institution/advisor.
- `README.md` was rewritten (Phase 7); update the abstract and the citation block after acceptance.
- Never commit raw data, checkpoints, PDFs of the base papers, `.env` or `.claude/` (all in `.gitignore`).
