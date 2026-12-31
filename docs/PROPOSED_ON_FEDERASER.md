# Proposed method on the FedEraser base

The defense and the proof are unchanged. The base unlearner is now FedEraser on a FedAvg model, with per-client clipping and Gaussian noise on every replay and extra round (`src/proposed/dp_plain.py`). Mimir stays in the code as a baseline and hard case (`run_proposed(..., base="mimir")`, method `proposed_mimir` in the runner). FEMNIST, seed 42, CPU. Numbers come from `scripts/eval_proposed.py`; raw output is in `results/proposed_federaser/`.

**What the DP statement covers.** It is client-level DP for the *retained* clients' contributions to the replay. The forgotten client takes no part in the replay, so it is not a certificate about the forgotten client's data.

## Backdoor (5 clients, all selected, client 0 poisoned, C = 10)

| Method | Backdoor success | Clean acc. | Distance to retrain | FUIA PSNR (dB) |
|---|---|---|---|---|
| No unlearning | 0.989 | 0.731 | 0.027 | n/a |
| Retrain | 0.015 | 0.749 | 0 | 7.64 |
| FedEraser | 0.051 | 0.636 | 0.247 | 7.15 |
| Proposed, clipping only (no noise) | 0.040 | 0.668 | 0.123 | 8.22 |
| Proposed, sigma 0.001 (eps 1.1e7) | 0.040 | 0.668 | 0.137 | 7.36 |
| Proposed, sigma 0.01 (eps 1.1e5) | 0.015 | 0.693 | 0.164 | 6.44 |
| Proposed, sigma 0.1 (eps 1.1e3) | model destroyed | 0.035 | 0.699 | n/a |
| Proposed, eps 10 (sigma 1.78) | model destroyed | 0.035 | 0.699 | n/a |

A destroyed model predicts one class; its backdoor "success" of 1.0 means nothing.

## Honest clients (50 clients, 80 rounds, mean over forgotten clients 0, 1, 2)

| Method | Retained acc. | Distance to retrain | FUIA PSNR (dB) |
|---|---|---|---|
| No unlearning | 0.818 | 0.019 | n/a |
| FedEraser | 0.821 | 0.033 | 9.92 |
| Proposed, clipping only | 0.824 | 0.018 | 9.67 |
| Proposed, sigma 0.001 (eps 8e7) | 0.819 | 0.021 | 9.32 |
| Proposed, sigma 0.01 (eps 8e5) | 0.520 | 0.233 | 8.63 |
| Proposed, eps 10 (sigma 4.84) | 0.037 | 0.729 | n/a |

The forgotten clients have 56 to 79 test images, so distances near 0.02 are one or two images: in this setting removing a client barely changes its accuracy, and these rows do not separate.

## Findings

- **The method works only without meaningful DP.** Clipping alone, or negligible noise, keeps utility and removes the backdoor. At eps = 10 the model is destroyed. The noise is added to 608,702 parameters (an earlier version of this note wrongly said about 1.6 million) and averaged over only about 5 clients per round, so it is far larger than the clipped signal. A meaningful budget would need a much larger cohort per round, or a mechanism that noises far fewer values.
- **No privacy benefit against FUIA is shown.** PSNR with noise is at most about 1.8 dB lower than without, in runs where the noise also changes the model; PSNR of all usable runs is in the same low range.
- **Clip bound.** C = 1 (first attempt) lost too much accuracy (clipping only: 0.498 clean, 0.073 backdoor; `backdoor_seed42_clip1.json`). C = 10 was chosen after seeing that result, on the same setup.
- **Defense.** The poisoned request is rejected (score 1.0, no other client flagged). Among 50 honest clients one is flagged (client 33) and requests from clients 0, 1, 2 are accepted. A rejected request leaves the backdoor in the model: the defense blocks the request, it does not clean the model.
- **Verification** passes in every run, including those with a destroyed model: it checks log integrity, not forgetting.

## Not done

- Ablations in `scripts/run_ablation.py`, except "DP only", still use the Mimir base.
- One seed, one dataset, no GPU run. The paper now presents these results (FedEraser base; Mimir as a hard case). Defense detection on FedAvg logs is in `results/defense_eval/seed_42_fedavg.json`, tamper tests in `results/verification/seed_42.json`.
