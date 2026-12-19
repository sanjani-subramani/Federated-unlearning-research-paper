# Phase 3 report: attacks against baseline unlearning

Author: Sanjani Subramani. All numbers come from `python -I scripts/smoke_test_attacks.py` (seed 42; raw output `results/smoke_test_attacks/results.json`, git-ignored; one image at `figures/phase3/fuia_smoke.png`). Setup: FEMNIST, 5 clients, 10 rounds, 1 local epoch, batch 32, lr 0.2 (the Phase 2 smoke-test value). FedAvg global accuracy 0.5169, FedEraser 0.5337. Total run time 259.7 s on CPU.

## 1. Attack algorithms (summary; details in `docs/ATTACK_SPECS.md`)
- **FUIA (model inversion).** A curious server logs client updates. For the client being forgotten it builds a "clean" gradient from that client's own per-round updates, weighted by each update's share of the round's total L1 update norm, and optionally adds the original-minus-unlearned model difference as an auxiliary signal (weight 0.1). A dummy sample with a known label is then optimised so that its gradient on the original model has high cosine similarity with this target, with a total-variation penalty.
- **MIA on unlearning (Game-Theoretic MU paper).** The attacker feeds the output posteriors of the original and the unlearned model for a sample into a binary classifier that predicts "was in the original model's training set but not the unlearned one"; PriAA is the distance of that output from 0.5.
- **Trojan attack paper.** The paper's attack is gradient-matched adversarial plus camouflage samples whose deletion request redirects a retrained model. It is **not** the same as the Phase 3 task (poisoned client with a visible trigger, then check if the backdoor persists).

## 2. Omissions, ambiguities and my choices
| Topic | Gap | Choice |
|---|---|---|
| FUIA optimiser, steps, lr, alpha, init | not given | Adam, lr 0.1, 300 steps, alpha 1e-4, uniform init, clip to [0,1] |
| FUIA sign | updates are about minus lr times gradient; paper does not discuss | flip sign (`grad_sign=-1`) |
| FUIA labels | assumed known by the paper | given to the attack |
| FUIA SSIM | paper reports MSE and PSNR only | SSIM added (own Gaussian-window implementation) |
| MIA attacker classifier, shadow models | only "a binary classifier" | logistic regression, trained on a stratified half of the balanced member/non-member samples and tested on the other half (no shadow models) |
| MIA threshold / AUC / precision / recall | not specified for this paper | implemented as requested |
| MIA non-members | task suggested client 4 | client 4 is also a training member of FedAvg, so the primary non-members are client 0's **held-out test split**; the client-4 variant is reported with a caveat |
| Trojan paper mechanism | different from the task | task version implemented; paper's gradient-cancellation attack **not** implemented (future work) |
| Trojan evaluation population | not defined | retained clients' local test sets, for clean accuracy and backdoor success rate |

Besides the three requested table rows, `run_trojan_attack` also trains a no-poison reference model so the base rate (how often a triggered input lands on the target label anyway) is visible.

## 3. Smoke-test results (tiny scale: read with the caveats in section 4)
### Part A, FUIA: one real image of client 0
FedAvg model is the "before", FedEraser model the "after". PSNR/SSIM against the true image (higher = better).
| Variant | PSNR (dB) | SSIM | MSE | final cosine(s) |
|---|---|---|---|---|
| Clean client gradient + model difference | 14.4282 | 0.4082 | 0.0361 | 0.136 / 0.034 |
| Model difference only | 6.8128 | 0.2088 | 0.2083 | 0.051 |
| Sanity check: exact gradient of that sample (oracle) | 32.3654 | 0.9921 | 0.0006 | 0.998 |
| Reference: random noise image | 4.9657 | -0.0241 | | |
| Reference: mean image of client 0's training data | 18.8690 | 0.6197 | | |
Reading: the inversion code works (the oracle row recovers the image almost exactly). With the realistic signal (FedAvg updates, 290 samples averaged per epoch), reconstruction is better than noise and better with the clean-gradient separation than with the difference alone, but **worse than just showing the client's average image**. At this scale the attack does not demonstrate leakage.

### Part B, MIA (held-out attack accuracy / AUC, chance 0.5)
| Model | Setting | Threshold attack | Logistic-regression attack |
|---|---|---|---|
| Before (FedAvg) | client 0 train vs client 0 held-out (73 per class) | 0.5068 / 0.4932 | 0.5479 / 0.5458 |
| After (FedEraser) | same | 0.4932 / 0.4084 | 0.5890 / 0.5878 |
| Before (FedAvg) | client 0 train vs client 4 train (243 per class; caveat above) | 0.5885 / 0.5889 | 0.5638 / 0.6033 |
| After (FedEraser) | same | 0.4979 / 0.4616 | 0.5473 / 0.5974 |
Paired before/after attack (client 0 train vs held-out): accuracy 0.5342, AUC 0.5803, precision 0.5278, recall 0.5278, PriAA 0.0382.
Reading: everything is within noise of 0.5 (the held-out test half has 73 samples, so one sample is about 1.4 points). The "after" classifier accuracy is not lower than "before". No conclusion about unlearning is supported.

### Part C, backdoor persistence (4x4 white trigger, target label 0; retained clients' test sets)
Main (task spec): 10% poison (29 of 290 samples), 10 rounds, 1 local epoch.
| Method | Clean acc before | Backdoor SR before | Clean acc after | Backdoor SR after |
|---|---|---|---|---|
| Retrain | 0.4806 | 0.0220 | 0.5230 | 0.0330 |
| FedEraser | 0.4806 | 0.0220 | 0.5477 | 0.0549 |
| Mimir | 0.4947 | 0.0110 | 0.4912 | 0.0110 |
No-poison references: FedAvg clean acc 0.5194, backdoor SR 0.0256; Mimir clean acc 0.4912, SR 0.0293. So the "before" rates are at or below the base rate: **the backdoor was not learned** and nothing about persistence can be concluded.

Pipeline-sensitivity run (my addition, not in the spec): 50% poison (145 of 290), 3 local epochs.
| Method | Clean acc before | Backdoor SR before | Clean acc after | Backdoor SR after |
|---|---|---|---|---|
| Retrain | 0.6926 | 0.0696 | 0.7491 | 0.0147 |
| FedEraser | 0.6926 | 0.0696 | 0.6396 | 0.0513 |
| Mimir | 0.6996 | 0.0549 | 0.6996 | 0.0549 |
References: FedAvg clean 0.6890 / SR 0.0183; Mimir clean 0.6466 / SR 0.0256. Here a small backdoor effect appears (0.07 vs 0.018 base rate), drops after Retrain (0.0147), only partly drops after FedEraser (0.0513), and is unchanged by Mimir. Mimir's "unlearning" is a no-op at this scale (the same as in Phase 2: the clients' prompts have barely diverged), so that row says nothing about Mimir's real behaviour. Backdoor SR is measured on a few hundred triggered samples, so differences of 1-2 points are noise.

## 4. Limitations
- 5 clients, 10 rounds, one seed, CPU: none of these numbers support claims about the methods. The tests establish that the code runs and that the metrics respond (oracle FUIA, sensitivity run).
- No attack was run against PVFUnlearn or any defence (Phase 4).
- The Trojan-paper gradient-cancellation attack is not implemented.
- The MIA has no shadow models; the attack classifier is trained on part of the same member/non-member samples (held out for scoring).
- Part B member/non-member sets are small; Part A is a single image.

## 5. What needs GPU / larger scale
FUIA on 50 clients with 3 local epochs and many rounds (the paper's regime), CIFAR-sized models and multiple samples per client; MIA with shadow models on realistic train/test gaps; backdoor persistence with properly trained models (sufficient rounds for the backdoor to be learned) at Dirichlet alpha 0.01-0.5 and several seeds; the paper's Trojan gradient-matching attack (L-BFGS second-order optimisation).

## 6. Code structure
| File | Content |
|---|---|
| `src/attacks/metrics.py` | MSE, PSNR, SSIM, attack accuracy, AUC, precision/recall, backdoor success rate (committed together with FUIA) |
| `src/attacks/fuia.py` | gradient separation, model difference, cosine+TV inversion, `evaluate_fuia` |
| `src/attacks/mia.py` | feature extraction, threshold attack, single-model classifier attack, paired before/after attack |
| `src/attacks/trojan.py` | `add_trigger`, `poison_dataset`, `run_trojan_attack` (Retrain, FedEraser, Mimir) |
| `scripts/smoke_test_attacks.py` | the end-to-end test above |
