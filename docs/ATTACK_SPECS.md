# Attack specifications extracted from the base papers

Author: Sanjani Subramani. Paraphrased in my own words from the local PDFs (FUIA: TIFS 2026; Game-Theoretic MU: TIFS 2025; Trojan Attack on MU: TDSC 2025). Equation numbers refer to each paper. **[NOT SPECIFIED]** means I could not find the detail in the extractable text. Tables and figures are images, so reported numbers were not extracted and none are reused.

## A. FUIA: model inversion against federated unlearning
**Threat model.** An honest-but-curious server records the per-round parameter updates sent by clients. It only starts analysing one target client after an unlearning request for it. It knows nothing about client data, follows the protocol, and is assumed to know the labels (the paper argues labels can be recovered from gradients).

**Three scenarios:** sample, client and class unlearning. Sample and client unlearning reconstruct images; class unlearning only identifies the erased class label (score per output unit from weight/bias changes; not needed for our image reconstruction).

**Core idea.** The difference between the model before and after unlearning approximates the gradient signal of the forgotten data, but it is mixed with the other clients' contributions. The attack therefore first separates a "clean" gradient for the target client, then inverts it.

**Step 1: gradient separation.** For each training round t, take the target client's update (its model after local training minus the global model it received, Eq. 8). Compute the sum over all participating clients of the L1 norms of their updates in that round (Eq. 9) and give the target client the weight gamma_t = its own L1 norm divided by that sum (Eq. 10). The clean gradient of client k is the gamma-weighted sum of its updates over all rounds (Eq. 11 / 16).

**Step 2 (client unlearning):** auxiliary signal = original global model minus unlearned global model (Eq. 17). It is noisy (other clients), so it is only a supplement.

**Step 3: inversion.** Optimise a dummy input and dummy label-known sample so that the gradient it produces on the original model matches the target. Distance = negative cosine similarity (direction only, because the target is approximate). Client-unlearning objective (Eq. 18): minimise -[(1-g) cos(dummy grad, clean grad) + g cos(dummy grad, model difference)] + alpha TV(x), with g = 0.1. Sample unlearning (Eq. 13) uses the difference of clean gradients before and after unlearning, plus alpha TV. TV is the isotropic total variation (Eq. 15).

**Evaluation.** MSE and PSNR between original and reconstruction (also visual inspection). Class unlearning: label prediction accuracy.

**Experimental setup in the paper.** 50 clients, 20% sampled per round, 3 local epochs, batch 32, SGD momentum 0.9, weight decay 5e-4, lr 0.1 with linear decay; pre-train/fine-tune paradigm; MNIST CNN, ResNet-18 (CIFAR-10), ResNet-44, VGG-16.

**Not specified:** inversion optimiser, number of steps, learning rate, alpha value, initialisation, batch size of reconstruction, how image normalisation is handled.
**My choices:** Adam, lr 0.1, 300 steps, alpha = 1e-4, uniform-random init in [0,1], clip to [0,1] each step; labels given. SSIM added as a third metric (task request).
**Sign note:** a model update is roughly the negative learning-rate times the gradient. I flip the sign (config `grad_sign = -1`) so the dummy gradient is matched to the true gradient direction; the paper does not discuss the sign.

## B. Game-Theoretic MU: membership inference against unlearning
**Attack model (from the earlier attack the paper builds on).** The adversary queries both the original model M_o and the unlearned model M_u on a target sample and builds a feature vector from the two posterior outputs. A binary classifier M_A maps this to the probability that the sample was in M_o's training set but not M_u's. Shadow models/data are used to train M_A (the paper only says a binary classifier is trained).
**Privacy attack advantage (PriAA):** absolute distance between M_A's output and 0.5 (the random-guess point). Lower is better; ideal is 0.5 probability.
**Evaluation:** attack success probability on the forgotten data, comparison between original and unlearned model, PriAA, accuracy, run time. Datasets Adult, MNIST, CIFAR-10, SVHN; unlearning rates 1-50% of the training set.
**Not specified:** attacker classifier type (only "binary classifier"), exact feature layout, shadow-model recipe, whether precision/recall/AUC are reported (not found in extractable text).
**My choices:** implement (a) loss-threshold attack, (b) logistic regression on [loss, confidence, entropy] of one model, (c) the paper's paired attack: logistic regression on the posteriors of M_o and M_u (top-3 sorted probabilities, losses and differences). Metrics: accuracy, AUC, precision, recall, plus PriAA = |mean attack probability on the forgotten samples - 0.5|. Members and non-members are balanced by sub-sampling; attack classifiers are trained on one half and evaluated on the other.

## C. Trojan attack on machine unlearning
**What the paper does (not what the Phase 3 task describes).** The attack is triggered by the unlearning request itself, against fast retraining-based unlearning. The adversary uploads two sets: adversarial data (a few samples) and anti-adversarial (camouflage) data. Their gradients are crafted by gradient matching so that, while both are present, they cancel and the trained model behaves normally. When the adversary later requests deletion of the anti-adversarial data, the retraining from a cached earlier checkpoint no longer cancels, and the model is redirected to a chosen target model. Gradient requirements are Eq. 9-10; the crafted samples must stay within a distance epsilon of real auxiliary samples with matching labels (Eq. 11-12). Samples are generated with an L-BFGS gradient-matching optimisation (Eq. 14, Algorithm 1) with a calibration step for the gap left by the constraint.
**Evaluation:** accuracy before and after the unlearning request, on MNIST, CIFAR-10, SVHN and USPS. Exact poison counts, trigger designs or ASR definitions: **not part of this paper's mechanism** (it does not use a visible trigger).
**What Phase 3 implements instead.** A conventional backdoor experiment: a malicious client adds a corner trigger to part of its data and relabels it to class 0, trains normally, then is unlearned; we measure whether the backdoor survives. This is a related but different threat (backdoor persistence), consistent with how the Mimir paper evaluates backdoors. It is **not** a reproduction of the Trojan paper's gradient-cancellation attack. A simplified camouflage version of that attack is described below; the gradient-matching optimisation is not implemented.
**My choices:** trigger = 6x6 black/white checkerboard (2-pixel cells) at the bottom-right; poisoned samples are drawn from non-target-class samples; attack success rate = fraction of triggered test images whose true label is not the target that are predicted as the target.

**Correction.** An earlier version used a 4x4 white square. FEMNIST images are black on white, and that corner is already white (99.996% of its pixels), so the trigger was invisible and the runs only relabelled clean images. All backdoor numbers produced with it are invalid.

**Measured** (`configs/femnist_backdoor.yaml`: 5 clients, all selected each round, 10 rounds, 3 epochs, lr 0.2, 50% of the malicious client's data poisoned, seed 42; `results/femnist_backdoor/`):

| Method | Model | Success before | Success after | Clean acc. before → after |
|---|---|---|---|---|
| Retrain | FedAvg | 0.989 | 0.015 | 0.731 → 0.749 |
| FedEraser | FedAvg | 0.989 | 0.051 | 0.731 → 0.636 |
| Mimir unlearning | Mimir | 0.560 | 0.553 | 0.724 → 0.731 |
| Proposed, defense off | Mimir | 0.560 | 0.568 | 0.724 → 0.636 |

A model trained without poisoning classifies 0.022 of triggered images as the target. With the defense on, the request is rejected (score 0.90). On the personalized model the backdoor stays below the 70% aim: raising the poison rate to 80% gave 0.344 and raising local epochs to 5 gave 0.037, so no further settings were tried.

### Unlearning-as-attack (simplified camouflage)
`src/attacks/camouflage.py`, run by `scripts/eval_camouflage.py`, results in `results/camouflage/`. Poison = triggered images relabelled to class 0; camouflage = the same triggered images with true labels; the request is "forget my camouflage samples" (the client stays; removing the whole client removes the poison too and unmasks nothing). Harm = backdoor success at most 0.2 before and at least 0.5 after, clean accuracy at least 0.5 (the clean condition was added after seeing results). Screen at default settings.

| Setting | Unlearner | Harmful runs | Attacker rejected | Mean success before / screen off / screen on |
|---|---|---|---|---|
| 5 clients | FedEraser | 10 of 20 | 6 of 10 | 0.10 / 0.84 / 0.39 |
| 5 clients | Noise-free replay | 8 of 20 | 7 of 8 (3 of 4 without client 0) | 0.11 / 0.82 / 0.19 |
| 5 clients | Retrain | 9 of 20 | 6 of 9 (4 of 7 without client 0) | 0.13 / 0.77 / 0.36 |
| 50 clients | FedEraser | 1 of 8 | 1 of 1 | 0.06 / 0.74 / 0.06 |
| 50 clients | Noise-free replay | 0 of 8 | n/a | n/a |
| 50 clients | Retrain | 1 of 8 | 1 of 1 | 0.06 / 0.71 / 0.06 |

Honest clients flagged: 50 clients, 1 of 50 without attack and 8 of 392 in attack runs; 5 clients, 1 of 5 and 16 of 80 (all client 0). Client 0 is flagged without any attack, so the earlier five-client rejection of the poisoned client 0 is not evidence about the poison.
