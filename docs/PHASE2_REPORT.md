# Phase 2 report: FL framework, baselines, CPU smoke test

Author: Sanjani Subramani. All numbers come from `python -I scripts/smoke_test.py` (raw output in `results/smoke_test/results.json`, git-ignored as requested). Seed 42.

## 1. What was built
| File | Purpose |
|---|---|
| `src/models/cnn.py` | Backbone CNN (conv 5x5x32, conv 5x5x64, FC 512 = feature extractor theta; linear head phi) and the FEMNIST variant |
| `src/models/resnet.py` | CIFAR-10 / Fashion-MNIST models. The paper uses the same small CNN, so no ResNet is implemented |
| `src/models/mlp.py` | MLP for Fed-Heart-Disease (13 features, 2 classes) |
| `src/models/prompt.py` | Shared prompt generator and base prompt, private descriptor, Hadamard feature refinement |
| `src/models/generator.py` | Noise-to-image generator used for unlearning |
| `src/fl/*` | Client, Server (FedAvg), data loaders, config, parameter utilities |
| `src/baselines/fedavg.py`, `retrain.py`, `federaser.py` | The three non-Mimir baselines |
| `src/baselines/mimir.py`, `mimir_unlearn.py` | Mimir personalized training and data-free unlearning |
| `scripts/smoke_test.py` | End-to-end smoke test |

New split files: `data/splits/*_local_split_seed42.json` (80/20 per-client train/test indices).

## 2. Hyper-parameters: paper vs smoke test
| Item | Paper (see `docs/MIMIR_SPECS.md`) | Smoke test | Why |
|---|---|---|---|
| Datasets | MNIST, SVHN, FMNIST, CIFAR-10 | FEMNIST, 5 writers | FEMNIST is our extension; smoke scale |
| Clients / join ratio | 10 / 1.0 | 5 / 1.0 | smoke scale |
| Local training | "Tl = 3" (unit unclear) | 1 epoch | task limit |
| Learning rate | 0.005 | 0.2 | see below |
| Batch size | 32 | 32 | same |
| Rounds | not given | 5 | task limit |
| lambda1 = lambda2 | 0.1 | 0.1 | same |
| beta, gamma, tau (unlearning) | 5.0, 2.0, 2 | 5.0, 2.0, 2.0 | same (tau read as KD temperature) |
| Student optimizer / lr | not given | SGD, momentum 0.9, lr 0.005 | my choice (paper's lr value) |
| Generator | architecture details not given | Adam lr 1e-3, noise size 100 | my choice |
| Unlearning rounds / KD rounds / batch | not given | 20 / 5 / 64 | my choice, small |

Learning-rate choice: with lr 0.05 every model collapsed to one class (about 5.6% accuracy, rows indistinguishable). I tried FedAvg with lr 0.1, 0.2, 0.5 for 5 rounds and compared final **training** loss (3.699, 3.419, 3.393). I picked 0.2, because 0.5 gained little and risks instability. The lr=0.05 run's numbers are not used. This is a smoke-test setting, not a tuned configuration.

## 3. Smoke-test results (FEMNIST, 5 clients, forget client 0, 5 rounds)
Client train sizes 290, 222, 317, 346, 243; local test sizes 73, 56, 79, 87, 61 (so one test sample is about 1.1-1.8 percentage points).

| Method | Global Acc | Acc on Remaining | Acc on Forgotten |
|---|---|---|---|
| FedAvg (before unlearning) | 0.2107 | 0.1979 | 0.2603 |
| Retrain (gold standard) | 0.2191 | 0.2120 | 0.2466 |
| FedEraser | 0.2191 | 0.2261 | 0.1918 |
| Mimir (before unlearning) | 0.2331 | 0.2191 | 0.2877 |
| Mimir-Retrain (reference) | 0.2472 | 0.2403 | 0.2740 |
| Mimir (after data-free unlearning) | 0.2303 | 0.2155 | 0.2877 |

Definitions: Global Acc for FedAvg-family models is accuracy on the union of the 5 clients' local test sets; Remaining / Forgotten are pooled accuracy on those clients' local test sets. For Mimir rows each client uses its own descriptor; for Mimir-Retrain the forgotten client was never seen, so it is evaluated with the mean of the retained descriptors. FedEraser's naive replay (before calibration) had global accuracy 0.1433. Mimir unlearning took 15.3 s on CPU. Whole script: 32.7 s.

**What these numbers do and do not show.** The test passes its stated criterion (no crash, no NaN, nonzero accuracy for all methods). Everything else is weak evidence: models are barely trained (about 21-25% on 62 classes), a single seed was used, and the local test sets are tiny, so differences of a few points between rows are within noise. In particular, **Mimir's unlearning had no measurable effect here**: the forgotten-client accuracy is identical before and after (0.2877). The logged forgetting loss L_F stayed around 1e-4 to 7e-4, because after 5 rounds the descriptors have hardly diverged and the prompts for the forgotten and retained clients are nearly identical, so there is little to forget. Whether unlearning works must be tested at proper training length (Phase 5), not inferred from this table.

## 4. Ambiguities and decisions in the Mimir paper
1. **No per-client generators.** The task text described client-local generators; the paper has only one adversarial generator, trained at unlearning time. I followed the paper.
2. **Prompt attention matrix sizes** are loosely typed; with a single query and a single key the softmax would be a constant 1, making the prompt independent of the descriptor. I treat each feature dimension as one scalar token (attention is 512x512), which is a consistent reading of the stated shapes.
3. **L_K teacher:** Eq. 16 names the forgotten teacher, the text says the retained teacher. I used the retained teacher.
4. **tau** is both the KD temperature and a synchronization gap in the theory; I used it as the temperature.
5. **"Tl = 3"** (epochs or iterations), optimizer, number of rounds, generator architecture and sizes, T_u, T_k and learning rates for the generator are not specified; my choices are listed above.
6. **Peer-to-peer setting:** the paper unlearns between one retained and one forgotten client. To evaluate all remaining clients I sample a random retained client's descriptor at each distillation step. This is a generalization, not the paper's exact protocol.
7. **Which descriptor evaluates the forgotten client** after unlearning is not stated; I use the forgotten client's own descriptor.
8. The L2 penalties in Eq. 12 are applied as written (sum of squares), not averaged.

## 5. FedEraser notes
I implemented the idea (replay stored rounds; at each round the retained clients train briefly from the new model, keeping the new direction and the old per-layer step size), plus a naive replay for comparison and one extra FedAvg round. The Phase 2 task text describes a slightly simpler variant (re-aggregate stored updates, then calibrate with extra rounds); both parts are present. FedEraser requires the retained clients to have their data and the stored per-round updates, unlike Mimir. The third-party FedEraser repo (no license) was cloned for reference earlier in `third_party/` and nothing was copied.

## 6. Known limitations
- CPU only, 5 clients, 5 rounds, one seed. No numbers here are comparable with the paper.
- CIFAR-10 / Fashion-MNIST loaders were only checked for loading (shapes and sizes), not trained.
- Fed-Heart-Disease: **not available** (still pending the manual download in `docs/MANUAL_STEPS.md`). `load_heart` prints a warning and returns None; the FLamby code path is therefore **untested**.
- No attacks, membership inference, backdoor or weight-distance metrics are implemented yet.
- The paper's Table III/IV values were not extracted, so no reproduction comparison was possible.
- Mimir's unlearning in this implementation uses hyper-parameters I chose for the generator and student; they have not been tuned.

## 7. Needs GPU / more compute (Phase 5)
Full-length runs on 10-100 clients, CIFAR-10 and Fashion-MNIST at Dirichlet alpha 0.01/0.1/0.5, multiple seeds, long unlearning schedules, MIA and backdoor evaluation, and Fed-ISIC2019.
