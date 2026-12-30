# Privacy-Certified, Adaptive-Adversary-Resilient, and Verifiable Data-Free Personalized Federated Unlearning

Author: Sanjani Subramani

Code and paper draft for a differentially private, request-screened and auditable extension of the data-free personalized federated unlearning method Mimir.

*This repository is under active development.* Full-scale experimental results are pending; the numbers in the paper draft come from a small CPU smoke test and are labelled as preliminary.

## Abstract

Federated unlearning removes a client's influence from a trained federated model so that data-protection rules such as the right to be forgotten can be honoured without retraining. Recent work shows that unlearning is itself an attack surface: a curious server can reconstruct forgotten samples from the parameter change, a malicious client can poison the model and trigger the damage with an unlearning request, and nobody can check what the server did. Existing defenses treat these problems separately and, to the best of the author's knowledge, none targets data-free unlearning for personalized models. This work builds on Mimir with three layers: a differentially private unlearning distillation with a Renyi-DP accountant, an anomaly detector that screens each unlearning request from the requester's training-time update norms and directions, and a hash-chained log with Pedersen commitments that lets an auditor check log integrity and the retained-only reference aggregation (not actual forgetting). A CPU smoke test on five FEMNIST clients shows that budget accounting, proof verification and rejection of a poisoned requester work as designed, while utility drops under noise and no privacy gain against the evaluated attacks is yet shown. In larger local runs neither Mimir unlearning nor the proposed method moves the model towards retraining or removes a backdoor.

## Project structure

```
configs/        YAML experiment configs (femnist, cifar10_alpha01/05, fmnist_alpha01, heart)
data/splits/    committed client-split indices (raw data and caches are not committed)
docs/           data card, method specs, phase reports, submission checklist
paper/          IEEEtran LaTeX source (main.tex, references.bib, tables/, figures/)
results/        outputs of scripts (smoke tests, phase 1 statistics)
scripts/        smoke tests, run_experiment.py, run_ablation.py, aggregate_results.py, Colab setup
src/fl/         FedAvg framework and data loading
src/models/     CNN / MLP, prompt generator, data generator
src/baselines/  FedAvg, Retrain, FedEraser, Mimir, Mimir unlearning
src/attacks/    FUIA, membership inference, backdoor attack
src/proposed/   DP unlearning, RDP accountant, defense, verification, framework
src/experiments/ shared helpers of the runners
```

## How to run

1. Install requirements (Python 3.12 was used): `pip install -r requirements.txt`
2. Download data and check splits:
   ```
   python -I scripts/download_femnist.py
   python -I scripts/download_hf_datasets.py
   python -I scripts/generate_splits.py
   ```
   Fed-Heart-Disease needs you to accept its terms yourself (see `docs/MANUAL_STEPS.md`).
3. Smoke tests (CPU, minutes):
   ```
   python -I scripts/smoke_test.py
   python -I scripts/smoke_test_attacks.py
   python -I scripts/smoke_test_proposed.py
   ```
4. Full experiments (GPU, Colab/Kaggle): run `bash scripts/colab_setup.sh`, then
   ```
   python -I scripts/run_experiment.py --config configs/femnist.yaml --seed 42 --gpu
   python -I scripts/run_ablation.py --config configs/femnist.yaml --seed 42 --gpu
   python -I scripts/aggregate_results.py
   ```
   Runs resume automatically. The `--gpu` path is experimental and has not been tested.
5. Paper: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`

## Citation

Placeholder, to be updated after publication:

```bibtex
@article{subramani2026privacycertified,
  author  = {Sanjani Subramani},
  title   = {Privacy-Certified, Adaptive-Adversary-Resilient, and Verifiable Data-Free Personalized Federated Unlearning},
  journal = {manuscript in preparation},
  year    = {2026}
}
```
