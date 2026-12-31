# Screening and Auditing Federated Unlearning: An Empirical Study of Backdoor Removal, Request Defense, Verification, and the Cost of Differential Privacy

Author: Sanjani Subramani

Code and paper draft for an empirical study of federated unlearning: a screen for malicious unlearning requests, a hash-chain and Pedersen-commitment audit log, backdoor-removal measurements, and a study of certified differential privacy (DP).

*This repository is under active development.* All reported numbers are preliminary (FEMNIST only, seed 42, small CPU runs); full-scale runs are pending.

## Summary of findings

- On standard federated learning, retraining and FedEraser-style replay remove a backdoor (98.9% to 1.5% and 5.1%; 4.0% with our noise-free replay, at a cost in accuracy).
- The request screen recognises most, not all, poisoned requesters, with occasional false alarms. In a simplified unlearning-as-attack (forgetting camouflage samples unmasks a backdoor) it rejected the attacker in 6 of 10 harmful five-client runs and in the 1 harmful fifty-client run (FedEraser), so it reduces the harm but does not reliably prevent it.
- The verifier rejects every manipulation tried, but accepts a model that was never unlearned: it checks the log, not forgetting.
- Certified DP does not work at this scale: at epsilon = 10 the weights become non-finite, and its guarantee covers the retained clients, not the forgotten one.
- Data-free personalized unlearning (Mimir, our re-implementation) was unstable and did not remove the backdoor; it is kept as a studied hard case.

## Project structure

```
configs/        YAML experiment configs (femnist, cifar10_alpha01/05, fmnist_alpha01, heart)
data/splits/    committed client-split indices (raw data and caches are not committed)
docs/           data card, method specs, phase reports, submission checklist
paper/          IEEEtran LaTeX source (main.tex, references.bib, tables/, figures/)
results/        saved outputs of the scripts; the paper's numbers come from here
scripts/        smoke tests, run_experiment.py, run_ablation.py, aggregate_results.py, Colab setup
src/fl/         FedAvg framework and data loading
src/models/     CNN / MLP, prompt generator, data generator
src/baselines/  FedAvg, Retrain, FedEraser, Mimir, Mimir unlearning
src/attacks/    FUIA, membership inference, backdoor attack
src/proposed/   request screen, verification, DP replay (FedEraser base), Mimir-based DP variant, RDP accountant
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
4. The measurements used in the paper (CPU):
   ```
   python -I scripts/eval_proposed.py --scenario backdoor
   python -I scripts/eval_proposed.py --scenario clean --config configs/femnist.yaml --clients 50 --rounds 80 \
       --local-epochs 2 --lr 0.1 --forget 0,1,2 --ck <dir with cached fedavg.pt> --refs <dir with retrain/ JSONs>
   python -I scripts/eval_defense.py --base federaser
   python -I scripts/eval_verification.py
   python -I scripts/eval_camouflage.py --setting five
   python -I scripts/eval_camouflage.py --setting fifty
   python -I scripts/make_paper_assets.py
   ```
5. Full experiments (GPU, Colab/Kaggle): run `bash scripts/colab_setup.sh`, then
   ```
   python -I scripts/run_experiment.py --config configs/femnist.yaml --seed 42 --gpu
   python -I scripts/run_ablation.py --config configs/femnist.yaml --seed 42 --gpu
   python -I scripts/aggregate_results.py
   ```
   Runs resume automatically. The `--gpu` path is experimental and has not been tested.
6. Paper: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`

## Citation

Placeholder, to be updated after publication:

```bibtex
@article{subramani2026screening,
  author  = {Sanjani Subramani},
  title   = {Screening and Auditing Federated Unlearning: An Empirical Study of Backdoor Removal, Request Defense, Verification, and the Cost of Differential Privacy},
  journal = {manuscript in preparation},
  year    = {2026}
}
```
