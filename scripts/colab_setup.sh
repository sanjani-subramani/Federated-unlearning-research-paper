#!/usr/bin/env bash
# One-shot setup for a fresh Google Colab / Kaggle VM:   !bash scripts/colab_setup.sh
set -e
cd "$(dirname "$0")/.."
echo "== GPU =="; nvidia-smi -L 2>/dev/null || echo "no GPU visible (Runtime > Change runtime type > GPU)"
echo "== python packages =="
if ! python -m pip install -q -r requirements.txt; then
  echo "WARNING: the pinned versions in requirements.txt could not be installed on this VM; installing the same packages unpinned."
  python -m pip install -q $(sed 's/[=<>].*//' requirements.txt | tr '\n' ' ')
fi
echo "== data =="
python -I scripts/download_femnist.py
python -I scripts/download_hf_datasets.py
python -I scripts/generate_splits.py
cat <<'MSG'

Setup finished. Run an experiment (resumes automatically if the runtime is cut off):
  python -I scripts/run_experiment.py --config configs/femnist.yaml --seed 42 --gpu
  python -I scripts/run_experiment.py --config configs/cifar10_alpha01.yaml --seed 42 --gpu
  python -I scripts/run_ablation.py   --config configs/femnist.yaml --seed 42 --gpu
  python -I scripts/aggregate_results.py
Repeat with --seed 123 and --seed 456. Save results/ and checkpoints/ to Google Drive between sessions.
Note: --gpu is experimental (the CPU-only dev machine could not test it); if it errors, run without it and report the traceback.
Fed-Heart-Disease needs you to accept the FLamby/UCI terms yourself: see docs/MANUAL_STEPS.md.
MSG
