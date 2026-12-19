# Phase 1 report

Author: Sanjani Subramani. Date: 2026-12-19. Every number below comes from a script output saved in `results/phase1/`.

## What was done
- Step 0: repo initialised inside this folder (the parent home folder is also a git repo; this one is separate), `.gitignore` written first, remote `origin` was empty so nothing needed merging, first push OK. Authorship check showed author Sanjani Subramani and a plain message.
- Step 1: hardware (`results/phase1/hardware.txt`, `src/hardware_report.py`).
- Step 2: folders, `.venv` (not committed), pinned `requirements.txt`, README.
- Step 3: FEMNIST (a), CIFAR-10 and Fashion-MNIST (b) done. Heart (c) and ISIC (d) NOT downloaded, see below.
- Step 4: label histograms, image grids (`figures/phase1/`), per-client counts and checksums (`results/phase1/checksums.json`).
- Step 5: `docs/DATA_CARD.md`. Step 6: `docs/CODE_SOURCES.md`.

## Hardware (from hardware.txt)
Windows 11 (10.0.26300), Python 3.12.9, Intel Core i7-1360P (12 cores, 16 logical), 15.65 GB RAM, 487.85 GB (GiB-based, 455.86 by another tool) free on C:, GPU: Intel Iris Xe only; `torch.cuda.is_available()` = False; nvidia-smi not found.
Recommendation: no usable CUDA GPU. Small runs (FEMNIST, Fashion-MNIST, Heart) are feasible on CPU. CIFAR-10 and especially Fed-ISIC2019 should run on Google Colab or Kaggle GPUs.

## Numbers
- FEMNIST: 814,277 samples, 3,597 writers, 62 classes. Per writer: mean 226.38, std 88.85, min 18, max 583. Subset (seed 42, writers with at least 100 samples, 3,558 eligible): 100 writers, 24,654 samples, mean 246.54, std 94.23, min 102, max 433.
- CIFAR-10 (50,000) and Fashion-MNIST (60,000) train sets, 10 clients, alpha 0.01/0.1/0.5: client sizes are listed in `docs/DATA_CARD.md` and `results/phase1/dirichlet_summary.json`. Smallest clients: CIFAR-10 alpha 0.01 has one client with 37 samples; Fashion-MNIST alpha 0.01 has clients with 179 and 206.
- Each Dirichlet split was verified to be an exact partition of the training indices.

## What failed or is blocked
1. torchvision CIFAR-10 download failed: the host's TLS certificate has expired. I did not disable verification; I used the Hugging Face mirrors `uoft-cs/cifar10` and `zalando-datasets/fashion_mnist`. Indices refer to the HF row order.
2. Fed-Heart-Disease: not downloaded. FLamby's script asks you to confirm you accepted the data terms; I cannot do that for you. FLamby is installed. The 4-centre counts are therefore unverified.
3. Fed-ISIC2019: not downloaded, as instructed. About 9.77 GB (9,771,618,190 bytes) and CC BY-NC 4.0. FLamby's download script uses outdated URLs (they now return a "Moved" page) and `--no-check-certificate`.
4. First push of the third commit dropped once with a DNS error; the retry worked. No credentials were requested.
5. Official code was not found for Mimir, ZeroFU, FUIA, PVFUnlearn (details in `docs/CODE_SOURCES.md`).

## What you must do by hand
See `docs/MANUAL_STEPS.md`: (a) run the Heart download and accept the terms if you agree; (b) accept ISIC 2019 and HAM10000 terms and approve the 9.8 GB download; (c) consider emailing the Mimir/ZeroFU and FUIA authors for code; (d) give me the exact PVFUnlearn title.

## Risks for Phase 2
- No official Mimir code: it must be reimplemented from the paper, so reproducing its reported numbers is a risk.
- FedMUA and FedEraser repos have no license; reuse is legally unclear.
- CPU-only machine: heavy experiments need Colab/Kaggle.
- Dirichlet alpha=0.01 gives near-degenerate clients (e.g. 37 samples); forgetting-client choice matters.
- HF row order differs possibly from torchvision order; do not mix the two.
- FEMNIST subset uses one fixed 100-writer draw; results depend on it.
- BibTeX entries in the data card (except FLamby's) were typed by hand and need checking.
- Python/torch versions are very new (torch 2.16 CPU); `requirements.txt` pins what was installed.
