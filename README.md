# Privacy-Certified, Adversary-Resilient, Verifiable Data-Free Personalized Federated Unlearning

Author: Sanjani Subramani

Research project on data-free federated unlearning for personalized models. The base method is
Mimir (IEEE TMC 2025, DOI 10.1109/TMC.2025.3570018). Later phases study model inversion,
membership inference and malicious unlearning requests against federated unlearning, and
verifiable unlearning.

Status: Phase 1 (setup, real data, existing code survey). No experiments have been run yet.

## Folder layout

| Folder | Purpose |
|---|---|
| `data/` | Local datasets (not committed). `data/splits/` holds small split-index files that ARE committed. |
| `src/` | Project source code (data preparation, later: models, unlearning, attacks) |
| `configs/` | Experiment configuration files |
| `experiments/` | Experiment scripts |
| `results/` | Saved outputs of every script run (Phase 1 outputs in `results/phase1/`) |
| `figures/` | Generated figures |
| `paper/` | Paper drafts |
| `docs/` | Data card, code sources, phase reports |
| `third_party/` | Clones of other people's code (not committed) |

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Note: the pinned torch build is the CPU build. All random seeds default to 42.
