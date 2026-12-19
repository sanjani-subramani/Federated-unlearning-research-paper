# Data card (Phase 1)

Author: Sanjani Subramani. All numbers below are copied from scripts that were run; the output files are in `results/phase1/`.
BibTeX entries other than FLamby's (copied from its README) were typed by hand: **verify them against the publishers before submission.**

Summary

| Dataset | Client split | Status |
|---|---|---|
| FEMNIST | NATURAL (writer_id) | downloaded, 100-writer subset selected |
| CIFAR-10 | ARTIFICIAL (Dirichlet of real images) | downloaded, splits saved |
| Fashion-MNIST | ARTIFICIAL (Dirichlet of real images) | downloaded, splits saved |
| FLamby Fed-Heart-Disease | NATURAL (4 hospitals) | NOT downloaded: license prompt must be accepted by you (`docs/MANUAL_STEPS.md`) |
| FLamby Fed-ISIC2019 | NATURAL (6 centres) | NOT downloaded (about 9.8 GB, license) |

## FEMNIST (LEAF)
- Source: https://huggingface.co/datasets/flwrlabs/femnist (preprocessed NIST SD 19; benchmark from https://leaf.cmu.edu/). Load script: `src/prepare_femnist.py`.
- License: BSD 2-Clause (as stated on the Hugging Face dataset card).
- Split: **NATURAL**. Each `writer_id` is one client.
- Size: 814,277 samples, 3,597 writers, 62 classes, 28x28 grayscale. Samples per writer: mean 226.38, std 88.85, min 18, max 583, median 178. Writers with at least 100 samples: 3,558 (`results/phase1/femnist_stats.json`).
- Subset: 100 writers drawn with seed 42 from writers with at least 100 samples. 24,654 samples; per writer mean 246.54, std 94.23, min 102, max 433. Writer ids and row indices into the HF `train` split: `data/splits/femnist_clients.json`.
- Preprocessing: none applied yet (raw 28x28 images as distributed). The HF card states the data is already preprocessed from NIST SD 19 in an MNIST-like way.
- Citation:
```bibtex
@article{caldas2018leaf,
  title={LEAF: A Benchmark for Federated Settings},
  author={Caldas, Sebastian and Duddu, Sai Meher Karthik and Wu, Peter and Li, Tian and Kone{\v{c}}n{\'y}, Jakub and McMahan, H. Brendan and Smith, Virginia and Talwalkar, Ameet},
  journal={arXiv preprint arXiv:1812.01097},
  year={2018}
}
```

## CIFAR-10
- Source used: https://huggingface.co/datasets/uoft-cs/cifar10 (train: 50,000 images, 10 classes, 32x32 RGB). The torchvision download host (cs.toronto.edu) had an expired TLS certificate on 2026-12-19, so the Hugging Face copy was used; certificate verification was not disabled.
- License: the Hugging Face card lists it as "unknown"; the original release states no formal license. Cite the technical report.
- Split: **ARTIFICIAL**. Dirichlet label-skew over classes, 10 clients, alpha in {0.01, 0.1, 0.5}, seed 42, train set only. Each class's samples are divided among clients using proportions from Dirichlet(alpha); the draw is repeated until every client has at least 10 samples (alpha 0.01 needed 13 draws; the others 1). Files: `data/splits/cifar10_dirichlet_alpha{0.01,0.1,0.5}.json`.
- Client sizes: alpha 0.01: 4999, 4589, 2146, 7692, 3790, 10406, 6335, 5000, 37, 5006. alpha 0.1: 9348, 8299, 4056, 1750, 4471, 4484, 5121, 1593, 9828, 1050. alpha 0.5: 3597, 5704, 2879, 2857, 6512, 4084, 7936, 4043, 3670, 8718. All three are checked to be an exact partition of the 50,000 training indices (`results/phase1/dirichlet_verification.json`).
- Preprocessing: none yet. Index order is the order of the Hugging Face `train` split, which is not guaranteed identical to torchvision's order; always use the HF copy with these indices.
- Citation:
```bibtex
@techreport{krizhevsky2009learning,
  title={Learning Multiple Layers of Features from Tiny Images},
  author={Krizhevsky, Alex and Hinton, Geoffrey},
  year={2009},
  institution={University of Toronto}
}
```

## Fashion-MNIST
- Source used: https://huggingface.co/datasets/zalando-datasets/fashion_mnist (train: 60,000 images, 10 classes, 28x28 grayscale). Original: https://github.com/zalandoresearch/fashion-mnist
- License: MIT (per the Hugging Face card).
- Split: **ARTIFICIAL**, same Dirichlet procedure and constraints as CIFAR-10 (alpha 0.01 needed 2 draws; others 1). Files: `data/splits/fmnist_dirichlet_alpha*.json`.
- Client sizes: alpha 0.01: 206, 5816, 179, 4821, 12179, 4659, 7071, 8070, 5029, 11970. alpha 0.1: 12552, 2493, 13254, 4897, 4572, 933, 5674, 5076, 6435, 4114. alpha 0.5: 10309, 5958, 6754, 8712, 5251, 4719, 4372, 8401, 3402, 2122.
- Preprocessing: none yet.
- Citation:
```bibtex
@article{xiao2017fashion,
  title={Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms},
  author={Xiao, Han and Rasul, Kashif and Vollgraf, Roland},
  journal={arXiv preprint arXiv:1708.07747},
  year={2017}
}
```

## FLamby Fed-Heart-Disease (not yet downloaded)
- Source: UCI Heart Disease, https://archive.ics.uci.edu/dataset/45/heart+disease, packaged by FLamby https://github.com/owkin/FLamby (MIT license).
- License: CC BY 4.0 (as printed by FLamby's download script).
- Split: **NATURAL**, 4 hospital centres (Cleveland, Hungarian, Switzerland, VA). Sample counts per centre: NOT VERIFIED yet, because the download needs your license confirmation.
- Citations: UCI, Janosi, Steinbrunn, Pfisterer, Detrano (1988), Heart Disease, UCI Machine Learning Repository; and FLamby:
```bibtex
@inproceedings{NEURIPS2022_232eee8e,
 author = {Ogier du Terrail, Jean and Ayed, Samy-Safwan and Cyffers, Edwige and Grimberg, Felix and He, Chaoyang and Loeb, Regis and Mangold, Paul and Marchand, Tanguy and Marfoq, Othmane and Mushtaq, Erum and Muzellec, Boris and Philippenko, Constantin and Silva, Santiago and Tele\'{n}czuk, Maria and Albarqouni, Shadi and Avestimehr, Salman and Bellet, Aur\'{e}lien and Dieuleveut, Aymeric and Jaggi, Martin and Karimireddy, Sai Praneeth and Lorenzi, Marco and Neglia, Giovanni and Tommasi, Marc and Andreux, Mathieu},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {S. Koyejo and S. Mohamed and A. Agarwal and D. Belgrave and K. Cho and A. Oh},
 pages = {5315--5334},
 publisher = {Curran Associates, Inc.},
 title = {FLamby: Datasets and Benchmarks for Cross-Silo Federated Learning in Realistic Healthcare Settings},
 url = {https://proceedings.neurips.cc/paper_files/paper/2022/file/232eee8ef411a0a316efa298d7be3c2b-Paper-Datasets_and_Benchmarks.pdf},
 volume = {35},
 year = {2022}
}
```

## FLamby Fed-ISIC2019 (not downloaded)
- Source: https://challenge.isic-archive.com/data/ (2019), plus HAM10000 on Harvard Dataverse (doi:10.7910/DVN/DBW86T) for centre extraction.
- License: CC BY-NC 4.0 (non-commercial; attribution required; the HAM10000 terms apply too).
- Split: **NATURAL**, 6 centres. FLamby's README datasheet reports 23,247 images (train/test per centre (9930/2483), (3163/791), (2691/672), (1807/452), (655/164), (351/88)). These are FLamby's claims, not verified by us.
- Size: Training_Input.zip is 9,771,618,190 bytes (`results/phase1/isic2019_remote_check.txt`).
- Preprocessing (FLamby): images resized to 224 px short edge, with color constancy.
- Citations: Tschandl, Rosendahl, Kittler, Sci. Data 5, 180161 (2018), doi:10.1038/sdata.2018.161; Codella et al., arXiv:1710.05006 (2017); Hernandez-Perez et al., BCN20000, Sci. Data 11(1):641 (2024); plus the FLamby BibTeX above.
