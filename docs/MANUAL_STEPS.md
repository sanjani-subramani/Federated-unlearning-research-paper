# Steps you must do by hand (license acceptance)

Author: Sanjani Subramani. These datasets were NOT downloaded because FLamby's scripts ask the
user to confirm that they have read and accepted the data terms, and that confirmation must come from you.

## A. Fed-Heart-Disease (small; UCI Heart Disease, 4 hospital centres)

- Source: https://archive.ics.uci.edu/dataset/45/heart+disease  (FLamby's script lists the older link
  https://archive-beta.ics.uci.edu/ml/datasets/heart+disease)
- License printed by FLamby's script: CC BY 4.0. Four small files (cleveland, hungarian, switzerland, va), md5-checked by the script.
- FLamby is already installed in `.venv` (editable, from `third_party/FLamby`, MIT license) and the `wget` package is installed.

Steps:
1. Read the dataset terms at the UCI link above.
2. In PowerShell, from the project root:
   ```
   .\.venv\Scripts\python.exe third_party\FLamby\flamby\datasets\fed_heart_disease\dataset_creation_scripts\download.py --output-folder data\raw\heart
   ```
3. When asked "Have you taken the time to read and accept the data terms ... (y/n)", answer `y` only if you accept.
4. Tell me when done. Then I will verify the 4 centres and their sample counts.

Caveat: this script uses an old UCI path (`archive.ics.uci.edu/ml/machine-learning-databases/...`). It may redirect or fail; if it does, tell me the exact error and I will record it.

## B. Fed-ISIC2019 (large; NOT downloaded)

- Official page: https://challenge.isic-archive.com/data/  (2019 section)
- License: CC BY-NC 4.0 (non-commercial, attribution required). FLamby also asks you to accept the HAM10000 terms on Harvard Dataverse: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
- Measured size (HTTP HEAD request, saved in `results/phase1/isic2019_remote_check.txt`):
  - ISIC_2019_Training_Input.zip: 9,771,618,190 bytes (about 9.8 GB), over the 5 GB limit, so it needs your explicit OK
  - ISIC_2019_Training_Metadata.csv: 1,214,351 bytes
  - ISIC_2019_Training_GroundTruth.csv: 1,291,479 bytes
- FLamby README datasheet: 23,247 images used, 6 centres (BCN, HAM_vidir_molemax, HAM_vidir_modern, HAM_rosendahl, MSK, HAM_vienna_dias).
- Known problem: `download_isic.py` in FLamby (commit edac54d) points to `isic-challenge-data.s3.amazonaws.com/2019/...`, which now returns a "Moved" HTML page, and it calls wget with `--no-check-certificate`. The current URLs are `https://isic-archive.s3.amazonaws.com/challenges/2019/<file>`. The script will need a URL patch before it works; I have not changed it.

Steps:
1. Read and accept the ISIC 2019 terms and the HAM10000 terms yourself.
2. Tell me if you approve the ~9.8 GB download (rule: I ask for anything over 5 GB). You have 455 GB free on C:.
3. After approval I will patch the URLs in a local copy, download, and run FLamby's `resize_images.py` (adds color constancy, resizes to 224 px short edge).
4. Compute: this machine has no GPU, so training on ISIC should run on Colab or Kaggle (see `results/phase1/hardware.txt`).
