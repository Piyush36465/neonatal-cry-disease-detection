Optional datasets (not committed)
----------------------------------

Donate-a-Cry (cleaned / updated, infant cry causes)
  Run from project root:
    python scripts/setup_donateacry_dataset.py

  Audio is placed under: data/datasets/donateacry/
  Classes: belly_pain, burping, discomfort, hungry, tired

  Train the classifier on this layout:
    python ml/train.py --data-dir data/datasets/donateacry

  Upstream: https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data
  License: Open Database License (ODbL) — see repository README.

The default demo layout remains data/raw/healthy and data/raw/pathological
(synthetic generator: python scripts/generate_demo_dataset.py).
