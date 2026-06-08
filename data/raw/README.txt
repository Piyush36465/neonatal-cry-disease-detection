Training data layout
--------------------
Put audio files in one subfolder per class name. Folder name = class label used by the model.

Examples:
  healthy/       -> WAV, FLAC, OGG, MP3 files for "healthy" cries
  pathological/  -> files for "pathological" (or rename to match your study)

You need at least two class folders and several files per class.

Demo: run from project root:
  python scripts/generate_demo_dataset.py

Then train:
  python ml/train.py

Donate-a-Cry (optional, real infant cries by cause):
  python scripts/setup_donateacry_dataset.py
  python ml/train.py --data-dir data/datasets/donateacry
  See data/datasets/README.txt
