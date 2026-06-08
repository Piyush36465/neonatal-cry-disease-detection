"""
Train a cry classifier from folder-organized WAV files.

Expected layout:
  data/raw/<class_name>/*.wav

Example classes: healthy, pathological
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Allow running as script from repo root or ml/
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml.features import features_from_path  # noqa: E402


def collect_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    extensions = {".wav", ".flac", ".ogg", ".mp3"}
    classes: list[str] = []
    for p in sorted(data_dir.iterdir()):
        if p.is_dir():
            classes.append(p.name)
    if len(classes) < 2:
        raise SystemExit(
            f"Need at least 2 class folders under {data_dir}. "
            "Run: python scripts/generate_demo_dataset.py"
        )

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    class_to_idx = {name: i for i, name in enumerate(classes)}

    for name in classes:
        folder = data_dir / name
        files = [
            f
            for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ]
        for f in files:
            try:
                vec = features_from_path(f)
            except Exception as e:
                print(f"Skip {f}: {e}")
                continue
            X_list.append(vec)
            y_list.append(class_to_idx[name])

    if len(X_list) < 4:
        raise SystemExit(
            "Not enough audio files to train. Add WAVs under data/raw/<class>/ "
            "or run scripts/generate_demo_dataset.py"
        )

    return np.stack(X_list), np.asarray(y_list, dtype=np.int64), classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Train neonatal cry classifier")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_ROOT / "data" / "raw",
        help="Directory with one subfolder per class",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "models" / "cry_classifier.joblib",
        help="Path to save trained bundle",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    X, y, classes = collect_dataset(args.data_dir.resolve())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=args.seed, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=args.seed,
        class_weight="balanced_subsample",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=classes))

    bundle = {
        "model": clf,
        "classes": classes,
        "feature": "mfcc_mean_std_13",
        "sample_rate": 22050,
    }
    joblib.dump(bundle, args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
