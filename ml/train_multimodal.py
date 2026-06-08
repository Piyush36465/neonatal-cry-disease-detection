"""
Train the CNN + physio multimodal Keras model on folder-organized audio + ECG/RESP.

Supports:
  - Audio files (cry recordings) in --data-dir/<class>/ folders
  - ECG and RESP sensor data from --physio-csv with columns: filename, ecg, resp
  - Extracts 14 physiological features (7 from ECG + 7 from RESP)

Saves:
  --output-keras   (e.g. models/multimodal_cry.keras)
  --output-bundle  metadata joblib for the API (e.g. models/multimodal_bundle.joblib)

Usage:
  # With ECG/RESP CSV
  python ml/train_multimodal.py --physio-csv data/physio_data.csv
  
  # CSV format example (physio_data.csv):
  # filename,ecg,resp
  # healthy_01.wav,"[1.2, 0.8, 1.5, ...]","[0.5, 0.6, 0.7, ...]"
  # pathological_01.wav,"[...]","[...]"

Serve with:
  set MODEL_PATH=models/multimodal_bundle.joblib
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml.multimodal_features import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    N_MFCC,
    SAMPLE_RATE,
    TIME_FRAMES,
    mfcc_cnn_from_path,
)
from ml.multimodal_model import build_multimodal_model  # noqa: E402
from ml.physiological_features import (  # noqa: E402
    combine_physio_features,
    process_raw_sensor_data,
    validate_sensor_data,
)

# 14 features: 7 from ECG (mean, std, min, max, range, median, energy)
#           + 7 from RESP (mean, std, min, max, range, median, amplitude)
PHYSIO_DIM = 14


def collect_paths(data_dir: Path) -> tuple[list[Path], list[int], list[str]]:
    extensions = {".wav", ".flac", ".ogg", ".mp3"}
    classes: list[str] = []
    for p in sorted(data_dir.iterdir()):
        if p.is_dir():
            classes.append(p.name)
    if len(classes) < 2:
        raise SystemExit(
            f"Need at least 2 class folders under {data_dir}. "
            "Add audio under data/raw/<class>/ or use --data-dir."
        )

    class_to_idx = {name: i for i, name in enumerate(classes)}
    paths: list[Path] = []
    labels: list[int] = []
    for name in classes:
        folder = data_dir / name
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix.lower() in extensions:
                paths.append(f)
                labels.append(class_to_idx[name])

    if len(paths) < 4:
        raise SystemExit("Not enough audio files to train.")
    return paths, labels, classes


def load_physio_csv(
    csv_path: Path, data_dir: Path
) -> dict[str, np.ndarray]:
    """
    Load ECG and RESP data from CSV file.
    
    CSV format (header required):
      filename,ecg,resp
      audio_file.wav,"[1.2, 0.8, 1.5, ...]","[0.5, 0.6, 0.7, ...]"
    
    Returns dict[filename -> physio_features] where features are 14-dim vectors.
    """
    import csv
    
    physio_dict: dict[str, np.ndarray] = {}
    
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "filename" not in reader.fieldnames:
                raise ValueError("CSV must have 'filename', 'ecg', 'resp' columns")
            
            for i, row in enumerate(reader, start=2):  # Line counting starts at 2 (after header)
                filename = row.get("filename", "").strip()
                if not filename:
                    print(f"CSV line {i}: Empty filename, skipping")
                    continue
                
                try:
                    # Parse JSON arrays
                    ecg_str = row.get("ecg", "")
                    resp_str = row.get("resp", "")
                    
                    if not ecg_str or not resp_str:
                        print(f"CSV line {i}: Missing ECG or RESP for {filename}, using zeros")
                        physio_dict[filename] = np.zeros(PHYSIO_DIM, dtype=np.float32)
                        continue
                    
                    ecg_data = json.loads(ecg_str)
                    resp_data = json.loads(resp_str)
                    
                    # Extract features
                    ecg_arr, resp_arr = validate_sensor_data(ecg_data, resp_data)
                    features = combine_physio_features(ecg_arr, resp_arr)
                    
                    physio_dict[filename] = features.astype(np.float32)
                    
                except json.JSONDecodeError as e:
                    print(f"CSV line {i}: Invalid JSON in {filename}: {e}, using zeros")
                    physio_dict[filename] = np.zeros(PHYSIO_DIM, dtype=np.float32)
                except Exception as e:
                    print(f"CSV line {i}: Error processing {filename}: {e}, using zeros")
                    physio_dict[filename] = np.zeros(PHYSIO_DIM, dtype=np.float32)
    
    except FileNotFoundError:
        raise SystemExit(f"Physio CSV file not found: {csv_path}")
    except Exception as e:
        raise SystemExit(f"Error reading physio CSV: {e}")
    
    return physio_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multimodal Keras cry classifier")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_ROOT / "data" / "raw",
        help="Directory with one subfolder per class",
    )
    parser.add_argument(
        "--physio-csv",
        type=Path,
        default=None,
        help="CSV file with ECG/RESP data: columns=filename,ecg,resp where ecg/resp are JSON arrays",
    )
    parser.add_argument(
        "--output-keras",
        type=Path,
        default=_ROOT / "models" / "multimodal_cry.keras",
        help="Path for SavedModel / .keras weights",
    )
    parser.add_argument(
        "--output-bundle",
        type=Path,
        default=_ROOT / "models" / "multimodal_bundle.joblib",
        help="Joblib metadata + relative path to keras file (for API)",
    )
    parser.add_argument("--physio-dim", type=int, default=PHYSIO_DIM)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)

    paths, y_idx, classes = collect_paths(args.data_dir.resolve())
    num_classes = len(classes)

    # Load ECG/RESP data if CSV provided
    physio_dict: dict[str, np.ndarray] = {}
    if args.physio_csv is not None:
        if args.physio_csv.is_file():
            print(f"Loading physiological data from {args.physio_csv}")
            physio_dict = load_physio_csv(args.physio_csv, args.data_dir)
            print(f"Loaded physio data for {len(physio_dict)} samples")
        else:
            print(f"Physio CSV not found: {args.physio_csv}, using zeros")

    Xa_list: list[np.ndarray] = []
    Xp_list: list[np.ndarray] = []
    y_list: list[int] = []
    
    for i, p in enumerate(paths):
        try:
            t = mfcc_cnn_from_path(
                p,
                time_frames=TIME_FRAMES,
                n_mfcc=N_MFCC,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                sample_rate=SAMPLE_RATE,
            )
            Xa_list.append(t[0])
            y_list.append(y_idx[i])
            
            # Get physio features if available, otherwise use zeros
            filename = p.name
            if filename in physio_dict:
                Xp_list.append(physio_dict[filename])
            else:
                Xp_list.append(np.zeros(args.physio_dim, dtype=np.float32))
                
        except Exception as e:
            print(f"Skip {p}: {e}")

    if len(Xa_list) < 4:
        raise SystemExit("Too few files after feature extraction.")

    Xa = np.stack(Xa_list, axis=0)
    Xp = np.stack(Xp_list, axis=0) if Xp_list else np.zeros((len(Xa_list), args.physio_dim), dtype=np.float32)
    y_arr = np.asarray(y_list, dtype=np.int64)
    y_cat = to_categorical(y_arr, num_classes=num_classes)

    _, counts = np.unique(y_arr, return_counts=True)
    strat = y_arr if int(counts.min()) >= 2 else None
    Xa_train, Xa_val, Xp_train, Xp_val, y_train, y_val = train_test_split(
        Xa,
        Xp,
        y_cat,
        test_size=0.2,
        random_state=args.seed,
        stratify=strat,
    )

    audio_shape = (TIME_FRAMES, N_MFCC, 1)
    physio_shape = (args.physio_dim,)
    model = build_multimodal_model(audio_shape, physio_shape, num_classes)
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"\nTraining multimodal model:")
    print(f"  Audio shape: {audio_shape}")
    print(f"  Physio shape: {physio_shape}")
    print(f"  Classes: {num_classes} {classes}")
    print(f"  Training samples: {len(Xa_train)}, Validation samples: {len(Xa_val)}\n")

    model.fit(
        [Xa_train, Xp_train],
        y_train,
        validation_data=([Xa_val, Xp_val], y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
    )

    args.output_keras.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output_keras)

    keras_rel = args.output_keras.resolve().relative_to(_ROOT)
    bundle = {
        "kind": "keras_multimodal",
        "keras_path": str(keras_rel).replace("\\", "/"),
        "classes": classes,
        "physio_dim": args.physio_dim,
        "time_frames": TIME_FRAMES,
        "n_mfcc": N_MFCC,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "sample_rate": SAMPLE_RATE,
    }
    joblib.dump(bundle, args.output_bundle)
    print(f"\nSaved Keras model to {args.output_keras}")
    print(f"Saved API bundle to {args.output_bundle}")
    print(f"Classes ({num_classes}): {classes}")
    print("Run API with: set MODEL_PATH=models/multimodal_bundle.joblib")


if __name__ == "__main__":
    main()
