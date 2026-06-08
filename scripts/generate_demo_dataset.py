"""
Create synthetic WAV clips under data/raw/healthy and data/raw/pathological
so you can train and test the pipeline without real clinical data.

Replace these folders with real labeled cries (e.g. Chillanto, ICSD, or Kaggle) for research use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SR = 22050
DURATION_S = 1.2


def synth_clip(seed: int, kind: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SR * DURATION_S)
    t = np.arange(n, dtype=np.float64) / SR
    if kind == "healthy":
        f0 = 350 + rng.normal(0, 25)
        sig = 0.4 * np.sin(2 * np.pi * f0 * t)
        sig += 0.08 * np.sin(2 * np.pi * f0 * 2.1 * t)
    else:
        f0 = 520 + rng.normal(0, 40)
        sig = 0.45 * np.sin(2 * np.pi * f0 * t)
        sig += 0.18 * np.sin(2 * np.pi * f0 * 3.3 * t)
        sig += 0.06 * rng.standard_normal(n)
    sig += 0.02 * rng.standard_normal(n)
    sig /= np.max(np.abs(sig)) + 1e-9
    return (sig * 32767).astype(np.int16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=40, help="WAV files per class")
    parser.add_argument(
        "--out",
        type=Path,
        default=_ROOT / "data" / "raw",
        help="Output root (creates healthy/ and pathological/)",
    )
    args = parser.parse_args()

    healthy_dir = args.out / "healthy"
    path_dir = args.out / "pathological"
    healthy_dir.mkdir(parents=True, exist_ok=True)
    path_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.per_class):
        wavfile.write(healthy_dir / f"demo_healthy_{i:03d}.wav", SR, synth_clip(1000 + i, "healthy"))
        wavfile.write(path_dir / f"demo_pathological_{i:03d}.wav", SR, synth_clip(5000 + i, "pathological"))

    print(f"Wrote {args.per_class} files per class under {args.out}")


if __name__ == "__main__":
    main()
