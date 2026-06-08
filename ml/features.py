"""MFCC feature extraction for cry audio — must match training and inference."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import librosa
import numpy as np

SAMPLE_RATE = 22050
N_MFCC = 13
HOP_LENGTH = 512
N_FFT = 2048


def extract_mfcc_vector(y: np.ndarray, sr: int) -> np.ndarray:
    """Return a fixed-length vector: mean and std of MFCCs over time."""
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("Empty audio buffer")

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    mean = np.mean(mfcc, axis=1)
    std = np.std(mfcc, axis=1)
    return np.concatenate([mean, std]).astype(np.float32)


def features_from_path(path: Union[str, Path]) -> np.ndarray:
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return extract_mfcc_vector(y, sr)


def features_from_bytes(data: bytes) -> np.ndarray:
    y, sr = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
    return extract_mfcc_vector(y, sr)
