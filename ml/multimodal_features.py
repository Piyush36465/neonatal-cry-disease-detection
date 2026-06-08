"""MFCC tensor (time × coeffs × channel) for the multimodal CNN — must match training."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import librosa
import numpy as np

# Defaults aligned with ml/features.py
SAMPLE_RATE = 22050
N_MFCC = 13
HOP_LENGTH = 512
N_FFT = 2048
TIME_FRAMES = 130


def mfcc_cnn_tensor(
    y: np.ndarray,
    sr: int,
    *,
    time_frames: int = TIME_FRAMES,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Return float32 array of shape (1, time_frames, n_mfcc, 1)."""
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("Empty audio buffer")

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    # (n_mfcc, T) -> (T, n_mfcc)
    x = mfcc.T.astype(np.float32)
    if x.shape[0] >= time_frames:
        x = x[:time_frames, :]
    else:
        pad = time_frames - x.shape[0]
        x = np.pad(x, ((0, pad), (0, 0)), mode="constant")
    return x.reshape(1, time_frames, n_mfcc, 1)


def mfcc_cnn_from_path(
    path: Union[str, Path],
    *,
    time_frames: int = TIME_FRAMES,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    y, sr = librosa.load(path, sr=sample_rate, mono=True)
    return mfcc_cnn_tensor(
        y, sr, time_frames=time_frames, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )


def mfcc_cnn_from_bytes(
    data: bytes,
    *,
    time_frames: int = TIME_FRAMES,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    y, sr = librosa.load(io.BytesIO(data), sr=sample_rate, mono=True)
    return mfcc_cnn_tensor(
        y, sr, time_frames=time_frames, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
