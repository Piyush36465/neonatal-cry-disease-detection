"""Extract and process physiological features from ECG and RESP signals.

Handles raw sensor data (arrays of 10 values each) from ECG and RESP sensors,
extracts meaningful features, and normalizes them for the multimodal model.
"""

from __future__ import annotations

import numpy as np
from typing import Optional


def extract_ecg_features(ecg_signal: np.ndarray) -> np.ndarray:
    """
    Extract statistical and temporal features from ECG signal.
    
    Args:
        ecg_signal: 1D array of ECG values (typically 10 samples from sensor)
    
    Returns:
        1D array of ECG features (mean, std, min, max, range, median, energy)
    """
    if len(ecg_signal) == 0:
        return np.zeros(7, dtype=np.float32)
    
    ecg = np.asarray(ecg_signal, dtype=np.float32).flatten()
    
    # Basic statistics
    mean_val = np.mean(ecg)
    std_val = np.std(ecg)
    min_val = np.min(ecg)
    max_val = np.max(ecg)
    range_val = max_val - min_val
    median_val = np.median(ecg)
    
    # Energy/power
    energy = np.sum(ecg ** 2)
    
    return np.array([
        float(mean_val),
        float(std_val),
        float(min_val),
        float(max_val),
        float(range_val),
        float(median_val),
        float(energy)
    ], dtype=np.float32)


def extract_resp_features(resp_signal: np.ndarray) -> np.ndarray:
    """
    Extract statistical and temporal features from RESP (respiration) signal.
    
    Args:
        resp_signal: 1D array of respiration values (typically 10 samples from sensor)
    
    Returns:
        1D array of RESP features (mean, std, min, max, range, median, amplitude)
    """
    if len(resp_signal) == 0:
        return np.zeros(7, dtype=np.float32)
    
    resp = np.asarray(resp_signal, dtype=np.float32).flatten()
    
    # Basic statistics
    mean_val = np.mean(resp)
    std_val = np.std(resp)
    min_val = np.min(resp)
    max_val = np.max(resp)
    range_val = max_val - min_val
    median_val = np.median(resp)
    
    # Respiration amplitude (peak-to-peak variation)
    amplitude = range_val
    
    return np.array([
        float(mean_val),
        float(std_val),
        float(min_val),
        float(max_val),
        float(range_val),
        float(median_val),
        float(amplitude)
    ], dtype=np.float32)


def combine_physio_features(ecg_signal: np.ndarray, resp_signal: np.ndarray) -> np.ndarray:
    """
    Combine ECG and RESP features into a single feature vector.
    
    Args:
        ecg_signal: 1D array of ECG values
        resp_signal: 1D array of RESP values
    
    Returns:
        Combined feature vector of shape (14,) - 7 ECG features + 7 RESP features
    """
    ecg_feat = extract_ecg_features(ecg_signal)
    resp_feat = extract_resp_features(resp_signal)
    return np.concatenate([ecg_feat, resp_feat], axis=0).astype(np.float32)


def normalize_physio_features(
    features: np.ndarray,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Normalize physiological features using Z-score normalization.
    
    Args:
        features: Feature vector to normalize
        mean: Precomputed mean (if None, normalize to zero mean)
        std: Precomputed std (if None, normalize to unit variance)
    
    Returns:
        Normalized feature vector
    """
    features = np.asarray(features, dtype=np.float32)
    
    if mean is not None and std is not None:
        # Use provided statistics
        return (features - mean) / (std + 1e-8)
    else:
        # Simple standardization
        f_mean = np.mean(features)
        f_std = np.std(features)
        return (features - f_mean) / (f_std + 1e-8)


def validate_sensor_data(ecg: list | np.ndarray, resp: list | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and convert sensor data to proper numpy arrays.
    
    Args:
        ecg: ECG sensor values (should have ~10 values)
        resp: RESP sensor values (should have ~10 values)
    
    Returns:
        Tuple of (ecg_array, resp_array) as float32 numpy arrays
    
    Raises:
        ValueError: If data format is invalid
    """
    try:
        ecg_arr = np.asarray(ecg, dtype=np.float32).flatten()
        resp_arr = np.asarray(resp, dtype=np.float32).flatten()
    except (TypeError, ValueError) as e:
        raise ValueError(f"Cannot convert ECG/RESP data to arrays: {e}") from e
    
    if ecg_arr.size == 0:
        raise ValueError("ECG signal is empty")
    if resp_arr.size == 0:
        raise ValueError("RESP signal is empty")
    
    if ecg_arr.size < 3:
        raise ValueError(f"ECG signal too short: expected ≥3 samples, got {ecg_arr.size}")
    if resp_arr.size < 3:
        raise ValueError(f"RESP signal too short: expected ≥3 samples, got {resp_arr.size}")
    
    return ecg_arr, resp_arr


def process_raw_sensor_data(
    ecg_values: list | np.ndarray,
    resp_values: list | np.ndarray,
    normalize: bool = False,
) -> np.ndarray:
    """
    End-to-end processing: validate sensors → extract features → optionally normalize.
    
    Args:
        ecg_values: Raw ECG sensor values (list or array)
        resp_values: Raw RESP sensor values (list or array)
        normalize: Whether to apply Z-score normalization
    
    Returns:
        Processed feature vector (shape 14,) for model input
    """
    ecg, resp = validate_sensor_data(ecg_values, resp_values)
    features = combine_physio_features(ecg, resp)
    
    if normalize:
        features = normalize_physio_features(features)
    
    return features


# Example usage statistics (for documentation)
PHYSIO_DIM_EXTRACTED = 14  # 7 ECG + 7 RESP features
ECG_SIGNAL_LENGTH = 10  # Expected samples
RESP_SIGNAL_LENGTH = 10  # Expected samples
