"""
Sensor Data Collection and Preprocessing Guide

This module provides utilities and guidance for collecting ECG and RESP data
from physical sensors and preparing it for the multimodal disease detection system.
"""

import numpy as np
from typing import Optional, Tuple
import json


class SensorDataCollector:
    """
    Collect and preprocess ECG and RESP sensor data.
    
    Handles:
    - Real-time sensor data buffering
    - Signal filtering and preprocessing
    - Validation and error handling
    """
    
    def __init__(self, buffer_size: int = 10):
        """
        Initialize collector.
        
        Args:
            buffer_size: Number of samples to collect from each sensor (≥3)
        """
        if buffer_size < 3:
            raise ValueError("Buffer size must be ≥3")
        
        self.buffer_size = buffer_size
        self.ecg_buffer = []
        self.resp_buffer = []
        self.reset()
    
    def reset(self):
        """Clear buffers for new collection."""
        self.ecg_buffer = []
        self.resp_buffer = []
    
    def add_ecg_sample(self, value: float) -> bool:
        """
        Add ECG sample to buffer.
        
        Args:
            value: ECG sensor reading
        
        Returns:
            True if buffer is full, False otherwise
        """
        self.ecg_buffer.append(float(value))
        return len(self.ecg_buffer) >= self.buffer_size
    
    def add_resp_sample(self, value: float) -> bool:
        """
        Add RESP sample to buffer.
        
        Args:
            value: RESP sensor reading
        
        Returns:
            True if buffer is full, False otherwise
        """
        self.resp_buffer.append(float(value))
        return len(self.resp_buffer) >= self.buffer_size
    
    def get_buffers(self) -> Tuple[list, list]:
        """Get current buffers (may be incomplete)."""
        return self.ecg_buffer.copy(), self.resp_buffer.copy()
    
    def get_full_buffers(self) -> Optional[Tuple[list, list]]:
        """
        Get buffers only if both are full.
        
        Returns:
            (ecg, resp) tuple if both buffers are full, None otherwise
        """
        if len(self.ecg_buffer) >= self.buffer_size and len(self.resp_buffer) >= self.buffer_size:
            return (
                self.ecg_buffer[:self.buffer_size],
                self.resp_buffer[:self.buffer_size]
            )
        return None
    
    def is_ready(self) -> bool:
        """Check if both buffers have sufficient data."""
        return (len(self.ecg_buffer) >= self.buffer_size and 
                len(self.resp_buffer) >= self.buffer_size)


def apply_moving_average_filter(signal: np.ndarray, window_size: int = 3) -> np.ndarray:
    """
    Apply moving average filter to smooth signal.
    
    Args:
        signal: Input signal (1D array)
        window_size: Window size for averaging
    
    Returns:
        Smoothed signal
    """
    if len(signal) < window_size:
        return signal.copy()
    
    signal = np.asarray(signal, dtype=np.float32)
    filtered = np.convolve(signal, np.ones(window_size) / window_size, mode='same')
    return filtered.astype(np.float32)


def remove_baseline_wander(signal: np.ndarray, poly_degree: int = 2) -> np.ndarray:
    """
    Remove baseline drift using polynomial detrending.
    
    Args:
        signal: Input signal
        poly_degree: Degree of polynomial for fitting
    
    Returns:
        Detrended signal
    """
    signal = np.asarray(signal, dtype=np.float64)
    x = np.arange(len(signal))
    
    # Fit polynomial
    coeffs = np.polyfit(x, signal, poly_degree)
    baseline = np.polyval(coeffs, x)
    
    # Remove baseline
    detrended = signal - baseline
    return detrended.astype(np.float32)


def normalize_signal(signal: np.ndarray, method: str = 'zscore') -> np.ndarray:
    """
    Normalize signal using specified method.
    
    Args:
        signal: Input signal
        method: 'zscore' (default), 'minmax', or 'none'
    
    Returns:
        Normalized signal
    """
    signal = np.asarray(signal, dtype=np.float32)
    
    if method == 'zscore':
        mean = np.mean(signal)
        std = np.std(signal)
        if std > 0:
            return (signal - mean) / std
        return signal
    
    elif method == 'minmax':
        min_val = np.min(signal)
        max_val = np.max(signal)
        range_val = max_val - min_val
        if range_val > 0:
            return (signal - min_val) / range_val
        return signal
    
    elif method == 'none':
        return signal.copy()
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def preprocess_ecg_signal(
    raw_signal: list | np.ndarray,
    smooth: bool = True,
    detrend: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    Preprocess raw ECG signal.
    
    Steps:
    1. Convert to numpy array
    2. Optional smoothing (moving average)
    3. Optional detrending (remove baseline)
    4. Optional normalization
    
    Args:
        raw_signal: Raw ECG values from sensor
        smooth: Apply smoothing filter
        detrend: Remove baseline wander
        normalize: Normalize to zero mean, unit variance
    
    Returns:
        Preprocessed signal
    """
    signal = np.asarray(raw_signal, dtype=np.float32)
    
    if signal.size == 0:
        raise ValueError("Empty signal")
    
    if smooth:
        signal = apply_moving_average_filter(signal, window_size=3)
    
    if detrend:
        signal = remove_baseline_wander(signal, poly_degree=2)
    
    if normalize:
        signal = normalize_signal(signal, method='zscore')
    
    return signal


def preprocess_resp_signal(
    raw_signal: list | np.ndarray,
    smooth: bool = True,
    detrend: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    Preprocess raw respiration signal.
    
    Similar to ECG preprocessing.
    
    Args:
        raw_signal: Raw RESP values from sensor
        smooth: Apply smoothing filter
        detrend: Remove baseline wander
        normalize: Normalize to zero mean, unit variance
    
    Returns:
        Preprocessed signal
    """
    return preprocess_ecg_signal(raw_signal, smooth=smooth, detrend=detrend, normalize=normalize)


def estimate_heart_rate(ecg_signal: np.ndarray, sampling_rate: float = 1.0) -> float:
    """
    Estimate heart rate from ECG signal.
    
    Uses peak detection to estimate beats per minute.
    
    Args:
        ecg_signal: ECG signal
        sampling_rate: Sampling rate in Hz (default 1 Hz for simple signals)
    
    Returns:
        Estimated heart rate in BPM
    """
    signal = np.asarray(ecg_signal, dtype=np.float32)
    
    # Simple peak detection
    threshold = np.mean(signal) + np.std(signal)
    peaks = np.where(signal > threshold)[0]
    
    if len(peaks) < 2:
        return 0.0
    
    # Calculate intervals between peaks
    peak_intervals = np.diff(peaks)
    avg_interval = np.mean(peak_intervals)
    
    # Convert to BPM (assuming 1 second per 10 samples)
    samples_per_beat = avg_interval
    beat_duration = samples_per_beat / (10 * sampling_rate)  # Assuming 10 Hz effective
    bpm = 60.0 / beat_duration if beat_duration > 0 else 0.0
    
    return float(bpm)


def estimate_respiration_rate(resp_signal: np.ndarray, sampling_rate: float = 1.0) -> float:
    """
    Estimate respiration rate from RESP signal.
    
    Uses amplitude variations to estimate breaths per minute.
    
    Args:
        resp_signal: RESP signal
        sampling_rate: Sampling rate in Hz
    
    Returns:
        Estimated respiration rate in breaths per minute
    """
    signal = np.asarray(resp_signal, dtype=np.float32)
    
    # Simple peak detection
    threshold = np.mean(signal) + 0.5 * np.std(signal)
    peaks = np.where(signal > threshold)[0]
    
    if len(peaks) < 2:
        return 0.0
    
    # Calculate intervals between peaks
    peak_intervals = np.diff(peaks)
    avg_interval = np.mean(peak_intervals)
    
    # Convert to breaths per minute
    breath_duration = avg_interval / (10 * sampling_rate)  # Assuming 10 Hz effective
    bpm = 60.0 / breath_duration if breath_duration > 0 else 0.0
    
    return float(bpm)


def validate_sensor_quality(
    ecg_signal: np.ndarray,
    resp_signal: np.ndarray,
) -> dict:
    """
    Validate sensor data quality.
    
    Checks for:
    - Sufficient signal variation
    - Reasonable ranges
    - No NaN or Inf values
    
    Args:
        ecg_signal: ECG signal
        resp_signal: RESP signal
    
    Returns:
        Dict with validation results
    """
    results = {
        "ecg_valid": True,
        "resp_valid": True,
        "ecg_issues": [],
        "resp_issues": [],
        "ecg_stats": {},
        "resp_stats": {},
    }
    
    # ECG validation
    ecg = np.asarray(ecg_signal, dtype=np.float32)
    if np.any(np.isnan(ecg)) or np.any(np.isinf(ecg)):
        results["ecg_valid"] = False
        results["ecg_issues"].append("Contains NaN or Inf values")
    
    ecg_std = np.std(ecg)
    if ecg_std < 0.01:
        results["ecg_valid"] = False
        results["ecg_issues"].append("Insufficient variation (std < 0.01)")
    
    results["ecg_stats"] = {
        "mean": float(np.mean(ecg)),
        "std": float(ecg_std),
        "min": float(np.min(ecg)),
        "max": float(np.max(ecg)),
    }
    
    # RESP validation
    resp = np.asarray(resp_signal, dtype=np.float32)
    if np.any(np.isnan(resp)) or np.any(np.isinf(resp)):
        results["resp_valid"] = False
        results["resp_issues"].append("Contains NaN or Inf values")
    
    resp_std = np.std(resp)
    if resp_std < 0.01:
        results["resp_valid"] = False
        results["resp_issues"].append("Insufficient variation (std < 0.01)")
    
    results["resp_stats"] = {
        "mean": float(np.mean(resp)),
        "std": float(resp_std),
        "min": float(np.min(resp)),
        "max": float(np.max(resp)),
    }
    
    return results


# Example usage
if __name__ == "__main__":
    # Example: Using the collector
    print("=" * 60)
    print("Sensor Data Collection Example")
    print("=" * 60)
    
    collector = SensorDataCollector(buffer_size=10)
    
    # Simulate ECG data collection (e.g., from sensor over 10 samples)
    ecg_samples = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
    resp_samples = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]
    
    print("\nCollecting sensor data...")
    for i, (ecg, resp) in enumerate(zip(ecg_samples, resp_samples)):
        ecg_full = collector.add_ecg_sample(ecg)
        resp_full = collector.add_resp_sample(resp)
        print(f"Sample {i+1}: ECG={ecg:.2f}, RESP={resp:.2f}, Ready={collector.is_ready()}")
    
    # Get and preprocess signals
    if collector.is_ready():
        ecg, resp = collector.get_full_buffers()
        print(f"\n✓ Both buffers full (ECG: {len(ecg)}, RESP: {len(resp)})")
        
        # Preprocess
        ecg_clean = preprocess_ecg_signal(ecg, smooth=True, detrend=True, normalize=True)
        resp_clean = preprocess_resp_signal(resp, smooth=True, detrend=True, normalize=True)
        
        print(f"\nPreprocessed signals:")
        print(f"  ECG: {ecg_clean}")
        print(f"  RESP: {resp_clean}")
        
        # Validate quality
        quality = validate_sensor_quality(ecg, resp)
        print(f"\nSignal Quality:")
        print(f"  ECG Valid: {quality['ecg_valid']}")
        print(f"  RESP Valid: {quality['resp_valid']}")
        print(f"  ECG Stats: {quality['ecg_stats']}")
        print(f"  RESP Stats: {quality['resp_stats']}")
        
        # Estimate vital signs
        hr = estimate_heart_rate(ecg_clean)
        rr = estimate_respiration_rate(resp_clean)
        print(f"\nEstimated Vital Signs:")
        print(f"  Heart Rate: {hr:.1f} BPM")
        print(f"  Respiration Rate: {rr:.1f} breaths/min")
