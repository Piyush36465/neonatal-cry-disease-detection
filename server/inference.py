"""Load bundle and run prediction on raw audio bytes + physiological data."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml.features import features_from_bytes  # noqa: E402
from ml.multimodal_features import mfcc_cnn_from_bytes  # noqa: E402
from ml.physiological_features import (  # noqa: E402
    combine_physio_features,
    validate_sensor_data,
)


def _resolve_keras_path(bundle: dict[str, Any], bundle_path: Path) -> Path:
    raw = Path(bundle["keras_path"])
    if raw.is_absolute():
        return raw
    return (_ROOT / raw).resolve()


def load_bundle(path: Path) -> dict[str, Any]:
    import joblib

    data: Any = joblib.load(path)
    if not isinstance(data, dict):
        return data
    if data.get("kind") == "keras_multimodal":
        import tensorflow as tf

        kpath = _resolve_keras_path(data, path)
        if not kpath.is_file():
            raise FileNotFoundError(f"Keras model not found at {kpath}")
        model = tf.keras.models.load_model(kpath)
        return {**data, "_keras_model": model}
    return data


def predict_sklearn(bundle: dict[str, Any], audio_bytes: bytes) -> dict[str, Any]:
    vec = features_from_bytes(audio_bytes).reshape(1, -1)
    model = bundle["model"]
    classes: list[str] = bundle["classes"]

    proba = model.predict_proba(vec)[0]
    idx = int(np.argmax(proba))
    label = classes[idx]
    confidence = float(proba[idx])

    probabilities = {classes[i]: float(proba[i]) for i in range(len(classes))}
    return {
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def predict_keras_multimodal(
    bundle: dict[str, Any],
    audio_bytes: bytes,
    physio: list[float] | None,
    ecg: list[float] | None,
    resp: list[float] | None,
) -> dict[str, Any]:
    model = bundle["_keras_model"]
    classes: list[str] = bundle["classes"]
    dim = int(bundle["physio_dim"])

    X_audio = mfcc_cnn_from_bytes(
        audio_bytes,
        time_frames=int(bundle["time_frames"]),
        n_mfcc=int(bundle["n_mfcc"]),
        n_fft=int(bundle["n_fft"]),
        hop_length=int(bundle["hop_length"]),
        sample_rate=int(bundle["sample_rate"]),
    )

    # Handle physio data: either direct vector OR ECG+RESP
    if ecg is not None and resp is not None:
        # Extract features from ECG and RESP sensors
        try:
            ecg_arr, resp_arr = validate_sensor_data(ecg, resp)
            Xp = combine_physio_features(ecg_arr, resp_arr).reshape(1, -1)
            if Xp.shape[1] != dim:
                raise ValueError(
                    f"ECG+RESP features yield {Xp.shape[1]} dims, expected {dim}"
                )
        except ValueError as e:
            raise ValueError(f"Error processing ECG/RESP: {e}") from e
    elif physio is not None:
        # Direct physio vector
        if len(physio) != dim:
            raise ValueError(
                f"Expected {dim} physiological values, got {len(physio)}"
            )
        Xp = np.asarray(physio, dtype=np.float32).reshape(1, -1)
    else:
        # No physio data provided, use zeros
        Xp = np.zeros((1, dim), dtype=np.float32)

    proba = model.predict([X_audio, Xp], verbose=0)[0]
    idx = int(np.argmax(proba))
    label = classes[idx]
    confidence = float(proba[idx])
    probabilities = {classes[i]: float(proba[i]) for i in range(len(classes))}
    return {
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def predict_from_bytes(
    bundle: dict[str, Any],
    audio_bytes: bytes,
    *,
    physio: list[float] | None = None,
    ecg: list[float] | None = None,
    resp: list[float] | None = None,
) -> dict[str, Any]:
    if bundle.get("kind") == "keras_multimodal":
        return predict_keras_multimodal(bundle, audio_bytes, physio, ecg, resp)
    if physio is not None or ecg is not None or resp is not None:
        # Sklearn pipeline ignores optional physio
        pass
    return predict_sklearn(bundle, audio_bytes)


def parse_physio_form(raw: str | None) -> list[float] | None:
    """Parse direct physiological feature vector (legacy support)."""
    if raw is None or not str(raw).strip():
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid physio JSON: {e}") from e
    if not isinstance(data, list):
        raise ValueError("physio must be a JSON array of numbers")
    out: list[float] = []
    for x in data:
        if isinstance(x, (int, float)):
            out.append(float(x))
        else:
            raise ValueError("physio array must contain only numbers")
    return out


def parse_ecg_form(raw: str | None) -> list[float] | None:
    """Parse ECG sensor data (array of ~10 values)."""
    if raw is None or not str(raw).strip():
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid ECG JSON: {e}") from e
    if not isinstance(data, list):
        raise ValueError("ECG must be a JSON array of numbers")
    out: list[float] = []
    for x in data:
        if isinstance(x, (int, float)):
            out.append(float(x))
        else:
            raise ValueError("ECG array must contain only numbers")
    return out


def parse_resp_form(raw: str | None) -> list[float] | None:
    """Parse RESP (respiration) sensor data (array of ~10 values)."""
    if raw is None or not str(raw).strip():
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid RESP JSON: {e}") from e
    if not isinstance(data, list):
        raise ValueError("RESP must be a JSON array of numbers")
    out: list[float] = []
    for x in data:
        if isinstance(x, (int, float)):
            out.append(float(x))
        else:
            raise ValueError("RESP array must contain only numbers")
    return out
