# Multimodal Integration: Audio + ECG + RESP

This guide explains how to integrate ECG (electrocardiogram) and RESP (respiration) physiological signals with audio data for neonatal cry disease detection.

## Overview

The system now supports:
- **Audio input**: Cry recordings (audio files)
- **ECG input**: Cardiac signal (10 sensor values)
- **RESP input**: Respiration signal (10 sensor values)

The model architecture has:
- **Audio branch**: CNN on MFCC features
- **Physio branch**: MLP on extracted physiological features (14-dimensional: 7 from ECG + 7 from RESP)
- **Combined output**: Joint prediction from both modalities

## Quick Start

### 1. Prepare Your Data

#### Audio Files
Organize cry audio files in class folders:
```
data/raw/
├── healthy/
│   ├── sample1.wav
│   ├── sample2.wav
│   └── ...
└── pathological/
    ├── sick1.wav
    ├── sick2.wav
    └── ...
```

#### Physiological Data (CSV)
Create a CSV file with columns: `filename`, `ecg`, `resp`

```csv
filename,ecg,resp
sample1.wav,"[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]","[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
sample2.wav,"[1.1, 0.9, 1.4, 1.2, 0.95, 1.25, 1.05, 1.15, 0.98, 1.02]","[0.55, 0.65, 0.72, 0.68, 0.58, 0.63, 0.72, 0.7, 0.65, 0.6]"
sick1.wav,"[2.5, 2.8, 2.3, 2.6, 2.4, 2.7, 2.2, 2.9, 2.5, 2.6]","[0.3, 0.4, 0.25, 0.35, 0.32, 0.38, 0.28, 0.42, 0.31, 0.29]"
```

Where:
- `filename`: Name of the audio file
- `ecg`: JSON array of 10+ ECG values from sensor
- `resp`: JSON array of 10+ RESP values from sensor

### 2. Train the Model

```bash
# With ECG/RESP data
python ml/train_multimodal.py --physio-csv data/physio_data.csv

# Or with audio only (physio defaults to zeros)
python ml/train_multimodal.py
```

Options:
```bash
python ml/train_multimodal.py \
  --data-dir data/raw \
  --physio-csv data/physio_data.csv \
  --output-keras models/multimodal_cry.keras \
  --output-bundle models/multimodal_bundle.joblib \
  --epochs 30 \
  --batch-size 32
```

### 3. Run the API Server

```bash
# Set model path
set MODEL_PATH=models/multimodal_bundle.joblib

# Start FastAPI server
python -m uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Make Predictions

#### Option A: Using ECG and RESP Sensors

```python
import requests
import json

# Audio file
audio_file = "cry_sample.wav"

# ECG values (from sensor, ~10 samples)
ecg_values = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]

# RESP values (from sensor, ~10 samples)
resp_values = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]

# Send prediction request
with open(audio_file, "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/predict",
        files={"file": f},
        data={
            "ecg": json.dumps(ecg_values),
            "resp": json.dumps(resp_values)
        }
    )

result = response.json()
print(f"Prediction: {result['label']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Probabilities: {result['probabilities']}")
```

#### Option B: Using Direct Features (Legacy)

```python
import requests
import json

# Pre-extracted physiological features (14-dimensional)
physio_features = [
    1.05, 0.18, 0.8, 1.5, 0.7, 1.1, 0.21,    # 7 ECG features
    0.62, 0.08, 0.5, 0.7, 0.2, 0.65, 0.2     # 7 RESP features
]

with open("cry_sample.wav", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/predict",
        files={"file": f},
        data={"physio": json.dumps(physio_features)}
    )

result = response.json()
print(result)
```

#### Option C: Audio Only

```python
import requests

# Physiological data is optional - defaults to zeros
with open("cry_sample.wav", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/predict",
        files={"file": f}
    )

result = response.json()
print(result)
```

## Feature Extraction Details

The physiological features are automatically extracted from ECG and RESP sensor data:

### ECG Features (7 values)
1. **Mean**: Average ECG value
2. **Std Dev**: Standard deviation
3. **Min**: Minimum value
4. **Max**: Maximum value
5. **Range**: Max - Min
6. **Median**: Median value
7. **Energy**: Sum of squared values

### RESP Features (7 values)
1. **Mean**: Average respiration value
2. **Std Dev**: Standard deviation
3. **Min**: Minimum value
4. **Max**: Maximum value
5. **Range**: Max - Min (amplitude)
6. **Median**: Median value
7. **Amplitude**: Peak-to-peak variation

Total: **14 features** (7 ECG + 7 RESP)

## Python API

### Process Raw Sensor Data

```python
from ml.physiological_features import process_raw_sensor_data

# ECG and RESP from sensors (lists or arrays)
ecg_values = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
resp_values = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]

# Extract features
features = process_raw_sensor_data(ecg_values, resp_values, normalize=True)
print(f"Feature vector: {features}")  # Shape: (14,)
```

### Extract Features Separately

```python
from ml.physiological_features import extract_ecg_features, extract_resp_features

ecg_features = extract_ecg_features(ecg_values)    # 7 values
resp_features = extract_resp_features(resp_values)  # 7 values
```

### Validate Sensor Data

```python
from ml.physiological_features import validate_sensor_data

try:
    ecg, resp = validate_sensor_data(ecg_values, resp_values)
    print(f"Valid ECG shape: {ecg.shape}, RESP shape: {resp.shape}")
except ValueError as e:
    print(f"Invalid data: {e}")
```

## Training with Custom Data

### CSV Format Example

```python
# Create training data with ECG/RESP
import pandas as pd
import json

data = [
    {
        "filename": "healthy_01.wav",
        "ecg": [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05],
        "resp": [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]
    },
    {
        "filename": "pathological_01.wav",
        "ecg": [2.5, 2.8, 2.3, 2.6, 2.4, 2.7, 2.2, 2.9, 2.5, 2.6],
        "resp": [0.3, 0.4, 0.25, 0.35, 0.32, 0.38, 0.28, 0.42, 0.31, 0.29]
    }
]

# Save as CSV
df = pd.DataFrame(data)
df["ecg"] = df["ecg"].apply(json.dumps)
df["resp"] = df["resp"].apply(json.dumps)
df.to_csv("data/physio_data.csv", index=False)
```

## API Endpoints

### GET /api/health
Check model status and configuration.

**Response:**
```json
{
  "status": "ok",
  "classes": ["healthy", "pathological"],
  "model_kind": "keras_multimodal",
  "physio_dim": 14
}
```

### POST /api/predict
Make a prediction with audio and optional physiological data.

**Parameters:**
- `file` (required): Audio file
- `ecg` (optional): JSON array of ECG values
- `resp` (optional): JSON array of RESP values
- `physio` (optional, legacy): JSON array of pre-extracted features

**Response:**
```json
{
  "label": "healthy",
  "confidence": 0.92,
  "probabilities": {
    "healthy": 0.92,
    "pathological": 0.08
  },
  "filename": "cry_sample.wav"
}
```

## Troubleshooting

### Error: "Expected 14 physiological values, got X"
Ensure your ECG and RESP sensor data both have at least 3 values. The system will automatically extract 14 features from them.

### Error: "Invalid JSON in ECG/RESP"
Make sure to send ECG and RESP as JSON-formatted strings representing arrays:
```python
json.dumps([1.2, 0.8, 1.5, ...])  # Correct
```

### Poor Model Performance
- Ensure your training data is balanced between classes
- Collect more physiological samples for better generalization
- Try data normalization in training: `normalize=True`
- Increase training epochs or batch size

## Architecture Diagram

```
┌─────────────────┐
│  Audio File     │
└────────┬────────┘
         │
         ├──────────────────────┐
         │                      │
    ┌────▼────────────┐   ┌─────▼──────────┐
    │  MFCC Extraction│   │ ECG Extraction │
    │  (130x13x1)     │   │ (7 features)   │
    └────┬────────────┘   │                │
         │                │ RESP Extract.  │
         │                │ (7 features)   │
         │                └─────┬──────────┘
    ┌────▼─────────┐   ┌───────▼───────┐
    │  Audio CNN   │   │  Physio MLP   │
    │  Conv layers │   │  Dense layers │
    │  (128 dims)  │   │  (64 dims)    │
    └────┬─────────┘   └───────┬───────┘
         │                      │
         └──────────┬───────────┘
                    │
            ┌───────▼────────┐
            │   Concatenate   │
            │   Merge layer   │
            └───────┬────────┘
                    │
            ┌───────▼────────┐
            │  Dense layers   │
            │  (128→64 dims)  │
            └───────┬────────┘
                    │
            ┌───────▼────────┐
            │  Output layer   │
            │  (softmax)      │
            └───────┬────────┘
                    │
            ┌───────▼────────┐
            │   Classes       │
            │ (healthy, etc)  │
            └────────────────┘
```

## References

- Audio features: MFCC (Mel-Frequency Cepstral Coefficients)
- ECG signal processing: Heart rate variability, cardiac metrics
- RESP signal processing: Respiration rate, amplitude
- Model: Keras/TensorFlow CNN-MLP hybrid architecture
