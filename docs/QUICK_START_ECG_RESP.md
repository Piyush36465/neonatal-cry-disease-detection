# ECG + RESP Integration - Quick Start Guide

## 🚀 Quick Setup

### 1. Install Dependencies (if needed)
```bash
pip install numpy librosa tensorflow scikit-learn joblib fastapi
```

### 2. Prepare Training Data

Create a CSV file `data/physio_data.csv` with sensor readings:

```csv
filename,ecg,resp
healthy_01.wav,"[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]","[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
pathological_01.wav,"[2.5, 2.8, 2.3, 2.6, 2.4, 2.7, 2.2, 2.9, 2.5, 2.6]","[0.3, 0.4, 0.25, 0.35, 0.32, 0.38, 0.28, 0.42, 0.31, 0.29]"
```

Or use the example: `data/physio_data_example.csv`

### 3. Train Model

```bash
# With ECG/RESP data
python ml/train_multimodal.py --physio-csv data/physio_data.csv

# Options:
python ml/train_multimodal.py \
  --physio-csv data/physio_data.csv \
  --epochs 50 \
  --batch-size 16
```

Output:
- `models/multimodal_cry.keras` - Trained model
- `models/multimodal_bundle.joblib` - API bundle

### 4. Run API Server

```bash
# Set model path
set MODEL_PATH=models/multimodal_bundle.joblib

# Start server
python -m uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

Visit: http://localhost:8000/docs (Swagger UI)

### 5. Make Predictions

**Python:**
```python
import requests
import json

ecg = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
resp = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]

with open("cry.wav", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/predict",
        files={"file": f},
        data={
            "ecg": json.dumps(ecg),
            "resp": json.dumps(resp)
        }
    )

print(response.json())
```

**cURL:**
```bash
curl -X POST http://localhost:8000/api/predict \
  -F "file=@cry.wav" \
  -F "ecg=[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]" \
  -F "resp=[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
```

## 📊 Data Format Reference

### ECG Input
- **Source**: ECG sensor (usually 1-lead configuration)
- **Sampling**: ~10 samples per recording
- **Format**: JSON array of floats
- **Expected Range**: 0.0-3.0 (normalized units)
- **Features Extracted**: 7 (mean, std, min, max, range, median, energy)

### RESP Input
- **Source**: Respiration sensor (chest/abdomen belt)
- **Sampling**: ~10 samples per recording
- **Format**: JSON array of floats
- **Expected Range**: 0.0-1.0 (normalized amplitude)
- **Features Extracted**: 7 (mean, std, min, max, range, median, amplitude)

### Combined Feature Vector
- **Dimension**: 14 (7 ECG + 7 RESP)
- **Type**: float32 numpy array
- **Usage**: Automatically extracted from sensor data

## 🔧 Sensor Integration

### Real-time Data Collection

```python
from scripts.sensor_preprocessing import SensorDataCollector

collector = SensorDataCollector(buffer_size=10)

# Receive samples from sensor
while True:
    ecg_value = read_from_ecg_sensor()  # Your sensor code
    resp_value = read_from_resp_sensor()
    
    ecg_full = collector.add_ecg_sample(ecg_value)
    resp_full = collector.add_resp_sample(resp_value)
    
    if collector.is_ready():
        ecg_data, resp_data = collector.get_full_buffers()
        # Use for prediction
        break
```

### Signal Preprocessing

```python
from scripts.sensor_preprocessing import preprocess_ecg_signal, preprocess_resp_signal

# Clean signals
ecg_clean = preprocess_ecg_signal(raw_ecg, smooth=True, detrend=True, normalize=True)
resp_clean = preprocess_resp_signal(raw_resp, smooth=True, detrend=True, normalize=True)
```

## 🎯 Model Architecture

```
Audio Stream          Sensor Data
     ↓                    ↓
   MFCC              Feature Extraction
  (130×13)           ECG→7 features
     ↓                RESP→7 features
 Audio CNN               ↓
(Conv+Pool+Dense)   Physio MLP
  128 dims          (Dense layers)
     ↓               64 dims
     └──────┬────────┘
            ↓
        Concatenate
        (192 dims)
            ↓
        Dense Fusion
       (128→64 dims)
            ↓
      Output Layer
      (Softmax)
            ↓
     Prediction + Confidence
```

## 📈 Training Tips

### Data Requirements
- **Minimum**: 4 samples total (2 per class)
- **Recommended**: 30+ samples per class
- **Optimal**: 100+ samples with diverse sensor conditions

### Hyperparameters
```bash
python ml/train_multimodal.py \
  --epochs 30 \           # Training iterations
  --batch-size 32 \       # Samples per gradient update
  --seed 42               # Reproducibility
```

### Monitor Training
- Training loss should decrease
- Validation accuracy should improve
- If overfitting: use more data or reduce complexity

## ❓ Troubleshooting

| Issue | Solution |
|-------|----------|
| "Expected 14 physio values, got X" | Ensure ECG and RESP each have ≥3 values |
| "No audio files to train" | Check data directory structure: `data/raw/<class>/<audio>` |
| "Invalid JSON in ECG/RESP" | Use double quotes and proper JSON formatting |
| Poor predictions | Add more training data, especially edge cases |
| API not responding | Check `MODEL_PATH` environment variable and model file exists |

## 📚 Full Documentation

See [MULTIMODAL_INTEGRATION.md](../docs/MULTIMODAL_INTEGRATION.md) for:
- Detailed architecture explanation
- Advanced training options
- Feature engineering details
- Model deployment

## 🔗 Integration Examples

- **Python script**: `examples/predict_with_physio.py`
- **React component**: `examples/react_integration.tsx`
- **Sensor preprocessing**: `scripts/sensor_preprocessing.py`

## 📝 CSV Format Specification

### Header Row (Required)
```
filename,ecg,resp
```

### Data Rows
```
<audio_filename>,"<json_array>","<json_array>"
```

**Example with comments:**
```csv
filename,ecg,resp
healthy_01.wav,"[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]","[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
# ↑ Audio file in data/raw/healthy/ or data/raw/pathological/
#   ↑ ECG values (10 samples, floats)
#                                     ↑ RESP values (10 samples, floats)
```

## ✅ Verification Checklist

- [ ] Audio files organized in `data/raw/<class>/`
- [ ] CSV file created with ECG/RESP data
- [ ] CSV headers correct: `filename,ecg,resp`
- [ ] Model trained: `python ml/train_multimodal.py --physio-csv data/physio_data.csv`
- [ ] `models/multimodal_cry.keras` created
- [ ] `models/multimodal_bundle.joblib` created
- [ ] API server started with correct MODEL_PATH
- [ ] Test prediction with `/api/predict`
