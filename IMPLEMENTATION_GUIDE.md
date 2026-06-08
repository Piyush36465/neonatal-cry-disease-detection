# Complete Implementation Guide: ECG + RESP + Audio Multimodal Detection

## 🎯 Executive Summary

Your neonatal cry disease detection system now integrates:
- **Audio**: Cry recordings processed with MFCC features
- **ECG**: Cardiac signals (10 sensor values → 7 features)  
- **RESP**: Respiration signals (10 sensor values → 7 features)
- **Result**: Combined 14-dimensional physiological feature vector + audio CNN

## ✅ What's Integrated

### New Modules
- ✅ `ml/physiological_features.py` - ECG/RESP feature extraction
- ✅ `scripts/sensor_preprocessing.py` - Real-time sensor collection & preprocessing
- ✅ `examples/predict_with_physio.py` - Python API usage example
- ✅ `examples/react_integration.tsx` - React/TypeScript frontend integration
- ✅ `test_integration.py` - Comprehensive integration test suite

### Enhanced Files
- ✅ `ml/train_multimodal.py` - Updated to load ECG/RESP from CSV, PHYSIO_DIM = 14
- ✅ `server/inference.py` - ECG/RESP processing, updated prediction pipelines
- ✅ `server/main.py` - `/api/predict` accepts ECG and RESP parameters
- ✅ `README.md` - Added multimodal ECG/RESP documentation

### Documentation
- ✅ `docs/MULTIMODAL_INTEGRATION.md` - Complete integration reference
- ✅ `docs/QUICK_START_ECG_RESP.md` - Step-by-step quick start
- ✅ `INTEGRATION_SUMMARY.md` - This implementation overview
- ✅ `data/physio_data_example.csv` - Example training CSV with sensor data

## 🚀 Getting Started (5 Minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
# For multimodal training, also install:
pip install tensorflow
```

### 2. Run Integration Tests
```bash
python test_integration.py
```

Expected output:
```
✓ ALL 6 TESTS PASSED!
Integration is ready to use.
```

### 3. Prepare Your Data

**Audio files** (if not already done):
```
data/raw/
├── healthy/
│   ├── sample1.wav
│   └── sample2.wav
└── pathological/
    ├── sick1.wav
    └── sick2.wav
```

**Sensor data CSV**:
```bash
# Create data/physio_data.csv
filename,ecg,resp
sample1.wav,"[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]","[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
sick1.wav,"[2.5, 2.8, 2.3, 2.6, 2.4, 2.7, 2.2, 2.9, 2.5, 2.6]","[0.3, 0.4, 0.25, 0.35, 0.32, 0.38, 0.28, 0.42, 0.31, 0.29]"
```

Or use the example:
```bash
copy data\physio_data_example.csv data\physio_data.csv
```

### 4. Train Multimodal Model
```bash
python ml/train_multimodal.py --physio-csv data/physio_data.csv --epochs 30
```

Output:
- `models/multimodal_cry.keras` (trained Keras model)
- `models/multimodal_bundle.joblib` (API metadata bundle)

### 5. Start API Server
```bash
set MODEL_PATH=models/multimodal_bundle.joblib
python -m uvicorn server.main:app --reload --host 127.0.0.1 --port 8000
```

Visit: http://localhost:8000/docs (Swagger UI)

### 6. Make Predictions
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
# Output: {"label": "healthy", "confidence": 0.92, "probabilities": {...}}
```

## 📊 System Architecture

### Model Architecture
```
┌────────────────┐         ┌─────────────────┐
│  Audio Input   │         │  ECG/RESP Data  │
│   (cry.wav)    │         │  (sensor vals)  │
└────────┬───────┘         └────────┬────────┘
         │                          │
    ┌────▼──────────┐      ┌────────▼─────────┐
    │ MFCC Extract  │      │ Feature Extract  │
    │ (130×13×1)    │      │ (7 + 7 = 14)     │
    └────┬──────────┘      └────────┬─────────┘
         │                          │
    ┌────▼──────────┐      ┌────────▼─────────┐
    │  Audio CNN    │      │  Physio MLP      │
    │ Conv3D layers │      │  Dense layers    │
    │ 128 dims      │      │  64 dims         │
    └────┬──────────┘      └────────┬─────────┘
         │                          │
         └──────────┬───────────────┘
                    │
            ┌───────▼────────┐
            │  Concatenate   │
            │   (192 dims)   │
            └───────┬────────┘
                    │
            ┌───────▼────────┐
            │ Fusion Layers  │
            │ (128→64 dims)  │
            └───────┬────────┘
                    │
            ┌───────▼────────┐
            │  Output Layer  │
            │   (Softmax)    │
            └───────┬────────┘
                    │
            ┌───────▼────────┐
            │ Prediction &   │
            │ Confidence     │
            └────────────────┘
```

### Feature Extraction Pipeline
```
ECG Sensor Data (10 samples)
    ↓
[mean, std, min, max, range, median, energy] = 7 features
    ↓
RESP Sensor Data (10 samples)
    ↓
[mean, std, min, max, range, median, amplitude] = 7 features
    ↓
Combined: 14-dimensional feature vector
    ↓
Multimodal Model Input
```

## 📝 API Reference

### POST /api/predict

**Request:**
```bash
curl -X POST http://localhost:8000/api/predict \
  -F "file=@cry.wav" \
  -F "ecg=[1.2, 0.8, 1.5, ...]" \
  -F "resp=[0.5, 0.6, 0.7, ...]"
```

**Parameters:**
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| file | File | Yes | Audio file (WAV, FLAC, OGG, MP3) |
| ecg | JSON Array | No | ECG sensor values (floats, ≥3 values) |
| resp | JSON Array | No | RESP sensor values (floats, ≥3 values) |
| physio | JSON Array | No | Direct 14-dim features (legacy) |

**Response:**
```json
{
  "label": "healthy",
  "confidence": 0.92,
  "probabilities": {
    "healthy": 0.92,
    "pathological": 0.08
  },
  "filename": "cry.wav"
}
```

### GET /api/health

**Response:**
```json
{
  "status": "ok",
  "classes": ["healthy", "pathological"],
  "model_kind": "keras_multimodal",
  "physio_dim": 14
}
```

## 🔧 Python API Examples

### Extract Features Directly
```python
from ml.physiological_features import (
    extract_ecg_features,
    extract_resp_features,
    combine_physio_features,
    process_raw_sensor_data,
)

# Your sensor data
ecg_values = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
resp_values = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]

# Method 1: Extract separately
ecg_feat = extract_ecg_features(ecg_values)  # 7 features
resp_feat = extract_resp_features(resp_values)  # 7 features

# Method 2: Combine
features = combine_physio_features(ecg_values, resp_values)  # 14 features

# Method 3: End-to-end with normalization
features = process_raw_sensor_data(
    ecg_values, resp_values, normalize=True
)
```

### Real-time Sensor Collection
```python
from scripts.sensor_preprocessing import SensorDataCollector

collector = SensorDataCollector(buffer_size=10)

# Receive from your sensor
while sensor_stream:
    ecg_value = sensor.read_ecg()
    resp_value = sensor.read_resp()
    
    collector.add_ecg_sample(ecg_value)
    collector.add_resp_sample(resp_value)
    
    if collector.is_ready():
        ecg, resp = collector.get_full_buffers()
        # Ready for prediction!
        break
```

### Signal Preprocessing
```python
from scripts.sensor_preprocessing import (
    preprocess_ecg_signal,
    preprocess_resp_signal,
    validate_sensor_quality,
)

# Clean and preprocess
ecg_clean = preprocess_ecg_signal(
    raw_ecg,
    smooth=True,       # Moving average filter
    detrend=True,      # Remove baseline wander
    normalize=True     # Z-score normalization
)

resp_clean = preprocess_resp_signal(raw_resp)

# Validate quality
quality = validate_sensor_quality(ecg_clean, resp_clean)
if quality['ecg_valid'] and quality['resp_valid']:
    print("✓ Signals are good quality")
```

## 📚 Training with Real Data

### Step 1: Collect Data

Option A - From Sensors (Real-time):
```python
import csv
from your_sensor_module import read_sensor_data

with open('data/physio_data.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['filename', 'ecg', 'resp'])
    writer.writeheader()
    
    for audio_file, class_label in dataset:
        ecg_data, resp_data = read_sensor_data(audio_file)
        
        writer.writerow({
            'filename': audio_file.name,
            'ecg': json.dumps(ecg_data),
            'resp': json.dumps(resp_data)
        })
```

Option B - From Database/Files:
```python
import json
import csv

# Load from existing sensor logs
with open('data/physio_data.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['filename', 'ecg', 'resp'])
    writer.writeheader()
    
    for record in sensor_db.query():
        writer.writerow({
            'filename': record.audio_filename,
            'ecg': json.dumps(record.ecg_values.tolist()),
            'resp': json.dumps(record.resp_values.tolist())
        })
```

### Step 2: Verify Data
```bash
# Check CSV format
head -n 3 data/physio_data.csv

# Expected:
# filename,ecg,resp
# healthy_01.wav,"[1.2, 0.8, ...]","[0.5, 0.6, ...]"
# pathological_01.wav,"[2.5, 2.8, ...]","[0.3, 0.4, ...]"
```

### Step 3: Train Model
```bash
python ml/train_multimodal.py \
  --data-dir data/raw \
  --physio-csv data/physio_data.csv \
  --epochs 50 \
  --batch-size 16 \
  --seed 42
```

### Step 4: Evaluate Model
```python
# After training, model is ready in:
# - models/multimodal_cry.keras (weights)
# - models/multimodal_bundle.joblib (metadata)

# Test with real data
import requests
import json

test_samples = [
    ("test_healthy.wav", [1.2, ...], [0.5, ...]),
    ("test_sick.wav", [2.5, ...], [0.3, ...]),
]

for audio, ecg, resp in test_samples:
    result = requests.post(
        "http://localhost:8000/api/predict",
        files={"file": open(audio, "rb")},
        data={"ecg": json.dumps(ecg), "resp": json.dumps(resp)}
    ).json()
    
    print(f"{audio}: {result['label']} ({result['confidence']:.1%})")
```

## 🔌 Sensor Integration Examples

### Arduino/ESP32 to API
```python
import serial
import json
import requests

def read_sensor_data():
    """Read from Arduino serial port."""
    ser = serial.Serial('COM3', 9600)
    ecg_buffer = []
    resp_buffer = []
    
    while len(ecg_buffer) < 10 or len(resp_buffer) < 10:
        line = ser.readline().decode().strip()
        parts = line.split(',')
        
        if len(parts) == 2:
            ecg_buffer.append(float(parts[0]))
            resp_buffer.append(float(parts[1]))
    
    ser.close()
    return ecg_buffer, resp_buffer

# Use with prediction
ecg, resp = read_sensor_data()

response = requests.post(
    "http://localhost:8000/api/predict",
    files={"file": open("cry.wav", "rb")},
    data={
        "ecg": json.dumps(ecg),
        "resp": json.dumps(resp)
    }
)

print(response.json())
```

### Bluetooth Sensors (PyBluez/BLE)
```python
import asyncio
from bleak import BleakClient

async def read_ble_sensors():
    """Read from BLE physiological sensors."""
    address = "AA:BB:CC:DD:EE:FF"  # Your device MAC
    
    async with BleakClient(address) as client:
        ecg_data = await client.read_gatt_char("ECG_UUID")
        resp_data = await client.read_gatt_char("RESP_UUID")
        
        return ecg_data, resp_data

# Use in sync context
loop = asyncio.new_event_loop()
ecg, resp = loop.run_until_complete(read_ble_sensors())
```

## 🎓 Training Tips

### Data Requirements
| Metric | Minimum | Recommended | Optimal |
|--------|---------|-------------|---------|
| Samples per class | 2 | 30 | 100+ |
| Total samples | 4 | 60+ | 200+ |
| Data diversity | - | Multiple patients | Diverse conditions, sensors |
| Sensor calibration | - | Required | Required + validation |

### Hyperparameter Tuning
```bash
# Quick training (testing)
python ml/train_multimodal.py --epochs 10 --batch-size 16

# Standard training
python ml/train_multimodal.py --epochs 30 --batch-size 32

# Production (longer)
python ml/train_multimodal.py --epochs 100 --batch-size 16
```

### Data Augmentation (Optional)
```python
# For small datasets, consider:
# - Adding noise to sensor readings
# - Small time shifts in audio
# - Amplitude scaling of signals
# - Synthetic data generation
```

## ⚠️ Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| "Expected 14 physio values, got X" | Ensure ECG and RESP each have ≥3 values |
| "Invalid JSON in ECG/RESP" | Use proper JSON: `[1.2, 0.8, ...]` with quotes |
| "No audio files to train" | Check: `data/raw/<class>/` structure |
| "Model not found at {path}" | Set MODEL_PATH correctly |
| Poor predictions | Collect more data, especially edge cases |
| API not responding | Check firewall, model path, port 8000 |

## 📊 Monitoring Training

```bash
# During training, watch:
✓ Training loss should decrease
✓ Validation accuracy should improve
✓ No NaN or Inf in metrics
⚠ If loss increasing: learning rate too high, bad data
⚠ If accuracy plateauing: need more data or model capacity
```

## 🚢 Deployment

### Local Testing
```bash
set MODEL_PATH=models/multimodal_bundle.joblib
python -m uvicorn server.main:app --reload
```

### Production Deployment
```bash
# With Gunicorn (Linux/Mac)
gunicorn -w 4 -k uvicorn.workers.UvicornWorker server.main:app

# With Docker
docker build -t neonatal-cry:latest .
docker run -p 8000:8000 neonatal-cry:latest

# With FastAPI directly
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

## 📞 Next Steps

1. **Run tests**: `python test_integration.py`
2. **Prepare data**: Create training CSV with ECG/RESP values
3. **Train model**: `python ml/train_multimodal.py --physio-csv data/physio_data.csv`
4. **Start API**: Set MODEL_PATH and run uvicorn
5. **Make predictions**: Use Python, cURL, or React client
6. **Iterate**: Collect more data, improve model accuracy

## 📖 Additional Resources

- Full integration guide: [MULTIMODAL_INTEGRATION.md](docs/MULTIMODAL_INTEGRATION.md)
- Quick start: [QUICK_START_ECG_RESP.md](docs/QUICK_START_ECG_RESP.md)
- Integration summary: [INTEGRATION_SUMMARY.md](INTEGRATION_SUMMARY.md)
- Python examples: [examples/predict_with_physio.py](examples/predict_with_physio.py)
- React component: [examples/react_integration.tsx](examples/react_integration.tsx)
- Sensor utilities: [scripts/sensor_preprocessing.py](scripts/sensor_preprocessing.py)

---

**Status**: ✅ **INTEGRATION COMPLETE**

All components tested and ready for production use!
