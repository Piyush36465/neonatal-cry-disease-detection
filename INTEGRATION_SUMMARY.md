# ECG + RESP Integration Summary

## 📋 What Was Integrated

Complete multimodal disease detection system combining:
- **Audio Input**: Neonatal cry recordings (MFCC features)
- **ECG Input**: Cardiac signals (10 sensor values → 7 extracted features)
- **RESP Input**: Respiration signals (10 sensor values → 7 extracted features)

## 🗂️ Files Created/Modified

### New Files Created

| File | Purpose |
|------|---------|
| `ml/physiological_features.py` | ECG/RESP feature extraction module |
| `scripts/sensor_preprocessing.py` | Real-time sensor data collection and preprocessing |
| `examples/predict_with_physio.py` | Python example for API usage |
| `examples/react_integration.tsx` | React TypeScript example for frontend integration |
| `docs/MULTIMODAL_INTEGRATION.md` | Comprehensive integration documentation |
| `docs/QUICK_START_ECG_RESP.md` | Quick start guide for ECG/RESP setup |
| `data/physio_data_example.csv` | Example training data with physiological values |

### Modified Files

| File | Changes |
|------|---------|
| `ml/train_multimodal.py` | Updated to load ECG/RESP from CSV, changed PHYSIO_DIM from 5 to 14 |
| `server/inference.py` | Added ECG/RESP processing, updated prediction functions |
| `server/main.py` | Updated `/api/predict` endpoint to accept ECG and RESP parameters |
| `README.md` | Added multimodal with ECG/RESP documentation |

## 🔧 Key Components

### 1. Feature Extraction (`ml/physiological_features.py`)
```
ECG Values (10 samples) → [mean, std, min, max, range, median, energy]
RESP Values (10 samples) → [mean, std, min, max, range, median, amplitude]
Combined: 14-dimensional feature vector
```

### 2. API Enhancements (`server/main.py`)
**Endpoint:** `POST /api/predict`

**Parameters:**
- `file` - Audio file (required)
- `ecg` - JSON array of ECG values (optional)
- `resp` - JSON array of RESP values (optional)
- `physio` - Direct feature vector (optional, legacy)

**Example:**
```python
response = requests.post(
    "http://localhost:8000/api/predict",
    files={"file": open("cry.wav", "rb")},
    data={
        "ecg": "[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]",
        "resp": "[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
    }
)
```

### 3. Training Enhancement (`ml/train_multimodal.py`)
**New parameter:** `--physio-csv`

```bash
python ml/train_multimodal.py --physio-csv data/physio_data.csv
```

**CSV Format:**
```csv
filename,ecg,resp
audio.wav,"[...]","[...]"
```

### 4. Sensor Preprocessing (`scripts/sensor_preprocessing.py`)
- Real-time data collection with buffering
- Signal filtering (moving average)
- Baseline wander removal
- Z-score normalization
- Signal quality validation
- Heart rate estimation
- Respiration rate estimation

## 📊 Feature Engineering

### ECG Features (7)
1. Mean - Average value
2. Std Dev - Variability
3. Min - Minimum value
4. Max - Maximum value
5. Range - Max - Min
6. Median - Central value
7. Energy - Sum of squares

### RESP Features (7)
1. Mean - Average value
2. Std Dev - Variability
3. Min - Minimum value
4. Max - Maximum value
5. Range - Max - Min
6. Median - Central value
7. Amplitude - Peak-to-peak

### Total: 14-dimensional vector

## 🏗️ Architecture

```
                Audio File
                   │
        ┌──────────┴──────────┐
        │                     │
      MFCC                ECG/RESP
    Extraction           Processing
        │                    │
    (130×13)           (Extract 14
      CNN               features)
        │                    │
    128 dims              64 dims
        │                    │
        └────────┬───────────┘
                 │
            Concatenate
           (192 features)
                 │
            Dense Fusion
           (128→64 dims)
                 │
           Output Layer
            (Softmax)
                 │
            Prediction
```

## 📈 Training Workflow

### Step 1: Prepare Data
```
data/raw/
├── healthy/
│   ├── sample1.wav
│   └── sample2.wav
└── pathological/
    ├── sick1.wav
    └── sick2.wav

data/physio_data.csv:
filename,ecg,resp
sample1.wav,"[...]","[...]"
...
```

### Step 2: Train Model
```bash
python ml/train_multimodal.py --physio-csv data/physio_data.csv
```

### Step 3: Run API
```bash
set MODEL_PATH=models/multimodal_bundle.joblib
python -m uvicorn server.main:app --reload
```

### Step 4: Make Predictions
```python
# With ECG and RESP
requests.post(url, files={"file": audio}, data={"ecg": ecg_json, "resp": resp_json})

# With audio only
requests.post(url, files={"file": audio})
```

## 🔌 Sensor Integration Examples

### Real-time Collection
```python
from scripts.sensor_preprocessing import SensorDataCollector

collector = SensorDataCollector(buffer_size=10)

# From hardware
for reading in sensor_stream:
    collector.add_ecg_sample(reading.ecg)
    collector.add_resp_sample(reading.resp)
    
    if collector.is_ready():
        ecg, resp = collector.get_full_buffers()
        # Ready for prediction
```

### Signal Preprocessing
```python
from scripts.sensor_preprocessing import preprocess_ecg_signal, preprocess_resp_signal

ecg_clean = preprocess_ecg_signal(raw_ecg, smooth=True, detrend=True)
resp_clean = preprocess_resp_signal(raw_resp, smooth=True, detrend=True)
```

### Signal Quality Validation
```python
from scripts.sensor_preprocessing import validate_sensor_quality

quality = validate_sensor_quality(ecg, resp)
if quality['ecg_valid'] and quality['resp_valid']:
    print("Signals are good for prediction")
```

## 🌐 Frontend Integration

### React Hook
```typescript
const { predict, result, loading, error } = useMultimodalPrediction();

await predict(audioFile, {
    ecg: [1.2, 0.8, 1.5, ...],
    resp: [0.5, 0.6, 0.7, ...]
});
```

### Real-time Sensor Display
```typescript
const collector = new SensorDataCollector(10);
const progress = collector.getProgress();

// Show in UI
<progress value={progress.ecg} max={10} />
<progress value={progress.resp} max={10} />
```

## 📚 Documentation Files

1. **MULTIMODAL_INTEGRATION.md** - Complete integration guide
2. **QUICK_START_ECG_RESP.md** - Step-by-step quick start
3. **README.md** (updated) - Overview and examples

## 🧪 Testing

### Unit Tests
```python
from ml.physiological_features import extract_ecg_features, extract_resp_features

ecg = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
resp = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]

ecg_feat = extract_ecg_features(ecg)  # shape: (7,)
resp_feat = extract_resp_features(resp)  # shape: (7,)
```

### API Testing
```bash
# Check health
curl http://localhost:8000/api/health

# Make prediction
curl -X POST http://localhost:8000/api/predict \
  -F "file=@test.wav" \
  -F "ecg=[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]" \
  -F "resp=[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
```

## ⚙️ Configuration

### Model Dimensions
- **Audio**: 130 time frames × 13 MFCC coefficients × 1 channel
- **Physio**: 14 features (7 ECG + 7 RESP)
- **Hidden layers**: 128 → 64 dimensions

### Network Parameters
- **Optimizer**: Adam
- **Loss**: Categorical crossentropy
- **Metrics**: Accuracy
- **Default epochs**: 30
- **Default batch size**: 32

## 🔄 Data Flow

```
Sensor Device
    ↓
Real-time Stream (ECG + RESP)
    ↓
SensorDataCollector (buffer 10 samples)
    ↓
Signal Preprocessing (smooth, detrend, normalize)
    ↓
Feature Extraction (14-dim vector)
    ↓
API Request (with audio file)
    ↓
Model Prediction
    ↓
Result & Confidence
```

## 🎯 Use Cases

1. **Telemedicine**: Send cry + vital signs for remote diagnosis
2. **Clinical Research**: Correlate cry patterns with physiological markers
3. **Neonatal Monitoring**: Real-time condition assessment
4. **IoT Devices**: Edge computing on low-power sensors
5. **Wearable Integration**: Combine multiple sensor modalities

## 🚀 Next Steps

1. **Collect more data**: Train with diverse sensor readings
2. **Fine-tune preprocessing**: Adjust filters for your sensors
3. **Deploy to edge**: Optimize model for IoT devices
4. **Integrate with EMR**: Connect to hospital systems
5. **Validate clinically**: Test with medical-grade equipment

## 📞 Support

- Full documentation: See `docs/` folder
- Examples: See `examples/` folder
- Utilities: See `scripts/` folder
- Questions: Check inline code comments and docstrings
