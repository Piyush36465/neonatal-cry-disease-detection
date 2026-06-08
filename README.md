# Neonatal Cry Disease Detection

End-to-end **client–server** demo: a **FastAPI** backend loads a trained **scikit-learn** model (MFCC features + Random Forest), and a **React (Vite)** web client uploads audio and shows the predicted class and probabilities.

This is a **research / educational** template. Synthetic demo audio is included so the pipeline runs immediately; swap in a real labeled neonatal cry dataset for serious work. **Not a medical device.**

## Architecture

- **Client** (`client/`): React UI, dev server with proxy to the API (`/api` → `http://127.0.0.1:8000`).
- **Server** (`server/`): REST API — `GET /api/health`, `POST /api/predict` (multipart file field `file`).
- **ML** (`ml/`): Shared MFCC extraction (`features.py`) and training (`train.py`).
- **Data** (`data/raw/<class>/`): One subfolder per class (default: `healthy`, `pathological`).
- **Config** (`config/env.example`): Optional environment variable template.

### Repository layout

See **`STRUCTURE.txt`** in the project root for a full folder and file map. Summary:

| Path | Purpose |
|------|---------|
| `server/` | REST API (FastAPI) |
| `client/` | Web UI (React + Vite) |
| `ml/` | Feature extraction + training (`train.py`, `train_multimodal.py`) |
| `scripts/` | Dataset helpers (e.g. demo WAV generator) |
| `data/raw/<class>/` | Labeled audio for training |
| `models/` | Saved classifier (`cry_classifier.joblib` after training) |
| `config/` | Example env vars |

## Quick start (Windows / PowerShell)

From the project root `neonatal-cry-disease-detection`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_demo_dataset.py
python ml/train.py
python -m uvicorn server.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd client
npm install
npm run dev
```

Open the URL Vite prints (usually `http://localhost:5173`). Upload a `.wav` file; results appear on the page.

### Environment variables (optional)

| Variable | Purpose |
|----------|---------|
| `MODEL_PATH` | Path to the joblib bundle (default: `models/cry_classifier.joblib`) |
| `CORS_ORIGINS` | Comma-separated allowed browser origins |
| `HOST` / `PORT` | Used by `python server/main.py` |

## Using your own dataset

1. Place audio under `data/raw/<your_class_name>/` (WAV, FLAC, OGG, MP3).
2. Use **at least two** class folders and enough files per class.
3. Run `python ml/train.py` (optionally `--data-dir` and `--output`).

### Donate-a-Cry (cleaned corpus, local)

The [Donate-a-Cry cleaned and updated data](https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data) (ODbL) fits this repo’s layout: one folder per cry-reason label (`hungry`, `tired`, `belly_pain`, `burping`, `discomfort`). Fetch it into `data/datasets/donateacry/`:

```powershell
python scripts/setup_donateacry_dataset.py
python ml/train.py --data-dir data/datasets/donateacry
```

That trains a **six-class cry-cause** model (not the default `healthy` / `pathological` demo). The web UI will show whatever class names are stored in the saved joblib bundle.

### Multimodal model (TensorFlow: CNN on MFCC + physio MLP)

Train a Keras model with audio folder layout plus optional ECG/RESP sensor data.

**Audio-only training** (physio defaults to zeros):
```powershell
pip install -r requirements.txt
python ml/train_multimodal.py --data-dir data/raw --epochs 30
$env:MODEL_PATH = "models/multimodal_bundle.joblib"
python -m uvicorn server.main:app --reload --host 127.0.0.1 --port 8001
```

**With ECG and RESP sensor data** (14-dimensional physiological features):

1. Create CSV with sensor data:
```csv
filename,ecg,resp
healthy_01.wav,"[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]","[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]"
pathological_01.wav,"[2.5, 2.8, 2.3, 2.6, 2.4, 2.7, 2.2, 2.9, 2.5, 2.6]","[0.3, 0.4, 0.25, 0.35, 0.32, 0.38, 0.28, 0.42, 0.31, 0.29]"
```

2. Train with physiological data:
```powershell
python ml/train_multimodal.py --data-dir data/raw --physio-csv data/physio_data.csv --epochs 30
```

3. Make predictions with ECG and RESP:

   **Python:**
   ```python
   import requests, json
   
   response = requests.post(
       "http://localhost:8001/api/predict",
       files={"file": open("cry.wav", "rb")},
       data={
           "ecg": json.dumps([1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]),
           "resp": json.dumps([0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58])
       }
   )
   print(response.json())
   ```

   **cURL:**
   ```bash
   curl -X POST http://localhost:8001/api/predict \
     -F "file=@cry.wav" \
     -F 'ecg=[1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]' \
     -F 'resp=[0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]'
   ```

**POST /api/predict** accepts:
- `file` (required): Audio file
- `ecg` (optional): JSON array of ECG sensor values (~10 samples)
- `resp` (optional): JSON array of RESP sensor values (~10 samples)
- `physio` (optional, legacy): Direct 14-dim feature vector

Features extracted: **14 dimensions** (7 from ECG + 7 from RESP).

See **[MULTIMODAL_INTEGRATION.md](docs/MULTIMODAL_INTEGRATION.md)** and **[QUICK_START_ECG_RESP.md](docs/QUICK_START_ECG_RESP.md)** for detailed guidance.

Public sources to consider: [ICSD (infant cry / snoring)](https://arxiv.org/html/2408.10561v1), Kaggle baby-cry sets, or literature datasets such as Chillanto (check each license and citation requirements).

## Production notes

- Serve the API over HTTPS and restrict CORS.
- For deployment, run `npm run build` in `client/` and serve `client/dist/` with any static host, or mount it from FastAPI if you prefer a single origin.
