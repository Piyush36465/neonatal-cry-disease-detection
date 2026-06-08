"""
Neonatal Cry Disease Detection — API server.

Serves JSON predictions for uploaded audio and optional static client in production.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from server.inference import load_bundle, parse_physio_form, parse_ecg_form, parse_resp_form, predict_from_bytes

_DEFAULT_MODEL = _ROOT / "models" / "cry_classifier.joblib"

app = FastAPI(title="Neonatal Cry Disease Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        model_path = Path(os.environ.get("MODEL_PATH", _DEFAULT_MODEL))
        if not model_path.is_file():
            raise RuntimeError(
                f"Model not found at {model_path}. Train first: "
                "python scripts/generate_demo_dataset.py && python ml/train.py "
                "or python ml/train_multimodal.py"
            )
        _bundle = load_bundle(model_path)
    return _bundle


@app.get("/api/health")
def health():
    try:
        b = get_bundle()
        model_path = Path(os.environ.get("MODEL_PATH", _DEFAULT_MODEL))
        kind = b.get("kind", "sklearn_rf")
        out: dict = {
            "status": "ok",
            "classes": b["classes"],
            "model_path": str(model_path.resolve()),
            "model_kind": kind,
        }
        if kind == "keras_multimodal":
            out["physio_dim"] = b.get("physio_dim")
        return out
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "detail": str(e)},
        )


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    physio: str | None = Form(None),
    ecg: str | None = Form(None),
    resp: str | None = Form(None),
):
    """
    Upload cry audio with optional physiological data.
    
    Parameters:
    - file: Audio file (required)
    - physio: JSON array of floats - direct physiological features (optional, legacy)
    - ecg: JSON array of floats - ECG sensor values (optional, ~10 values)
    - resp: JSON array of floats - RESP sensor values (optional, ~10 values)
    
    For multimodal models:
    - Provide EITHER physio (direct features) OR both ecg+resp (sensor data)
    - If none provided, uses zeros
    """
    if not file.filename:
        raise HTTPException(400, "No file name")
    raw = await file.read()
    if len(raw) < 256:
        raise HTTPException(400, "Audio file too small or empty")

    try:
        physio_vec = parse_physio_form(physio)
        ecg_vec = parse_ecg_form(ecg)
        resp_vec = parse_resp_form(resp)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    try:
        bundle = get_bundle()
        result = predict_from_bytes(bundle, raw, physio=physio_vec, ecg=ecg_vec, resp=resp_vec)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, f"Could not process audio: {e}") from e

    return {
        "filename": file.filename,
        **result,
    }


def run():
    import uvicorn

    uvicorn.run(
        "server.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        reload=os.environ.get("RELOAD", "").lower() in ("1", "true", "yes"),
    )


if __name__ == "__main__":
    run()
