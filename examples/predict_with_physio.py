#!/usr/bin/env python3
"""
Example: Using the Multimodal API with ECG and RESP Data

This script demonstrates how to make predictions using the integrated
ECG + RESP + Audio multimodal model.
"""

import json
import sys
from pathlib import Path

import requests

# API endpoint
API_URL = "http://localhost:8000"


def predict_with_ecg_resp(
    audio_file: str,
    ecg_values: list[float],
    resp_values: list[float],
) -> dict:
    """
    Make a prediction using audio + ECG + RESP sensor data.
    
    Args:
        audio_file: Path to cry audio file
        ecg_values: List of ECG sensor values (≥3 values)
        resp_values: List of RESP sensor values (≥3 values)
    
    Returns:
        Prediction result dict with label, confidence, probabilities
    """
    print(f"\n🎤 Processing: {audio_file}")
    print(f"📊 ECG values: {ecg_values}")
    print(f"📊 RESP values: {resp_values}")
    
    # Prepare the request
    try:
        with open(audio_file, "rb") as f:
            files = {"file": f}
            data = {
                "ecg": json.dumps(ecg_values),
                "resp": json.dumps(resp_values)
            }
            
            print("\n📡 Sending request to API...")
            response = requests.post(
                f"{API_URL}/api/predict",
                files=files,
                data=data,
                timeout=30
            )
            response.raise_for_status()
    except FileNotFoundError:
        print(f"❌ Error: Audio file not found: {audio_file}")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        print(f"❌ Error: API request failed: {e}")
        sys.exit(1)
    
    result = response.json()
    return result


def predict_with_audio_only(audio_file: str) -> dict:
    """
    Make a prediction using audio only (physiological data defaults to zeros).
    
    Args:
        audio_file: Path to cry audio file
    
    Returns:
        Prediction result dict
    """
    print(f"\n🎤 Processing: {audio_file} (audio only)")
    
    try:
        with open(audio_file, "rb") as f:
            files = {"file": f}
            response = requests.post(
                f"{API_URL}/api/predict",
                files=files,
                timeout=30
            )
            response.raise_for_status()
    except FileNotFoundError:
        print(f"❌ Error: Audio file not found: {audio_file}")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        print(f"❌ Error: API request failed: {e}")
        sys.exit(1)
    
    return response.json()


def check_health() -> dict:
    """Check API health and model configuration."""
    try:
        response = requests.get(f"{API_URL}/api/health", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ Error: Cannot connect to API: {e}")
        print("Make sure the server is running:")
        print("  set MODEL_PATH=models/multimodal_bundle.joblib")
        print("  python -m uvicorn server.main:app --reload")
        sys.exit(1)


def print_result(result: dict) -> None:
    """Pretty print prediction result."""
    print("\n" + "=" * 60)
    print("🎯 PREDICTION RESULT")
    print("=" * 60)
    print(f"Filename: {result.get('filename', 'N/A')}")
    print(f"Predicted Class: {result.get('label', 'N/A')}")
    print(f"Confidence: {result.get('confidence', 0):.2%}")
    print("\nClass Probabilities:")
    for class_name, prob in result.get('probabilities', {}).items():
        bar = "█" * int(prob * 20)
        print(f"  {class_name:15} {prob:6.2%} {bar}")
    print("=" * 60)


def main():
    """Run example predictions."""
    print("\n" + "=" * 60)
    print("🏥 NEONATAL CRY + ECG/RESP DISEASE DETECTION")
    print("=" * 60)
    
    # Check API health
    print("\n✅ Checking API health...")
    health = check_health()
    print(f"API Status: {health['status']}")
    print(f"Model Type: {health.get('model_kind', 'unknown')}")
    print(f"Classes: {', '.join(health['classes'])}")
    print(f"Physio Dimension: {health.get('physio_dim', 'N/A')}")
    
    # Example 1: With ECG and RESP
    print("\n" + "-" * 60)
    print("Example 1: Prediction with ECG + RESP + Audio")
    print("-" * 60)
    
    ecg_healthy = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
    resp_healthy = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]
    
    # You would use your actual audio file here
    audio_file = "data/raw/healthy/sample.wav"
    if Path(audio_file).exists():
        try:
            result = predict_with_ecg_resp(audio_file, ecg_healthy, resp_healthy)
            print_result(result)
        except Exception as e:
            print(f"⚠️  Could not make prediction: {e}")
    else:
        print(f"⚠️  Audio file not found: {audio_file}")
        print("   Using available audio from data/raw/ directory")
    
    # Example 2: With Audio only
    print("\n" + "-" * 60)
    print("Example 2: Prediction with Audio Only")
    print("-" * 60)
    
    if Path(audio_file).exists():
        try:
            result = predict_with_audio_only(audio_file)
            print_result(result)
        except Exception as e:
            print(f"⚠️  Could not make prediction: {e}")
    
    # Example 3: Abnormal case
    print("\n" + "-" * 60)
    print("Example 3: Abnormal ECG/RESP Pattern")
    print("-" * 60)
    
    ecg_abnormal = [2.5, 2.8, 2.3, 2.6, 2.4, 2.7, 2.2, 2.9, 2.5, 2.6]
    resp_abnormal = [0.3, 0.4, 0.25, 0.35, 0.32, 0.38, 0.28, 0.42, 0.31, 0.29]
    
    if Path(audio_file).exists():
        try:
            result = predict_with_ecg_resp(audio_file, ecg_abnormal, resp_abnormal)
            print_result(result)
        except Exception as e:
            print(f"⚠️  Could not make prediction: {e}")
    
    print("\n✅ Examples completed!")
    print("\nFor more information, see docs/MULTIMODAL_INTEGRATION.md")


if __name__ == "__main__":
    main()
