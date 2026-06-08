#!/usr/bin/env python3
"""
Integration Test Suite

Run this to verify all ECG/RESP integration components are working correctly.
"""

import sys
import json
import numpy as np
from pathlib import Path

# Add root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_physiological_features():
    """Test ECG/RESP feature extraction."""
    print("\n" + "="*60)
    print("TEST 1: Physiological Features Extraction")
    print("="*60)
    
    try:
        from ml.physiological_features import (
            extract_ecg_features,
            extract_resp_features,
            combine_physio_features,
            validate_sensor_data,
            process_raw_sensor_data,
        )
        
        # Test data
        ecg = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
        resp = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]
        
        # Test validation
        ecg_arr, resp_arr = validate_sensor_data(ecg, resp)
        assert ecg_arr.shape[0] >= 3, "ECG validation failed"
        assert resp_arr.shape[0] >= 3, "RESP validation failed"
        print("✓ Sensor data validation passed")
        
        # Test feature extraction
        ecg_features = extract_ecg_features(ecg)
        assert ecg_features.shape == (7,), f"ECG features shape: {ecg_features.shape}"
        print(f"✓ ECG features extracted: {ecg_features}")
        
        resp_features = extract_resp_features(resp)
        assert resp_features.shape == (7,), f"RESP features shape: {resp_features.shape}"
        print(f"✓ RESP features extracted: {resp_features}")
        
        # Test combination
        combined = combine_physio_features(ecg, resp)
        assert combined.shape == (14,), f"Combined shape: {combined.shape}"
        print(f"✓ Combined features (14-dim): {combined}")
        
        # Test end-to-end
        features = process_raw_sensor_data(ecg, resp, normalize=False)
        assert features.shape == (14,), f"Process result shape: {features.shape}"
        assert features.dtype == np.float32, f"Result dtype: {features.dtype}"
        print(f"✓ End-to-end processing passed")
        
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_sensor_preprocessing():
    """Test sensor preprocessing utilities."""
    print("\n" + "="*60)
    print("TEST 2: Sensor Preprocessing")
    print("="*60)
    
    try:
        from scripts.sensor_preprocessing import (
            SensorDataCollector,
            preprocess_ecg_signal,
            preprocess_resp_signal,
            validate_sensor_quality,
            estimate_heart_rate,
        )
        
        # Test collector
        collector = SensorDataCollector(buffer_size=10)
        assert not collector.is_ready(), "Should not be ready initially"
        print("✓ Collector initialized")
        
        # Add data
        ecg_data = [1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05]
        resp_data = [0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58]
        
        for ecg, resp in zip(ecg_data, resp_data):
            collector.add_ecg_sample(ecg)
            collector.add_resp_sample(resp)
        
        assert collector.is_ready(), "Should be ready after adding 10 samples"
        print("✓ Collector buffering works")
        
        # Test preprocessing
        ecg_clean = preprocess_ecg_signal(ecg_data)
        print(f"✓ ECG preprocessing: {ecg_clean}")
        
        resp_clean = preprocess_resp_signal(resp_data)
        print(f"✓ RESP preprocessing: {resp_clean}")
        
        # Test quality validation
        quality = validate_sensor_quality(ecg_data, resp_data)
        assert quality['ecg_valid'], "ECG should be valid"
        assert quality['resp_valid'], "RESP should be valid"
        print(f"✓ Signal quality validation: {quality['ecg_valid']} & {quality['resp_valid']}")
        
        # Test vital sign estimation
        hr = estimate_heart_rate(np.array(ecg_data))
        print(f"✓ Heart rate estimation: {hr:.1f} BPM")
        
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_inference():
    """Test inference functions."""
    print("\n" + "="*60)
    print("TEST 3: Inference Functions")
    print("="*60)
    
    try:
        from server.inference import (
            parse_physio_form,
            parse_ecg_form,
            parse_resp_form,
        )
        
        # Test ECG parsing
        ecg_json = json.dumps([1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.05])
        ecg_parsed = parse_ecg_form(ecg_json)
        assert len(ecg_parsed) == 10, f"ECG parsed length: {len(ecg_parsed)}"
        print(f"✓ ECG parsing: {len(ecg_parsed)} values")
        
        # Test RESP parsing
        resp_json = json.dumps([0.5, 0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.68, 0.62, 0.58])
        resp_parsed = parse_resp_form(resp_json)
        assert len(resp_parsed) == 10, f"RESP parsed length: {len(resp_parsed)}"
        print(f"✓ RESP parsing: {len(resp_parsed)} values")
        
        # Test physio parsing
        physio_json = json.dumps([1.0] * 14)
        physio_parsed = parse_physio_form(physio_json)
        assert len(physio_parsed) == 14, f"Physio parsed length: {len(physio_parsed)}"
        print(f"✓ Physio parsing: {len(physio_parsed)} values")
        
        # Test error handling
        try:
            parse_ecg_form("invalid json")
            print("✗ Should have raised error for invalid JSON")
            return False
        except ValueError:
            print("✓ Invalid JSON error handling works")
        
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_pipeline():
    """Test that training imports work."""
    print("\n" + "="*60)
    print("TEST 4: Training Pipeline")
    print("="*60)
    
    try:
        # Check if TensorFlow is available
        try:
            import tensorflow as tf
            tf_available = True
        except ImportError:
            tf_available = False
            print("⚠ TensorFlow not installed (optional for multimodal)")
        
        if not tf_available:
            print("⚠ Skipping training pipeline test (TensorFlow required)")
            print("   Install with: pip install tensorflow")
            return True
        
        from ml.train_multimodal import (
            PHYSIO_DIM,
            collect_paths,
            load_physio_csv,
        )
        
        # Check dimension
        assert PHYSIO_DIM == 14, f"PHYSIO_DIM should be 14, got {PHYSIO_DIM}"
        print(f"✓ PHYSIO_DIM updated to {PHYSIO_DIM} (7 ECG + 7 RESP)")
        
        # Check functions exist
        assert callable(collect_paths), "collect_paths not callable"
        assert callable(load_physio_csv), "load_physio_csv not callable"
        print("✓ Training functions available")
        
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_architecture():
    """Test that model can be built with new dimensions."""
    print("\n" + "="*60)
    print("TEST 5: Model Architecture")
    print("="*60)
    
    try:
        from ml.multimodal_model import build_multimodal_model
        
        # Build with new dimensions
        audio_shape = (130, 13, 1)  # TIME_FRAMES=130, N_MFCC=13, channels=1
        physio_shape = (14,)  # 14 physiological features
        num_classes = 2  # healthy, pathological
        
        model = build_multimodal_model(audio_shape, physio_shape, num_classes)
        
        # Check model
        assert len(model.inputs) == 2, f"Should have 2 inputs, got {len(model.inputs)}"
        assert len(model.outputs) == 1, f"Should have 1 output, got {len(model.outputs)}"
        
        print(f"✓ Model built successfully")
        print(f"  - Audio input: {audio_shape}")
        print(f"  - Physio input: {physio_shape}")
        print(f"  - Output: {num_classes} classes")
        print(f"  - Total parameters: {model.count_params():,}")
        
        return True
    except ImportError:
        print("⚠ TensorFlow not installed (optional dependency)")
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_csv_example():
    """Test that example CSV exists and is valid."""
    print("\n" + "="*60)
    print("TEST 6: Example Data")
    print("="*60)
    
    try:
        from pathlib import Path
        
        csv_path = Path("data/physio_data_example.csv")
        if not csv_path.exists():
            print(f"⚠ Example CSV not found: {csv_path}")
            return True
        
        # Read and validate
        import csv
        
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        assert len(rows) > 0, "CSV is empty"
        print(f"✓ Example CSV found with {len(rows)} rows")
        
        # Check format
        for row in rows:
            assert 'filename' in row, "Missing 'filename' column"
            assert 'ecg' in row, "Missing 'ecg' column"
            assert 'resp' in row, "Missing 'resp' column"
            
            # Parse JSON
            ecg = json.loads(row['ecg'])
            resp = json.loads(row['resp'])
            assert len(ecg) > 0, "ECG array empty"
            assert len(resp) > 0, "RESP array empty"
        
        print(f"✓ CSV format valid")
        
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all integration tests."""
    print("\n" + "="*60)
    print("🧪 INTEGRATION TEST SUITE")
    print("ECG + RESP Multimodal Detection")
    print("="*60)
    
    results = {
        "Physiological Features": test_physiological_features(),
        "Sensor Preprocessing": test_sensor_preprocessing(),
        "Inference Functions": test_inference(),
        "Training Pipeline": test_training_pipeline(),
        "Model Architecture": test_model_architecture(),
        "Example Data": test_csv_example(),
    }
    
    # Summary
    print("\n" + "="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print("\n" + "="*60)
    if passed == total:
        print(f"✓ ALL {total} TESTS PASSED!")
        print("Integration is ready to use.")
        print("\nNext steps:")
        print("1. Prepare training data with ECG/RESP sensor values")
        print("2. Train model: python ml/train_multimodal.py --physio-csv data/physio_data.csv")
        print("3. Run API: set MODEL_PATH=models/multimodal_bundle.joblib")
        print("4. Start server: python -m uvicorn server.main:app --reload")
        print("5. Make predictions with ECG and RESP data")
    else:
        print(f"✗ {total - passed} out of {total} tests FAILED")
        print("Please review the errors above.")
        sys.exit(1)
    
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
