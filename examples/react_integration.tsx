"""
API Integration Guide - React/JavaScript Example

This example shows how to integrate the neonatal cry detection API
with ECG and RESP sensor data in a React application.
"""

// Example TypeScript/React component for sensor data integration

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

interface SensorData {
  ecg: number[];
  resp: number[];
}

interface PredictionResult {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
  filename: string;
}

interface ModelHealth {
  status: string;
  classes: string[];
  model_kind: string;
  physio_dim: number;
}

/**
 * Check API health and model configuration
 */
async function checkApiHealth(): Promise<ModelHealth> {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) {
    throw new Error(`API health check failed: ${response.statusText}`);
  }
  return response.json();
}

/**
 * Make prediction with audio + ECG + RESP
 */
async function predictWithPhysio(
  audioFile: File,
  sensorData: SensorData
): Promise<PredictionResult> {
  const formData = new FormData();
  formData.append("file", audioFile);
  
  // Convert sensor data to JSON
  formData.append("ecg", JSON.stringify(sensorData.ecg));
  formData.append("resp", JSON.stringify(sensorData.resp));
  
  const response = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: formData,
  });
  
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || "Prediction failed");
  }
  
  return response.json();
}

/**
 * Make prediction with audio only
 */
async function predictAudioOnly(audioFile: File): Promise<PredictionResult> {
  const formData = new FormData();
  formData.append("file", audioFile);
  
  const response = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: formData,
  });
  
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || "Prediction failed");
  }
  
  return response.json();
}

/**
 * Collect sensor data from device (example)
 */
class SensorDataCollector {
  private ecgBuffer: number[] = [];
  private respBuffer: number[] = [];
  private bufferSize: number = 10;
  
  constructor(bufferSize: number = 10) {
    this.bufferSize = bufferSize;
  }
  
  addECGValue(value: number): boolean {
    this.ecgBuffer.push(value);
    if (this.ecgBuffer.length > this.bufferSize) {
      this.ecgBuffer.shift();
    }
    return this.isReady();
  }
  
  addRESPValue(value: number): boolean {
    this.respBuffer.push(value);
    if (this.respBuffer.length > this.bufferSize) {
      this.respBuffer.shift();
    }
    return this.isReady();
  }
  
  isReady(): boolean {
    return this.ecgBuffer.length >= this.bufferSize && 
           this.respBuffer.length >= this.bufferSize;
  }
  
  getData(): SensorData | null {
    if (!this.isReady()) {
      return null;
    }
    return {
      ecg: [...this.ecgBuffer],
      resp: [...this.respBuffer],
    };
  }
  
  reset(): void {
    this.ecgBuffer = [];
    this.respBuffer = [];
  }
  
  getProgress(): { ecg: number; resp: number } {
    return {
      ecg: this.ecgBuffer.length,
      resp: this.respBuffer.length,
    };
  }
}

/**
 * React Hook for multimodal prediction
 */
function useMultimodalPrediction() {
  const [result, setResult] = React.useState<PredictionResult | null>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [modelHealth, setModelHealth] = React.useState<ModelHealth | null>(null);
  
  React.useEffect(() => {
    checkApiHealth()
      .then(setModelHealth)
      .catch((err) => setError(`Failed to check API: ${err.message}`));
  }, []);
  
  const predict = async (
    audioFile: File,
    sensorData?: SensorData
  ) => {
    setLoading(true);
    setError(null);
    
    try {
      let result;
      if (sensorData) {
        result = await predictWithPhysio(audioFile, sensorData);
      } else {
        result = await predictAudioOnly(audioFile);
      }
      setResult(result);
      return result;
    } catch (err) {
      const message = err instanceof Error ? err.message : "Unknown error";
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }
  };
  
  return { predict, result, loading, error, modelHealth };
}

/**
 * React Component Example
 */
function CryDetectionComponent() {
  const { predict, result, loading, error, modelHealth } = 
    useMultimodalPrediction();
  const sensorCollector = React.useRef(new SensorDataCollector(10));
  const [sensorProgress, setSensorProgress] = React.useState({ ecg: 0, resp: 0 });
  
  const handleAudioFileSelected = async (file: File) => {
    try {
      // Get collected sensor data (if any)
      const sensorData = sensorCollector.current.getData();
      
      // Make prediction
      await predict(file, sensorData || undefined);
      
      // Reset for next recording
      sensorCollector.current.reset();
      setSensorProgress({ ecg: 0, resp: 0 });
    } catch (err) {
      console.error("Prediction failed:", err);
    }
  };
  
  const handleECGValue = (value: number) => {
    const ready = sensorCollector.current.addECGValue(value);
    setSensorProgress(sensorCollector.current.getProgress());
  };
  
  const handleRESPValue = (value: number) => {
    const ready = sensorCollector.current.addRESPValue(value);
    setSensorProgress(sensorCollector.current.getProgress());
  };
  
  if (!modelHealth) {
    return <div>Loading model...</div>;
  }
  
  return (
    <div className="cry-detection">
      <h1>🏥 Neonatal Cry Analysis</h1>
      
      {/* API Status */}
      <section className="api-status">
        <h2>Model Status</h2>
        <p>Status: {modelHealth.status}</p>
        <p>Classes: {modelHealth.classes.join(", ")}</p>
        <p>Physio Dimension: {modelHealth.physio_dim}</p>
      </section>
      
      {/* Sensor Data Collection */}
      <section className="sensor-collection">
        <h2>📊 Sensor Data Collection</h2>
        <div>
          <p>ECG Samples: {sensorProgress.ecg}/10</p>
          <progress value={sensorProgress.ecg} max={10} />
        </div>
        <div>
          <p>RESP Samples: {sensorProgress.resp}/10</p>
          <progress value={sensorProgress.resp} max={10} />
        </div>
        <p>
          Status: {sensorCollector.current.isReady() 
            ? "✓ Ready for prediction" 
            : "⏳ Collecting data"}
        </p>
      </section>
      
      {/* Audio Upload */}
      <section className="audio-upload">
        <h2>🎤 Upload Audio</h2>
        <input
          type="file"
          accept="audio/*"
          onChange={(e) => {
            const file = e.currentTarget.files?.[0];
            if (file) {
              handleAudioFileSelected(file);
            }
          }}
          disabled={loading}
        />
      </section>
      
      {/* Loading State */}
      {loading && <div className="loading">🔄 Processing...</div>}
      
      {/* Error Display */}
      {error && <div className="error">❌ Error: {error}</div>}
      
      {/* Results */}
      {result && (
        <section className="results">
          <h2>🎯 Prediction Results</h2>
          <div className="result-card">
            <div className="result-label">Predicted: <strong>{result.label}</strong></div>
            <div className="result-confidence">
              Confidence: <strong>{(result.confidence * 100).toFixed(1)}%</strong>
            </div>
            <div className="probabilities">
              {Object.entries(result.probabilities).map(([className, prob]) => (
                <div key={className} className="prob-row">
                  <span>{className}</span>
                  <div className="prob-bar">
                    <div 
                      className="prob-fill" 
                      style={{ width: `${prob * 100}%` }}
                    />
                  </div>
                  <span>{(prob * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}
    </div>
  );
}

// Example: Using with real sensor data (e.g., from Arduino)
async function integrateWithSensorDevice() {
  const collector = new SensorDataCollector(10);
  
  // Simulate receiving sensor data (in real app, from serial/WebSocket)
  const sensorReadings = [
    { ecg: 1.2, resp: 0.5 },
    { ecg: 0.8, resp: 0.6 },
    { ecg: 1.5, resp: 0.7 },
    // ... more readings
  ];
  
  for (const reading of sensorReadings) {
    collector.addECGValue(reading.ecg);
    collector.addRESPValue(reading.resp);
    
    if (collector.isReady()) {
      const sensorData = collector.getData();
      console.log("Sensor data ready for prediction:", sensorData);
      
      // You would then upload audio and make prediction
      break;
    }
  }
}

// Export for use in other modules
export {
  checkApiHealth,
  predictWithPhysio,
  predictAudioOnly,
  SensorDataCollector,
  useMultimodalPrediction,
  CryDetectionComponent,
  type SensorData,
  type PredictionResult,
  type ModelHealth,
};
