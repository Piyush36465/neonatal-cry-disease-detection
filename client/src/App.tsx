import { useCallback, useEffect, useState } from "react";
import "./App.css";

type Health = {
  status: string;
  classes?: string[];
  detail?: string;
  model_kind?: string;
  physio_dim?: number;
};

type PredictResult = {
  filename: string;
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
};

const api = (path: string) => path;

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [physio, setPhysio] = useState<string[]>(["", "", "", "", ""]);
  const [ecgValues, setEcgValues] = useState<string[]>(Array(10).fill(""));
  const [respValues, setRespValues] = useState<string[]>(Array(10).fill(""));
  const [usePhysioSensors, setUsePhysioSensors] = useState(false);

  const refreshHealth = useCallback(async () => {
    try {
      const r = await fetch(api("/api/health"));
      const j = (await r.json()) as Health;
      setHealth(j);
    } catch {
      setHealth({ status: "error", detail: "Cannot reach API" });
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    const d = health?.physio_dim;
    if (d != null && d > 0) {
      setPhysio((prev) => Array.from({ length: d }, (_, i) => prev[i] ?? ""));
    }
  }, [health?.physio_dim]);

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      
      // Add ECG and RESP if using sensors
      if (usePhysioSensors) {
        const ecgVals = ecgValues.map((s) => Number.parseFloat(s.trim())).filter(v => Number.isFinite(v));
        const respVals = respValues.map((s) => Number.parseFloat(s.trim())).filter(v => Number.isFinite(v));
        
        if (ecgVals.length > 0) {
          fd.append("ecg", JSON.stringify(ecgVals));
        }
        if (respVals.length > 0) {
          fd.append("resp", JSON.stringify(respVals));
        }
      } else {
        // Use legacy physio values
        const dim = health?.physio_dim ?? 0;
        if (dim > 0 && physio.length >= dim) {
          const vals = physio.slice(0, dim).map((s) => Number.parseFloat(s.trim()));
          if (vals.every((v) => Number.isFinite(v))) {
            fd.append("physio", JSON.stringify(vals));
          }
        }
      }
      
      const r = await fetch(api("/api/predict"), { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) {
        setError(j.detail ?? r.statusText);
        return;
      }
      setResult(j as PredictResult);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  };

  const ok = health?.status === "ok";

  return (
    <div className="app">
      <header className="header">
        <h1>Neonatal Cry Disease Detection</h1>
        <p className="tagline">
          Upload a short cry recording. The server runs the trained classifier and returns
          predicted class probabilities.
        </p>
      </header>

      <section className="card status-card">
        <h2>Server</h2>
        {health ? (
          <div className={ok ? "pill ok" : "pill bad"}>
            {ok ? "Connected" : "Unavailable"}
          </div>
        ) : (
          <p className="muted">Checking…</p>
        )}
        {ok && health.classes && (
          <p className="classes">
            Model classes: <strong>{health.classes.join(", ")}</strong>
            {health.model_kind && (
              <span className="muted model-kind"> ({health.model_kind})</span>
            )}
          </p>
        )}
        {!ok && health?.detail && <p className="error-text">{health.detail}</p>}
        <button type="button" className="btn ghost" onClick={() => void refreshHealth()}>
          Refresh status
        </button>
      </section>

      <section className="card">
        <h2>Analyze audio</h2>
        <form onSubmit={(e) => void onSubmit(e)} className="form">
          <label className="file-label">
            <span className="file-btn">Choose WAV / audio file</span>
            <input
              type="file"
              accept="audio/*,.wav,.flac,.ogg,.mp3"
              onChange={(e) => {
                const f = e.target.files?.[0];
                setFile(f ?? null);
                setResult(null);
                setError(null);
              }}
            />
            {file && <span className="file-name">{file.name}</span>}
          </label>
          {ok && health.physio_dim != null && health.physio_dim > 0 && (
            <div className="physio-block">
              <div className="physio-mode-toggle">
                <label className="toggle-label">
                  <input
                    type="checkbox"
                    checked={usePhysioSensors}
                    onChange={(e) => {
                      setUsePhysioSensors(e.target.checked);
                      setError(null);
                    }}
                  />
                  <span>Use ECG & RESP sensors (new)</span>
                </label>
              </div>

              {usePhysioSensors ? (
                <div className="sensor-inputs">
                  <div className="sensor-section">
                    <h3>ECG Sensor Data</h3>
                    <p className="sensor-hint">Enter 10 ECG sensor values (optional)</p>
                    <div className="sensor-grid">
                      {Array.from({ length: 10 }, (_, i) => (
                        <label key={`ecg-${i}`} className="sensor-cell">
                          <span className="sensor-label">ECG{i + 1}</span>
                          <input
                            type="number"
                            step="any"
                            value={ecgValues[i] ?? ""}
                            onChange={(e) => {
                              const next = [...ecgValues];
                              next[i] = e.target.value;
                              setEcgValues(next);
                            }}
                            placeholder="0.0"
                          />
                        </label>
                      ))}
                    </div>
                  </div>

                  <div className="sensor-section">
                    <h3>RESP Sensor Data</h3>
                    <p className="sensor-hint">Enter 10 RESP sensor values (optional)</p>
                    <div className="sensor-grid">
                      {Array.from({ length: 10 }, (_, i) => (
                        <label key={`resp-${i}`} className="sensor-cell">
                          <span className="sensor-label">RESP{i + 1}</span>
                          <input
                            type="number"
                            step="any"
                            value={respValues[i] ?? ""}
                            onChange={(e) => {
                              const next = [...respValues];
                              next[i] = e.target.value;
                              setRespValues(next);
                            }}
                            placeholder="0.0"
                          />
                        </label>
                      ))}
                    </div>
                  </div>

                  <p className="sensor-info">
                    💡 <strong>Quick fill:</strong> Paste values separated by commas in any ECG field to auto-fill
                  </p>
                </div>
              ) : (
                <div className="physio-legacy">
                  <p className="physio-hint">
                    Optional: enter {health.physio_dim} physiological values (multimodal model). Leave
                    blank to use zeros.
                  </p>
                  <div className="physio-grid">
                    {Array.from({ length: health.physio_dim }, (_, i) => (
                      <label key={i} className="physio-cell">
                        <span className="physio-label">p{i + 1}</span>
                        <input
                          type="number"
                          step="any"
                          value={physio[i] ?? ""}
                          onChange={(e) => {
                            const next = [...physio];
                            next[i] = e.target.value;
                            setPhysio(next);
                          }}
                          placeholder="—"
                        />
                      </label>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
          <button type="submit" className="btn primary" disabled={!file || !ok || loading}>
            {loading ? "Analyzing…" : "Run detection"}
          </button>
        </form>
        {error && <p className="error-text">{error}</p>}
        {result && (
          <div className="result">
            <h3>Result</h3>
            <p className="prediction">
              Predicted: <strong>{result.label}</strong>
              <span className="confidence">
                ({Math.round(result.confidence * 1000) / 10}% confidence)
              </span>
            </p>
            <ul className="probs">
              {Object.entries(result.probabilities)
                .sort((a, b) => b[1] - a[1])
                .map(([name, p]) => (
                  <li key={name}>
                    <span>{name}</span>
                    <div className="bar-wrap">
                      <div className="bar" style={{ width: `${p * 100}%` }} />
                    </div>
                    <span className="pct">{Math.round(p * 1000) / 10}%</span>
                  </li>
                ))}
            </ul>
          </div>
        )}
      </section>

      <footer className="footer">
        <p>
          Demo pipeline: replace synthetic data in <code>data/raw/</code> with a real neonatal cry
          dataset for clinical research. This UI is not a medical device.
        </p>
      </footer>
    </div>
  );
}
