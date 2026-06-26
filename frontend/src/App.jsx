import React, { useMemo, useState } from "react";
import {
  AlertCircle,
  Check,
  Database,
  Download,
  FileSpreadsheet,
  FlaskConical,
  Loader2,
  Lock,
  Settings2,
  Upload,
} from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";

const models = [
  { id: "auto", label: "Auto", detail: "Recommended for most datasets" },
  { id: "ctgan", label: "CTGAN", detail: "Mixed tabular data" },
  { id: "tvae", label: "TVAE", detail: "Larger datasets" },
  { id: "gaussian_copula", label: "Gaussian Copula", detail: "Small and structured data" },
];

export default function App() {
  const [summary, setSummary] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const [model, setModel] = useState("auto");
  const [rows, setRows] = useState(1000);
  const [seed, setSeed] = useState(42);
  const [preserveMissing, setPreserveMissing] = useState(true);
  const [preserveBalance, setPreserveBalance] = useState(true);
  const [sensitiveColumns, setSensitiveColumns] = useState([]);

  const suggestedSensitive = useMemo(
    () => summary?.profiles.filter((profile) => profile.pii_hint).map((profile) => profile.name) ?? [],
    [summary],
  );

  async function uploadDataset(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    setError("");
    setResult(null);
    setBusy("upload");
    const body = new FormData();
    body.append("file", file);

    try {
      const response = await fetch(`${API_BASE}/api/datasets`, { method: "POST", body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? "Upload failed");
      setSummary(payload);
      setSensitiveColumns(payload.profiles.filter((profile) => profile.pii_hint).map((profile) => profile.name));
    } catch (uploadError) {
      setError(uploadError.message);
    } finally {
      setBusy("");
      event.target.value = "";
    }
  }

  async function generate() {
    if (!summary) return;
    setError("");
    setResult(null);
    setBusy("generate");

    try {
      const response = await fetch(`${API_BASE}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: summary.dataset_id,
          model,
          rows: Number(rows),
          random_seed: seed === "" ? null : Number(seed),
          preserve_class_balance: preserveBalance,
          preserve_missing_values: preserveMissing,
          sensitive_columns: sensitiveColumns,
        }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? "Generation failed");
      setResult(payload);
    } catch (generationError) {
      setError(generationError.message);
    } finally {
      setBusy("");
    }
  }

  function toggleSensitive(column) {
    setSensitiveColumns((current) =>
      current.includes(column) ? current.filter((item) => item !== column) : [...current, column],
    );
  }

  return (
    <main className="app-shell">
      <section className="workspace">
        <header className="topbar">
          <div>
            <p className="eyebrow">AIKosh Phase 1</p>
            <h1>Synthetic Data Generator</h1>
          </div>
          <label className="upload-button" title="Upload CSV or XLSX">
            {busy === "upload" ? <Loader2 className="spin" size={18} /> : <Upload size={18} />}
            <span>Upload Dataset</span>
            <input type="file" accept=".csv,.xlsx,.xls" onChange={uploadDataset} />
          </label>
        </header>

        {error && (
          <div className="alert">
            <AlertCircle size={18} />
            <span>{error}</span>
          </div>
        )}

        <div className="layout-grid">
          <section className="panel upload-panel">
            <div className="panel-heading">
              <FileSpreadsheet size={18} />
              <h2>Dataset Summary</h2>
            </div>
            {summary ? <DatasetSummary summary={summary} /> : <EmptyUpload />}
          </section>

          <section className="panel">
            <div className="panel-heading">
              <Lock size={18} />
              <h2>Sensitive Columns</h2>
            </div>
            {summary ? (
              <div className="column-list">
                {summary.profiles.map((profile) => (
                  <label className="check-row" key={profile.name}>
                    <input
                      type="checkbox"
                      checked={sensitiveColumns.includes(profile.name)}
                      onChange={() => toggleSensitive(profile.name)}
                    />
                    <span>{profile.name}</span>
                    {profile.pii_hint && <em>PII hint</em>}
                  </label>
                ))}
              </div>
            ) : (
              <p className="muted">Upload a dataset to review detected columns.</p>
            )}
          </section>

          <section className="panel">
            <div className="panel-heading">
              <FlaskConical size={18} />
              <h2>Generation Model</h2>
            </div>
            <div className="model-grid">
              {models.map((item) => (
                <label className={`model-option ${model === item.id ? "selected" : ""}`} key={item.id}>
                  <input type="radio" name="model" checked={model === item.id} onChange={() => setModel(item.id)} />
                  <span>{item.label}</span>
                  <small>{item.detail}</small>
                </label>
              ))}
            </div>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <Settings2 size={18} />
              <h2>Generation Settings</h2>
            </div>
            <div className="form-grid">
              <label>
                <span>Synthetic rows</span>
                <input type="number" min="1" max="250000" value={rows} onChange={(event) => setRows(event.target.value)} />
              </label>
              <label>
                <span>Random seed</span>
                <input type="number" value={seed} onChange={(event) => setSeed(event.target.value)} />
              </label>
            </div>
            <label className="check-row compact">
              <input type="checkbox" checked={preserveBalance} onChange={(event) => setPreserveBalance(event.target.checked)} />
              <span>Preserve class balance</span>
            </label>
            <label className="check-row compact">
              <input type="checkbox" checked={preserveMissing} onChange={(event) => setPreserveMissing(event.target.checked)} />
              <span>Preserve missing values</span>
            </label>
            <button className="primary-action" disabled={!summary || busy === "generate"} onClick={generate}>
              {busy === "generate" ? <Loader2 className="spin" size={18} /> : <Database size={18} />}
              <span>{busy === "generate" ? "Generating..." : "Generate Synthetic Dataset"}</span>
            </button>
          </section>
        </div>

        {suggestedSensitive.length > 0 && (
          <p className="hint">
            Suggested sensitive fields: {suggestedSensitive.join(", ")}
          </p>
        )}

        {result && <Results result={result} />}
      </section>
    </main>
  );
}

function EmptyUpload() {
  return (
    <div className="empty-state">
      <Upload size={28} />
      <p>Upload a CSV or Excel dataset up to your backend limit.</p>
      <span>Schema detection and validation run immediately after upload.</span>
    </div>
  );
}

function DatasetSummary({ summary }) {
  return (
    <>
      <div className="stat-grid">
        <Stat label="Rows" value={summary.rows.toLocaleString()} />
        <Stat label="Columns" value={summary.columns.toLocaleString()} />
        <Stat label="Missing" value={`${summary.missing_pct}%`} />
        <Stat label="Duplicates" value={`${summary.duplicate_pct}%`} />
      </div>
      <div className="type-list">
        {Object.entries(summary.column_types).map(([type, count]) => (
          <span key={type}>
            <Check size={14} />
            {type}: {count}
          </span>
        ))}
      </div>
      <PreviewTable rows={summary.preview} />
    </>
  );
}

function Stat({ label, value }) {
  return (
    <div className="stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function Results({ result }) {
  return (
    <section className="results">
      <div className="result-header">
        <div>
          <p className="eyebrow">Quality Report</p>
          <h2>{result.model_used}</h2>
          {!result.sdv_used && <span className="fallback-note">SDV not active; fallback synthesizer used.</span>}
        </div>
        <div className="download-row">
          {Object.entries(result.downloads).map(([kind, url]) => (
            <a href={`${API_BASE}${url}`} className="download-link" key={kind}>
              <Download size={16} />
              {kind === "report" ? "PDF report" : `${kind}.csv`}
            </a>
          ))}
        </div>
      </div>
      <div className="metric-grid">
        {result.metrics.map((metric) => (
          <div className={`metric ${metric.status}`} key={metric.label}>
            <span>{metric.label}</span>
            <strong>
              {metric.value}
              {metric.unit}
            </strong>
          </div>
        ))}
      </div>
      <PreviewTable rows={result.preview} />
    </section>
  );
}

function PreviewTable({ rows }) {
  if (!rows?.length) return null;
  const columns = Object.keys(rows[0]).slice(0, 8);
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column}>{column}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, 8).map((row, index) => (
            <tr key={`${index}-${columns[0]}`}>
              {columns.map((column) => (
                <td key={column}>{row[column] === null || row[column] === undefined ? "NULL" : String(row[column])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

