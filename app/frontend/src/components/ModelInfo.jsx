import { useEffect, useState } from "react";
import { api } from "../api.js";

export default function ModelInfo() {
  const [m, setM] = useState(null);
  const [error, setError] = useState("");
  async function refresh() {
    try { setM(await api.model()); setError(""); }
    catch (e) { setError(e.message); }
  }
  useEffect(() => { refresh(); }, []);
  return (
    <footer className="card model-info">
      <div className="footer-heading"><h2>Frozen unsupervised model</h2>
        <button type="button" onClick={refresh}>Refresh status</button></div>
      {error && <div className="error">{error}</div>}
      {!m && !error && <p className="muted">Checking trained model artifacts…</p>}
      {m && !m.ready && <div className="error">Model artifacts not ready: {m.error}</div>}
      {m?.ready && <>
        <p className="muted">{m.model}. One customer = one frozen Hamerly cluster.
          This app does not fit or modify the historical model.</p>
        <div className="metrics">
          <Metric value={m.assigned_customers.toLocaleString()} label="Assigned customers" />
          <Metric value={m.clusters} label="Clusters" />
          <Metric value={m.catalog_patterns.toLocaleString()} label="Historical joint patterns" />
          <Metric value={m.activity_policy} label="Activity policy" />
        </div>
        <p className="hint">Catalog method: <span className="mono">{m.catalog_method || "—"}</span></p>
      </>}
      <p className="hint">Synthetic evaluation labels are excluded from inference and not displayed before scoring. CSVs are not modified.</p>
    </footer>
  );
}
function Metric({ value, label }) {
  return <div><strong>{value}</strong>{label}</div>;
}
