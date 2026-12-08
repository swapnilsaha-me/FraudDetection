export default function ResultPanel({ result }) {
  const { transaction, prediction, fraud_probability: p, threshold, reasons, features } = result;
  const isFraud = prediction === "fraud";
  const pct = (x) => (x * 100).toFixed(1) + "%";

  return (
    <div className="result">
      <div className={`verdict ${isFraud ? "bad" : "ok"}`}>
        {isFraud ? "⚠️ FRAUD" : "✅ LEGIT"}
        <span className="verdict-id mono">{transaction.transaction_id}</span>
      </div>

      <div className="prob">
        <div className="prob-label">
          Fraud probability: <strong>{pct(p)}</strong>{" "}
          <span className="muted">(marked fraud at ≥ {(threshold * 100).toFixed(0)}%)</span>
        </div>
        <div className="bar">
          <div className="bar-fill"
               style={{ width: pct(p), background: isFraud ? "var(--bad)" : "var(--ok)" }} />
          <div className="bar-mark" style={{ left: threshold * 100 + "%" }} />
        </div>
      </div>

      <h3>Why?</h3>
      <ul className="reasons">
        {reasons.map((r) => <li key={r}>{r}</li>)}
      </ul>

      <details>
        <summary>Features computed for the model</summary>
        <pre>{JSON.stringify(features, null, 2)}</pre>
      </details>
    </div>
  );
}
