const reasonLabels = {
  ESTABLISHED_CLUSTER_PATTERN_MATCH: "Historical joint pattern and USD amount match",
  AMOUNT_OUTSIDE_MATCHED_PATTERN: "USD amount is outside the matched historical range",
  NO_JOINT_PATTERN_IN_ASSIGNED_CLUSTER: "No matching pattern within the customer's cluster",
  PATTERN_NOT_ESTABLISHED: "Matching pattern lacks enough historical examples",
  MISSING_REQUIRED_TRANSACTION_CONTEXT: "The transaction lacks required attributes",
  UNKNOWN_CUSTOMER_NO_CLUSTER: "Customer has no cluster assignment",
  INVALID_TRANSACTION_OR_TIME_WINDOW: "Invalid input or transaction falls outside the post-training window",
};

export default function ResultPanel({ result }) {
  const status = result.match_status;
  const isFlagged = status === "FLAGGED";
  const good = status === "NOT_FLAGGED";
  const css = isFlagged ? "bad" : good ? "ok" : "unknown";
  return (
    <div className="result" aria-live="polite">
      <div className={`verdict ${css}`}>
        <span>{isFlagged ? "⚠️ FLAGGED" : good ? "✅ NOT FLAGGED" : "ℹ️ UNSCORABLE"}</span>
        <span className="verdict-id mono">{result.transaction_id || "No ID"}</span>
      </div>
      <p className="result-explanation">{reasonLabels[result.reason] || result.reason}</p>
      <p className="muted">{result.detail}</p>
      <div className="small-grid">
        <div><span className="label">Assigned cluster</span>{result.cluster_id ?? "Not assigned"}</div>
        <div><span className="label">Pattern found</span>{result.pattern_found === null ? "Unknown" : result.pattern_found ? "Yes" : "No"}</div>
        <div><span className="label">Historical pattern transactions</span>{result.pattern_transaction_count ?? "—"}</div>
        <div><span className="label">Historical pattern customers</span>{result.pattern_customer_count ?? "—"}</div>
        <div><span className="label">Historical lower USD</span>{result.pattern_amount_lower_usd ?? "—"}</div>
        <div><span className="label">Historical upper USD</span>{result.pattern_amount_upper_usd ?? "—"}</div>
      </div>
      {Object.keys(result.supplied_context || {}).length > 0 &&
        <p className="hint">Manual context supplied for this check: {Object.keys(result.supplied_context).join(", ")}.</p>}
      <p className="hint"><strong>Interpretation:</strong> a statistical anomaly signal, not a confirmed fraud decision. No fraud probability is produced.</p>
      <details><summary>Technical output</summary><pre>{JSON.stringify(result, null, 2)}</pre></details>
    </div>
  );
}
