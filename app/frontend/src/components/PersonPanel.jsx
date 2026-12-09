// Reuses the original profile-panel component without relying on simulated
// RandomForest 'fraud' history or probability calculations.
export default function PersonPanel({ transaction, personData }) {
  const p = personData?.profile || {};
  return (
    <section>
      <h3>Customer context</h3>
      {!transaction && <p className="muted">Select a transaction to display its customer.</p>}
      {transaction && <div className="small-grid">
        <div><span className="label">Person ID</span><span className="mono">{transaction.person_id || "—"}</span></div>
        <div><span className="label">Hamerly cluster</span>{personData?.cluster_id ?? "Unknown"}</div>
        <div><span className="label">Customer ID</span><span className="mono">{transaction.customer_id || p.customer_id || "—"}</span></div>
        <div><span className="label">Country</span>{p.country || transaction.source_country || "—"}</div>
        <div><span className="label">Primary currency</span>{p.primary_currency || "—"}</div>
        <div><span className="label">Credit score (synthetic)</span>{p.credit_score_simulated || "—"}</div>
      </div>}
    </section>
  );
}
