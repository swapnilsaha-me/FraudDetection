export default function HistoryTable({ rows, highlightId, onSelect, hasFile }) {
  return (
    <div className="table-wrap transaction-table">
      <table>
        <thead><tr>
          <th>Row</th><th>Timestamp</th><th>Transaction ID</th><th>Person ID</th>
          <th>Type</th><th>USD Amount</th><th>Currency</th><th>Action</th>
        </tr></thead>
        <tbody>
          {!rows?.length && <tr><td colSpan={8} className="muted">
            {hasFile ? "No matching transactions." : "Upload or select a CSV file first."}
          </td></tr>}
          {rows?.map((t) => (
            <tr key={t.row_number} className={t.row_number === highlightId ? "new-row" : ""}>
              <td>{t.row_number}</td>
              <td>{String(t.timestamp || "—").replace("T", " ")}</td>
              <td className="mono">{t.transaction_id || "—"}</td>
              <td className="mono">{t.person_id || "—"}</td>
              <td>{t.transaction_type || "—"}</td>
              <td>{t.amount_usd ?? "—"}</td>
              <td>{t.original_currency || "—"} → {t.receiving_currency || "—"}</td>
              <td><button type="button" onClick={() => onSelect(t)}
                className={t.row_number === highlightId ? "primary" : ""}>
                  {t.row_number === highlightId ? "Selected" : "Select"}
                </button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
