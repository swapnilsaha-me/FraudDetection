// Original layout/components retained; CSV row selection replaces the
// supervised manual-entry/auto-generated transaction workflow.
import { useEffect, useState } from "react";
import { api } from "./api.js";
import PersonPanel from "./components/PersonPanel.jsx";
import TransactionForm from "./components/TransactionForm.jsx";
import HistoryTable from "./components/HistoryTable.jsx";
import ResultPanel from "./components/ResultPanel.jsx";
import ModelInfo from "./components/ModelInfo.jsx";

export default function App() {
  const [meta, setMeta] = useState(null);
  const [files, setFiles] = useState([]);
  const [localFiles, setLocalFiles] = useState([]);
  const [fileId, setFileId] = useState("");
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [table, setTable] = useState({ rows: [], total: 0, pages: 0, page: 1 });
  const [selected, setSelected] = useState(null);
  const [personData, setPersonData] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [loadingRows, setLoadingRows] = useState(false);
  const [error, setError] = useState("");
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem("theme") === "dark" ? "dark" : "light"; }
    catch { return "light"; }
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("theme", theme); } catch { /* unavailable */ }
  }, [theme]);

  async function refreshFiles() {
    const [uploaded, local] = await Promise.all([api.files(), api.localFiles()]);
    setFiles(uploaded);
    setLocalFiles(local);
  }

  useEffect(() => {
    Promise.all([api.meta(), api.files(), api.localFiles()])
      .then(([m, uploaded, local]) => {
        setMeta(m);
        setFiles(uploaded);
        setLocalFiles(local);
      })
      .catch((e) => setError(`Cannot reach Flask. Run python backend/app.py. (${e.message})`));
  }, []);

  useEffect(() => {
    if (!fileId) {
      setTable({ rows: [], total: 0, pages: 0, page: 1 });
      return;
    }
    let cancelled = false;
    setLoadingRows(true);
    api.transactions(fileId, { page, pageSize: 25, search })
      .then((t) => { if (!cancelled) setTable(t); })
      .catch((e) => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setLoadingRows(false); });
    return () => { cancelled = true; };
  }, [fileId, page, search]);

  function chooseFile(id) {
    setFileId(id);
    setPage(1);
    setSearch("");
    setSelected(null);
    setPersonData(null);
    setResult(null);
    setError("");
  }

  async function uploadedFile(file) {
    setBusy(true);
    setError("");
    try {
      const entry = await api.upload(file);
      await refreshFiles();
      chooseFile(entry.id);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function registeredFile(name) {
    setBusy(true);
    setError("");
    try {
      const entry = await api.registerLocal(name);
      await refreshFiles();
      chooseFile(entry.id);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function selectRow(row) {
    setSelected(row);
    setPersonData(null);
    setResult(null);
    setError("");
    if (row.person_id) {
      try { setPersonData(await api.person(row.person_id)); }
      catch (e) { setError(e.message); }
    }
  }

  async function checkTransaction(context) {
    if (!fileId || !selected) return;
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const r = await api.predict(fileId, selected.row_number, context);
      setResult(r.result);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  const selectedFile = files.find((f) => f.id === fileId);
  return (
    <>
      <header className="topbar">
        <h1>🛡️ Transaction Anomaly Detection</h1>
        <span className="subtitle">Hamerly K-Means · Historical joint-pattern matching · Unsupervised</span>
        <button type="button" className="theme-toggle"
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          aria-label="Toggle color theme">
          {theme === "dark" ? "☀️ Light" : "🌙 Night"}
        </button>
      </header>

      <section className="card file-card">
        <h2>1. Choose a CSV dataset</h2>
        <TransactionForm
          meta={meta} files={files} localFiles={localFiles} fileId={fileId}
          busy={busy} onSelectFile={chooseFile} onUpload={uploadedFile}
          onRegisterLocal={registeredFile}
        />
        {selectedFile && <p className="hint">Selected: <strong>{selectedFile.name}</strong> · {selectedFile.row_count.toLocaleString()} rows. Your CSV is never modified.</p>}
      </section>

      <main className="layout">
        <section className="card transaction-card">
          <h2>2. Select a transaction</h2>
          <label className="search-label">Search by transaction ID, person ID, or type
            <input value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }}
              disabled={!fileId} placeholder="Search uploaded CSV…" />
          </label>
          <p className="hint">{loadingRows ? "Loading transactions…" : `${table.total.toLocaleString()} matching rows`}</p>
          <HistoryTable rows={table.rows} highlightId={selected?.row_number}
            onSelect={selectRow} hasFile={Boolean(fileId)} />
          <div className="pager">
            <button disabled={!fileId || page <= 1 || loadingRows} onClick={() => setPage(Math.max(1, page-1))}>← Previous</button>
            <span className="muted">Page {page} of {Math.max(1, table.pages)}</span>
            <button disabled={!fileId || page >= table.pages || loadingRows} onClick={() => setPage(page+1)}>Next →</button>
          </div>
        </section>

        <section className="card result-card">
          <h2>3. Inspect and check anomaly</h2>
          <PersonPanel transaction={selected} personData={personData} />
          {selected && (
            <TransactionCheckForm key={`${fileId}-${selected.row_number}`}
              transaction={selected} busy={busy} onSubmit={checkTransaction} />
          )}
          {!selected && <p className="muted">Choose any row from the CSV table to examine it.</p>}
          {error && <div className="error" role="alert">{error}</div>}
          {result && <ResultPanel result={result} />}
        </section>
      </main>
      <ModelInfo />
    </>
  );
}

function TransactionCheckForm({ transaction, busy, onSubmit }) {
  const fx = String(transaction.transaction_type).toLowerCase() === "cross_currency_transfer";
  const missingPurpose = fx && !transaction.transaction_purpose;
  const missingMedium = fx && !(
    transaction.payment_medium || transaction.payment_provider_id || transaction.provider_id
  );
  const [purpose, setPurpose] = useState("");
  const [medium, setMedium] = useState("");
  return (
    <form onSubmit={(event) => {
      event.preventDefault();
      onSubmit({
        ...(missingPurpose && purpose.trim() ? { transaction_purpose: purpose.trim() } : {}),
        ...(missingMedium && medium.trim() ? { payment_medium: medium.trim() } : {}),
      });
    }}>
      <h3>Selected row</h3>
      <div className="small-grid">
        <div><span className="label">Transaction ID</span><span className="mono">{transaction.transaction_id || "—"}</span></div>
        <div><span className="label">Amount USD</span>{transaction.amount_usd ?? "—"}</div>
        <div><span className="label">Time</span>{String(transaction.timestamp || "—").replace("T", " ")}</div>
        <div><span className="label">Currency</span>{transaction.original_currency || "—"} → {transaction.receiving_currency || "—"}</div>
      </div>
      {(missingPurpose || missingMedium) && (
        <div className="context-box">
          <p className="hint"><strong>FX context missing in this CSV.</strong> You may supply documented transaction context, or leave blank to get UNSCORABLE. Values you enter are not inferred from anomaly labels.</p>
          {missingPurpose && <label>Transaction purpose (optional)
            <input value={purpose} onChange={(e) => setPurpose(e.target.value)} placeholder="e.g. family_remittance" maxLength={120} />
          </label>}
          {missingMedium && <label>Payment medium / provider (optional)
            <input value={medium} onChange={(e) => setMedium(e.target.value)} placeholder="Existing provider identifier" maxLength={120} />
          </label>}
        </div>
      )}
      <button className="primary full-button" type="submit" disabled={busy}>
        {busy ? "Checking…" : "Check Transaction for Anomaly"}
      </button>
      <p className="hint">Read-only inference · Activity policy: report-only · Synthetic evaluation labels are never provided to the detector.</p>
      <details><summary>All input transaction fields (labels hidden)</summary>
        <pre>{JSON.stringify(transaction, null, 2)}</pre>
      </details>
    </form>
  );
}
