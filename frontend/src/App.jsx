// Top-level component: holds the shared state and lays out the page.
//
//   App
//   ├── PersonPanel       pick a person (person_id), see profile
//   │   └── HistoryTable  recent transactions
//   ├── TransactionForm   enter the transaction fields, send them as JSON
//   ├── ResultPanel       fraud / legit verdict, probability, reasons
//   └── ModelInfo         model metrics + reset button

import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import PersonPanel from "./components/PersonPanel.jsx";
import TransactionForm from "./components/TransactionForm.jsx";
import ResultPanel from "./components/ResultPanel.jsx";
import ModelInfo from "./components/ModelInfo.jsx";

export default function App() {
  const [meta, setMeta] = useState(null);             // transaction types, currencies, threshold
  const [persons, setPersons] = useState([]);
  const [personId, setPersonId] = useState("");
  const [personData, setPersonData] = useState(null); // { profile, stats, recent_transactions }
  const [result, setResult] = useState(null);         // last prediction
  const [nextId, setNextId] = useState("");           // ID the system will give the next transaction
  const [highlightId, setHighlightId] = useState(null);
  const [error, setError] = useState("");
  const [theme, setTheme] = useState(
    () => document.documentElement.dataset.theme === "dark" ? "dark" : "light"
  );

  // Apply the theme to <html> and remember the choice.
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("theme", theme); } catch { /* storage unavailable */ }
  }, [theme]);

  // Load dropdown options and the person list once on start-up.
  useEffect(() => {
    Promise.all([api.meta(), api.persons(), api.nextTransactionId()])
      .then(([m, p, n]) => {
        setMeta(m);
        setPersons(p);
        setNextId(n.transaction_id);
      })
      .catch((e) =>
        setError(`Could not reach the backend. Is "python backend/app.py" running? (${e.message})`)
      );
  }, []);

  const loadPerson = useCallback(async (id) => {
    if (!id) {
      setPersonData(null);
      return;
    }
    setPersonData(await api.person(id));
  }, []);

  function selectPerson(id) {
    setPersonId(id);
    setResult(null);
    setHighlightId(null);
    setError("");
    loadPerson(id).catch((e) => setError(e.message));
  }

  // txn is the JSON body: the six input fields (the backend assigns transaction_id).
  async function checkTransaction(txn) {
    setError("");
    const r = await api.predict(txn);
    setResult(r);
    setNextId(r.next_transaction_id);
    setHighlightId(r.transaction.transaction_id);
    await loadPerson(personId); // refresh history so the new transaction appears
  }

  async function resetAppTransactions() {
    await api.reset();
    setNextId((await api.nextTransactionId()).transaction_id);
    setResult(null);
    setHighlightId(null);
    await loadPerson(personId);
  }

  return (
    <>
      <header className="topbar">
        <h1>🛡️ Transaction Fraud Detection</h1>
        <span className="subtitle">Card purchases · bank, Zelle & cross-currency transfers</span>
        <button
          type="button"
          className="theme-toggle"
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
        >
          {theme === "dark" ? "☀️ Light" : "🌙 Night"}
        </button>
      </header>

      <main className="layout">
        <PersonPanel
          meta={meta}
          persons={persons}
          personId={personId}
          personData={personData}
          highlightId={highlightId}
          onSelect={selectPerson}
        />

        <section className="card">
          <h2>2. Enter a transaction</h2>
          {meta && (
            <TransactionForm
              meta={meta}
              personId={personId}
              nextId={nextId}
              profile={personData?.profile}
              onSubmit={checkTransaction}
              onError={setError}
            />
          )}
          {error && <div className="error">{error}</div>}
          {result && <ResultPanel result={result} />}
        </section>
      </main>

      <ModelInfo onReset={resetAppTransactions} />
    </>
  );
}
