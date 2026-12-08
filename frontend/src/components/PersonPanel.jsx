import { countryName, currencyName, money, pad2, typeLabel } from "../utils.js";
import HistoryTable from "./HistoryTable.jsx";

export default function PersonPanel({ meta, persons, personId, personData, highlightId, onSelect }) {
  const p = personData?.profile;

  return (
    <section className="card">
      <h2>1. Select a person</h2>
      <select value={personId} onChange={(e) => onSelect(e.target.value)}>
        <option value="">{persons.length ? "-- choose a person --" : "Loading persons…"}</option>
        {persons.map((x) => (
          <option key={x.person_id} value={x.person_id}>
            {x.person_id} · {x.name} ({countryName(x.country)})
          </option>
        ))}
      </select>

      {p && (
        <div className="profile">
          <div className="profile-grid">
            <Field label="Person ID"><span className="mono">{p.person_id}</span></Field>
            <Field label="Country">{countryName(p.country)}</Field>
            <Field label="Age">{p.age}</Field>
            <Field label="Average amount">
              {money(p.avg_amount)} ± {money(p.std_amount)}
            </Field>
            <Field label="Active hours">
              {pad2(p.active_start_hour)}:00 – {pad2(p.active_end_hour)}:59
            </Field>
            <Field label="Uses Zelle">{p.uses_zelle ? "Yes" : "No"}</Field>
            <Field label="History">
              {personData.stats.total_transactions} txns · {personData.stats.fraud_transactions} fraud
            </Field>
          </div>

          <span className="label">Cards on record</span>
          <div className="chips">
            {p.instruments.map((c) => (
              <span key={c} className="chip">{typeLabel(meta, c)}</span>
            ))}
          </div>

          <span className="label">Foreign currencies used</span>
          <div className="chips">
            {p.foreign_currencies.length === 0 && <span className="muted">None (USD only)</span>}
            {p.foreign_currencies.map((c) => (
              <span key={c} className="chip" title={currencyName(c)}>{c} · {currencyName(c)}</span>
            ))}
          </div>
        </div>
      )}

      <h3>Recent transactions</h3>
      <HistoryTable rows={personData?.recent_transactions} highlightId={highlightId} meta={meta} />
    </section>
  );
}

function Field({ label, children }) {
  return (
    <div>
      <span className="label">{label}</span>
      <span>{children}</span>
    </div>
  );
}
