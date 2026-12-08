import { useState } from "react";
import { currencyName, toLocalInput, typeGroup } from "../utils.js";

// Transaction types whose original and receiving currency must be the same.
const SAME_CURRENCY_GROUPS = ["bank_transfer", "zelle", "debit_card"];

// Keep the currencies consistent with the chosen transaction type:
//   bank_transfer, zelle, debit_card  same currency on both sides; changing
//                                     either currency changes the other one
//   cross_currency_transfer           two different currencies
// `changed` is the field the user just edited.
function applyCurrencyRules(form, meta, profile, changed) {
  const home = meta.home_currency;
  const group = typeGroup(form.transaction_type);
  if (SAME_CURRENCY_GROUPS.includes(group)) {
    const currency = changed === "receiving_currency" ? form.receiving_currency : form.original_currency;
    return { ...form, original_currency: currency, receiving_currency: currency };
  }
  if (group === "cross_currency_transfer" && form.original_currency === form.receiving_currency) {
    const other = form.original_currency === home
      ? profile?.foreign_currencies?.[0] ?? "EUR"
      : home;
    return { ...form, receiving_currency: other };
  }
  return form;
}

const randomPick = (list) => list[Math.floor(Math.random() * list.length)];

export default function TransactionForm({ meta, personId, nextId, profile, onSubmit, onError }) {
  const [form, setForm] = useState({
    timestamp: toLocalInput(new Date()),
    transaction_type: meta.transaction_types[0].value,
    amount_usd: "",
    original_currency: meta.home_currency,
    receiving_currency: meta.home_currency,
  });
  const [fieldErrors, setFieldErrors] = useState({});
  const [busy, setBusy] = useState(false);

  const group = typeGroup(form.transaction_type);
  const sameCurrency = SAME_CURRENCY_GROUPS.includes(group);

  // Exactly the JSON body sent to POST /api/predict.
  // No transaction_id: the backend assigns it when the transaction is saved.
  const payload = {
    person_id: personId,
    timestamp: form.timestamp,
    transaction_type: form.transaction_type,
    amount_usd: form.amount_usd === "" ? null : Number(form.amount_usd),
    original_currency: form.original_currency,
    receiving_currency: form.receiving_currency,
  };

  function update(field) {
    return (e) => {
      setFieldErrors((errs) => ({ ...errs, [field]: undefined }));
      if (field.endsWith("_currency")) {
        setFieldErrors((errs) => ({ ...errs, original_currency: undefined, receiving_currency: undefined }));
      }
      setForm((f) => applyCurrencyRules({ ...f, [field]: e.target.value }, meta, profile, field));
    };
  }

  function fill(values) {
    if (!profile) return onError("Select a person first.");
    onError("");
    setFieldErrors({});
    setForm((f) => applyCurrencyRules({ ...f, ...values }, meta, profile));
  }

  const at = (h, m) => {
    const d = new Date();
    d.setHours(h, m, 0, 0);
    return toLocalInput(d);
  };

  // A currency this person never uses and that is not widely traded.
  function strangeCurrency() {
    const avoid = new Set([meta.home_currency, ...meta.major_currencies, ...(profile?.foreign_currencies ?? [])]);
    return randomPick(meta.currencies.filter((c) => !avoid.has(c)));
  }

  function fillNormal() {
    const hour = Math.min(Math.max(new Date().getHours(), profile?.active_start_hour ?? 9),
                          profile?.active_end_hour ?? 20);
    fill({
      transaction_type: profile?.instruments[0],
      amount_usd: (profile?.avg_amount * (0.7 + Math.random() * 0.6)).toFixed(2),
      original_currency: meta.home_currency,
      receiving_currency: meta.home_currency,
      timestamp: at(hour, 15),
    });
  }

  function fillSuspiciousCard() {
    const unknownCards = meta.transaction_types
      .filter((t) => t.group === "credit_card" && !profile?.instruments.includes(t.value))
      .map((t) => t.value);
    fill({
      transaction_type: randomPick(unknownCards),
      amount_usd: (profile?.avg_amount * 12).toFixed(2),
      original_currency: meta.home_currency,
      receiving_currency: strangeCurrency(),
      timestamp: at(3, 12),
    });
  }

  function fillSuspiciousTransfer() {
    fill({
      transaction_type: "cross_currency_transfer",
      amount_usd: (profile?.avg_amount * 20).toFixed(2),
      original_currency: meta.home_currency,
      receiving_currency: strangeCurrency(),
      timestamp: at(2, 40),
    });
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!personId) return onError("Select a person first (panel 1).");
    setBusy(true);
    setFieldErrors({});
    try {
      await onSubmit(payload);
    } catch (err) {
      setFieldErrors(err.fields || {});
      onError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const err = (field) =>
    fieldErrors[field] ? <small className="field-error">{fieldErrors[field]}</small> : null;

  return (
    <form onSubmit={handleSubmit}>
      <div className="form-grid">
        <label>
          Transaction ID
          <input type="text" disabled value={nextId} className="mono" placeholder="Loading…"
                 title="Assigned by the system. It cannot be edited." />
        </label>

        <label>
          Person ID
          <input type="text" disabled value={personId} placeholder="Choose in panel 1"
                 className="mono" title="Set by the person you select in panel 1. It cannot be edited here." />
          {err("person_id")}
        </label>

        <label>
          Timestamp
          <input type="datetime-local" required value={form.timestamp} onChange={update("timestamp")} />
          {err("timestamp")}
        </label>

        <label>
          Amount (USD)
          <input type="number" min="0.01" step="0.01" placeholder="e.g. 45.99" required
                 value={form.amount_usd} onChange={update("amount_usd")} />
          {err("amount_usd")}
        </label>

        <label className="span-2">
          Transaction type
          <select required value={form.transaction_type} onChange={update("transaction_type")}>
            {Object.entries(meta.type_groups).map(([g, groupLabel]) => (
              <optgroup key={g} label={groupLabel}>
                {meta.transaction_types.filter((t) => t.group === g).map((t) => (
                  <option key={t.value} value={t.value}>{t.label}</option>
                ))}
              </optgroup>
            ))}
          </select>
          {err("transaction_type")}
        </label>

        <label>
          Original currency
          <CurrencySelect meta={meta} value={form.original_currency}
                          onChange={update("original_currency")} />
          {err("original_currency")}
        </label>

        <label>
          Receiving currency
          <CurrencySelect meta={meta} value={form.receiving_currency}
                          onChange={update("receiving_currency")} />
          {err("receiving_currency")}
        </label>
      </div>

      {sameCurrency && (
        <p className="hint">
          {meta.type_groups[group]} uses the same currency on both sides. Changing one currency
          changes the other.
        </p>
      )}
      {group === "cross_currency_transfer" && (
        <p className="hint">A foreign currency transfer converts between two different currencies.</p>
      )}

      <div className="buttons">
        <button type="submit" className="primary" disabled={busy}>
          {busy ? "Checking…" : "Check transaction"}
        </button>
        <button type="button" onClick={fillNormal}>Fill normal example</button>
        <button type="button" onClick={fillSuspiciousCard}>Suspicious card purchase</button>
        <button type="button" onClick={fillSuspiciousTransfer}>Suspicious transfer</button>
      </div>

      <details>
        <summary>JSON sent to the backend</summary>
        <pre>{JSON.stringify(payload, null, 2)}</pre>
      </details>
    </form>
  );
}

function CurrencySelect({ meta, value, onChange }) {
  const option = (c) => <option key={c} value={c}>{c} · {currencyName(c)}</option>;
  return (
    <select required value={value} onChange={onChange}>
      <optgroup label="Common">{meta.major_currencies.map(option)}</optgroup>
      <optgroup label="All currencies">{meta.currencies.map(option)}</optgroup>
    </select>
  );
}
