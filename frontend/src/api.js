// All calls to the Flask backend live here.
// Paths are relative ("/api/..."): in development Vite proxies them to Flask,
// in production Flask serves both the page and the API from the same port.

async function request(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    const err = new Error(data.error || `Request failed (${res.status})`);
    err.fields = data.fields || {}; // per-field validation messages from /api/predict
    throw err;
  }
  return data;
}

export const api = {
  meta: () => request("/api/meta"),
  persons: () => request("/api/persons"),
  person: (personId) => request(`/api/persons/${encodeURIComponent(personId)}`),
  model: () => request("/api/model"),
  nextTransactionId: () => request("/api/next-transaction-id"),
  // txn = { person_id, timestamp, transaction_type,
  //         amount_usd, original_currency, receiving_currency }
  // The response's transaction.transaction_id is the ID the backend assigned.
  predict: (txn) => request("/api/predict", { method: "POST", body: JSON.stringify(txn) }),
  reset: () => request("/api/reset", { method: "POST" }),
};
