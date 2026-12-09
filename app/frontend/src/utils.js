// Small formatting helpers shared by components.

export const money = (x) =>
  "$" + Number(x).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

// "online_gaming" -> "online gaming"
export const pretty = (s) => String(s).replace(/_/g, " ");

export const pad2 = (n) => String(n).padStart(2, "0");

// <input type="datetime-local"> wants "YYYY-MM-DDTHH:MM" in local time
export function toLocalInput(date) {
  const d = new Date(date);
  d.setMinutes(d.getMinutes() - d.getTimezoneOffset());
  return d.toISOString().slice(0, 16);
}

// "EUR" -> "Euro" (uses the browser's built-in currency names)
let currencyNames;
try {
  currencyNames = new Intl.DisplayNames(["en"], { type: "currency" });
} catch {
  currencyNames = null;
}
export const currencyName = (code) => currencyNames?.of(code) ?? code;

// "MX" -> "Mexico"
let regionNames;
try {
  regionNames = new Intl.DisplayNames(["en"], { type: "region" });
} catch {
  regionNames = null;
}
export const countryName = (code) => regionNames?.of(code) ?? code;

// "credit_card:chase" -> "Credit card purchase (Chase)"; falls back to the raw value.
export function typeLabel(meta, value) {
  return meta?.transaction_types.find((t) => t.value === value)?.label ?? pretty(value);
}

export const typeGroup = (value) => String(value).split(":")[0];
