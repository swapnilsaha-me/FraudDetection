"""
Flask web server: serves the frontend and a small JSON API.

Run:  python backend/app.py      then open http://127.0.0.1:5050

The page itself is the React app in frontend/. Flask serves its production
build (frontend/dist, created with `npm run build`). During development you
can instead run `npm run dev` in frontend/ and open http://localhost:5173.

On first start it automatically generates the dataset and trains the model
if they are missing (or were created with an older schema).

Transaction IDs are always assigned here, never by the client: every saved
transaction gets the next number in one sequence shared with the dataset
(TXN-00000001, TXN-00000002, ...).

API
  GET  /api/meta                    transaction types, currencies, threshold, required fields
  GET  /api/persons                 list of persons (id, name)
  GET  /api/next-transaction-id     the ID the next saved transaction will get
  GET  /api/persons/<person_id>     profile + 15 most recent transactions
  POST /api/predict                 score a transaction (and save it to history)
  POST /api/reset                   delete all transactions entered through the app
  GET  /api/model                   model evaluation metrics
"""
import csv
import json
import re
import threading
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from config import (
    APP_TRANSACTIONS_CSV,
    BANKS,
    CURRENCIES,
    FRAUD_THRESHOLD,
    FRONTEND_DIST,
    HOME_CURRENCY,
    HOST,
    INPUT_FIELDS,
    MAJOR_CURRENCIES,
    METRICS_PATH,
    MODEL_PATH,
    PERSON_ID_PATTERN,
    PERSONS_CSV,
    PORT,
    SAME_CURRENCY_GROUPS,
    TRANSACTION_FIELDS,
    TRANSACTION_ID_PATTERN,
    TRANSACTION_TYPES,
    TRANSACTIONS_CSV,
    TYPE_GROUPS,
    format_transaction_id,
    type_group,
    type_label,
)
from features import FEATURE_COLUMNS, build_features, explain, split_list

app = Flask(__name__, static_folder=str(FRONTEND_DIST), static_url_path="")

TXN_FIELDS = TRANSACTION_FIELDS + ["is_fraud", "fraud_probability", "source"]

# In-memory state, filled by load_state()
PERSONS = {}          # person_id -> profile dict
HISTORY = {}          # person_id -> list of transaction dicts (oldest -> newest)
NEXT_ID_NUMBER = 1    # number of the next transaction ID to hand out
ID_LOCK = threading.Lock()  # two simultaneous requests must never get the same ID
MODEL = None


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
def csv_columns(path):
    return list(pd.read_csv(path, nrows=0).columns) if path.exists() else []


def matches(path, column, pattern):
    """True if every value of `column` in the CSV matches `pattern`."""
    values = pd.read_csv(path, usecols=[column], dtype=str)[column]
    return bool(values.str.match(pattern).all())


def ensure_data_and_model():
    if (not PERSONS_CSV.exists()
            or "country" not in csv_columns(PERSONS_CSV)
            or not matches(PERSONS_CSV, "person_id", PERSON_ID_PATTERN)
            or csv_columns(TRANSACTIONS_CSV) != TRANSACTION_FIELDS + ["is_fraud"]
            or not matches(TRANSACTIONS_CSV, "transaction_id", TRANSACTION_ID_PATTERN)):
        print("No dataset (or an old-format dataset) found - generating one...")
        from generate_data import generate
        generate()
        MODEL_PATH.unlink(missing_ok=True)

    ensure_app_transactions()
    ensure_model()


def backup_path(label):
    """A new, uniquely named backup file next to app_transactions.csv (never overwrites one)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return APP_TRANSACTIONS_CSV.with_name(f"app_transactions.{label}-{stamp}.csv")


def ensure_app_transactions():
    """Bring transactions saved by the app in line with the current dataset and ID formats."""
    if not APP_TRANSACTIONS_CSV.exists():
        return
    if csv_columns(APP_TRANSACTIONS_CSV) != TXN_FIELDS:
        backup = backup_path("old")
        APP_TRANSACTIONS_CSV.rename(backup)
        print(f"App transactions used an old format - moved to {backup.name}")
        return

    app_txns = pd.read_csv(APP_TRANSACTIONS_CSV, dtype={"transaction_id": str, "person_id": str})
    changed = False

    # 1. Person IDs: old-style "P004" means the 4th person of persons.csv.
    person_ids = pd.read_csv(PERSONS_CSV, usecols=["person_id"], dtype=str)["person_id"].tolist()
    known = set(person_ids)

    def new_person_id(pid):
        m = re.fullmatch(r"P(\d+)", pid)
        if pid not in known and m and 1 <= int(m.group(1)) <= len(person_ids):
            return person_ids[int(m.group(1)) - 1]
        return pid

    mapped = app_txns["person_id"].map(new_person_id)
    if not mapped.equals(app_txns["person_id"]):
        print(f"Mapped {int((mapped != app_txns['person_id']).sum())} app transaction(s) to the new person IDs.")
        app_txns["person_id"] = mapped
        changed = True
    unknown = ~app_txns["person_id"].isin(known)
    if unknown.any():
        backup = backup_path("unknown-persons")
        app_txns[unknown].to_csv(backup, index=False)
        app_txns = app_txns[~unknown]
        print(f"{int(unknown.sum())} app transaction(s) belong to unknown persons - moved to {backup.name}")
        changed = True

    # 2. Transaction IDs: must be in the current format and come after the dataset's IDs.
    dataset_ids = pd.read_csv(TRANSACTIONS_CSV, usecols=["transaction_id"], dtype=str)["transaction_id"]
    dataset_max = int(dataset_ids.str.extract(r"(\d+)$")[0].astype(int).max())
    numbers = app_txns["transaction_id"].str.extract(r"(\d+)$")[0].astype(float)
    if (not app_txns["transaction_id"].str.match(TRANSACTION_ID_PATTERN).all()
            or (numbers <= dataset_max).any() or app_txns["transaction_id"].duplicated().any()):
        app_txns["transaction_id"] = [format_transaction_id(dataset_max + 1 + i) for i in range(len(app_txns))]
        print(f"Renumbered {len(app_txns)} app transaction(s) to follow the dataset's transaction IDs.")
        changed = True

    if changed:
        app_txns.to_csv(APP_TRANSACTIONS_CSV, index=False)


def ensure_model():
    if not MODEL_PATH.exists() or joblib.load(MODEL_PATH).get("features") != FEATURE_COLUMNS:
        print("No up-to-date model found - training one...")
        from train_model import train
        train()


def load_state():
    global MODEL, NEXT_ID_NUMBER
    PERSONS.clear()
    HISTORY.clear()

    for p in pd.read_csv(PERSONS_CSV, keep_default_na=False).to_dict("records"):
        PERSONS[p["person_id"]] = p
        HISTORY[p["person_id"]] = []

    frames = [pd.read_csv(TRANSACTIONS_CSV).assign(source="dataset", fraud_probability=None)]
    if APP_TRANSACTIONS_CSV.exists():
        frames.append(pd.read_csv(APP_TRANSACTIONS_CSV))
    txns = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    txns = txns.astype(object).where(txns.notna(), None)

    # Continue the ID sequence after the highest ID already used.
    numbers = txns["transaction_id"].astype(str).str.extract(r"(\d+)$")[0].dropna().astype(int)
    NEXT_ID_NUMBER = int(numbers.max()) + 1 if len(numbers) else 1

    for t in txns.to_dict("records"):
        if t["person_id"] in HISTORY:
            HISTORY[t["person_id"]].append(t)

    bundle = joblib.load(MODEL_PATH)
    if bundle["features"] != FEATURE_COLUMNS:
        raise RuntimeError("Model was trained with different features. Run: python backend/train_model.py")
    MODEL = bundle["model"]


def save_app_transaction(txn):
    new_file = not APP_TRANSACTIONS_CSV.exists()
    with open(APP_TRANSACTIONS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TXN_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: txn.get(k) for k in TXN_FIELDS})


def public_profile(p):
    return {
        **p,
        "instruments": split_list(p["instruments"]),
        "foreign_currencies": split_list(p["foreign_currencies"]),
        "uses_zelle": bool(int(p["uses_zelle"])),
    }


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def validate_transaction(data):
    """
    Check the six required input fields. Returns (txn, errors) where errors maps
    field name -> message. txn is only meaningful when errors is empty.
    The transaction_id is not an input: the system assigns it when saving.
    """
    errors = {}
    if "transaction_id" in data:
        errors["transaction_id"] = "Transaction IDs are assigned by the system. Do not send one."
    for field in INPUT_FIELDS:
        value = data.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors[field] = "This field is required."
    clean = lambda f: str(data.get(f) or "").strip()

    pid = clean("person_id")
    if "person_id" not in errors and pid not in PERSONS:
        errors["person_id"] = f"Unknown person '{pid}'."

    ts = None
    if "timestamp" not in errors:
        try:
            ts = datetime.fromisoformat(clean("timestamp"))
        except ValueError:
            errors["timestamp"] = "Use ISO format, e.g. 2026-11-28T14:30."

    ttype = clean("transaction_type")
    if "transaction_type" not in errors and ttype not in TRANSACTION_TYPES:
        errors["transaction_type"] = f"Unknown transaction type '{ttype}'."

    amount = None
    if "amount_usd" not in errors:
        try:
            amount = float(data.get("amount_usd"))
            if not (0 < amount < 1e9):
                raise ValueError
        except (TypeError, ValueError):
            errors["amount_usd"] = "Must be a positive number."

    orig, recv = clean("original_currency").upper(), clean("receiving_currency").upper()
    for field, code in (("original_currency", orig), ("receiving_currency", recv)):
        if field not in errors and code not in CURRENCIES:
            errors[field] = f"'{code}' is not an ISO 4217 currency code."

    # Currency rules that follow from the transaction type.
    if not errors:
        group = type_group(ttype)
        if group in SAME_CURRENCY_GROUPS and orig != recv:
            name = TYPE_GROUPS[group] if group == "zelle" else TYPE_GROUPS[group].lower()
            errors["receiving_currency"] = f"A {name} must use the same original and receiving currency."
        elif group == "cross_currency_transfer" and orig == recv:
            errors["receiving_currency"] = "A foreign currency transfer needs two different currencies."

    txn = {
        "transaction_id": None,  # assigned in predict() when the transaction is saved
        "person_id": pid,
        "timestamp": ts.isoformat(timespec="minutes") if ts else None,
        "transaction_type": ttype,
        "amount_usd": round(amount, 2) if amount else None,
        "original_currency": orig,
        "receiving_currency": recv,
    }
    return txn, errors


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    if not (FRONTEND_DIST / "index.html").exists():
        return (
            "<h2>Frontend not built yet</h2>"
            "<p>Run <code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>, then refresh.</p>"
            "<p>Or for development: <code>cd frontend &amp;&amp; npm run dev</code> and open "
            "<a href='http://localhost:5173'>http://localhost:5173</a>.</p>"
        ), 200
    return send_from_directory(FRONTEND_DIST, "index.html")


@app.get("/api/meta")
def meta():
    return jsonify({
        "input_fields": INPUT_FIELDS,
        "transaction_id_format": format_transaction_id(1),
        "transaction_types": [
            {"value": t, "group": type_group(t), "label": type_label(t)} for t in TRANSACTION_TYPES
        ],
        "type_groups": TYPE_GROUPS,
        "banks": BANKS,
        "currencies": CURRENCIES,
        "major_currencies": sorted(MAJOR_CURRENCIES),
        "home_currency": HOME_CURRENCY,
        "threshold": FRAUD_THRESHOLD,
    })


@app.get("/api/next-transaction-id")
def next_transaction_id():
    """The ID the next saved transaction will receive (shown, read-only, in the form)."""
    return jsonify({"transaction_id": format_transaction_id(NEXT_ID_NUMBER)})


@app.get("/api/persons")
def list_persons():
    return jsonify([
        {"person_id": p["person_id"], "name": p["name"], "country": p["country"]} for p in PERSONS.values()
    ])


@app.get("/api/persons/<person_id>")
def get_person(person_id):
    person = PERSONS.get(person_id)
    if person is None:
        return jsonify({"error": f"Unknown person {person_id}"}), 404
    history = HISTORY[person_id]
    return jsonify({
        "profile": public_profile(person),
        "stats": {
            "total_transactions": len(history),
            "fraud_transactions": sum(int(t["is_fraud"] or 0) for t in history),
        },
        "recent_transactions": list(reversed(history[-15:])),
    })


@app.post("/api/predict")
def predict():
    global NEXT_ID_NUMBER
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send the transaction as a JSON object."}), 400

    txn, errors = validate_transaction(data)
    if errors:
        first = next(iter(errors.items()))
        return jsonify({"error": f"{first[0]}: {first[1]}", "fields": errors}), 400

    save = data.get("save", True)

    # ---- run the model ----
    person = PERSONS[txn["person_id"]]
    history = HISTORY[txn["person_id"]]
    features = build_features(person, txn, history)
    X = pd.DataFrame([features])[FEATURE_COLUMNS]
    probability = float(MODEL.predict_proba(X)[0, 1])
    is_fraud = probability >= FRAUD_THRESHOLD

    # ---- save to history so later transactions see it (velocity features) ----
    txn.update({
        "is_fraud": int(is_fraud),
        "fraud_probability": round(probability, 4),
        "source": "app",
    })
    if save:
        with ID_LOCK:
            txn["transaction_id"] = format_transaction_id(NEXT_ID_NUMBER)
            NEXT_ID_NUMBER += 1
            history.append(txn)
            history.sort(key=lambda t: t["timestamp"])
            save_app_transaction(txn)

    return jsonify({
        "transaction": txn,
        "next_transaction_id": format_transaction_id(NEXT_ID_NUMBER),
        "prediction": "fraud" if is_fraud else "legit",
        "is_fraud": bool(is_fraud),
        "fraud_probability": round(probability, 4),
        "threshold": FRAUD_THRESHOLD,
        "reasons": explain(person, txn, features),
        "features": features,
    })


@app.post("/api/reset")
def reset():
    if APP_TRANSACTIONS_CSV.exists():
        APP_TRANSACTIONS_CSV.unlink()
    load_state()
    return jsonify({"ok": True})


@app.get("/api/model")
def model_info():
    if not METRICS_PATH.exists():
        return jsonify({"error": "No metrics found. Train the model first."}), 404
    return jsonify(json.loads(METRICS_PATH.read_text()))


if __name__ == "__main__":
    ensure_data_and_model()
    load_state()
    print(f"\nFraud Detection app running at  http://{HOST}:{PORT}\n")
    app.run(host=HOST, port=PORT, debug=True, use_reloader=False)
