"""Existing Flask API and React frontend; now a read-only CSV anomaly checker.

No synthetic data generation, no Random Forest training, no fraud-label input,
and no appending inference results to training/customer history.

Run from the repo root: python backend/app.py
API:
 GET  /api/meta
 GET  /api/model
 GET  /api/files                 imported CSV files
 GET  /api/files/local           CSV choices in FRAUD_CSV_DIRECTORY
 POST /api/files/upload         multipart field: file
 POST /api/files/register       {"filename": "all_transactions_100k.csv"}
 GET  /api/files/<file_id>/transactions?page=1&page_size=25&search=...
 GET  /api/files/<file_id>/transactions/<row_number>
 GET  /api/persons/<person_id>  optional profile and existing Hamerly cluster
 POST /api/predict              {"file_id": "...", "row_number": 1,
                                 "context": {"transaction_purpose": "...",
                                             "payment_medium": "..."}}
"""
from __future__ import annotations

import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from anomaly_service import get_customer_profiles, service
from config import (
    ACTIVITY_POLICY, CSV_DIRECTORY, DATA_DIR, FRONTEND_DIST, HOST, FRAUD_PROJECT_DIR, DETECTOR_PATH,
    MAX_UPLOAD_MB, PORT, UPLOADS_DIR,
)
from csv_store import (
    available_local_files, get_file, get_transaction, import_csv, import_local_csv,
    init_db, list_files, list_transactions, public_row,
)

app = Flask(__name__, static_folder=str(FRONTEND_DIST), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
init_db()


def error(message, code=400):
    return jsonify({"error": str(message)}), code


@app.errorhandler(RequestEntityTooLarge)
def too_large(exc):
    return error(f"Maximum CSV upload is {MAX_UPLOAD_MB} MB", 413)


@app.get("/api/meta")
def meta():
    return jsonify({
        "app": "Transaction Anomaly Detection",
        "model": "Hamerly K-Means + fixed historical joint patterns",
        "activity_policy": ACTIVITY_POLICY,
        "csv_directory": str(CSV_DIRECTORY),
        "upload_limit_mb": MAX_UPLOAD_MB,
        "prediction_states": ["FLAGGED", "NOT_FLAGGED", "UNSCORABLE"],
        "requires": ["transaction_id", "person_id", "timestamp", "transaction_type",
                     "amount_usd", "original_currency"],
        "fx_requires": ["receiving_currency", "transaction_purpose",
                        "payment_medium or payment_provider_id"],
    })


@app.get("/api/model")
def model_info():
    try:
        return jsonify(service.info())
    except (FileNotFoundError, ValueError, ImportError, OSError) as exc:
        return jsonify({"ready": False, "model": "Hamerly K-Means + frozen V4 patterns",
                        "error": str(exc), "activity_policy": ACTIVITY_POLICY})


@app.get("/api/files")
def files():
    return jsonify(list_files())


@app.get("/api/files/local")
def local_files():
    return jsonify(available_local_files())


@app.post("/api/files/register")
def register_file():
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("filename"), str):
        return error("Provide {filename: <one of the configured local CSV names>}")
    try:
        return jsonify(import_local_csv(body["filename"])), 201
    except (ValueError, UnicodeError, OSError) as exc:
        return error(exc)


@app.post("/api/files/upload")
def upload_file():
    part = request.files.get("file")
    if part is None or not part.filename or not part.filename.lower().endswith(".csv"):
        return error("Upload a .csv file using the form field 'file'")
    display = secure_filename(Path(part.filename).name)
    if not display:
        return error("Invalid CSV filename")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = UPLOADS_DIR / f".incoming_{uuid.uuid4().hex}.csv"
    try:
        part.save(temporary)
        return jsonify(import_csv(temporary, display, "upload")), 201
    except (ValueError, UnicodeError, OSError) as exc:
        return error(exc)
    finally:
        temporary.unlink(missing_ok=True)


@app.get("/api/files/<file_id>/transactions")
def transactions(file_id):
    try:
        result = list_transactions(file_id, request.args.get("page", 1),
                                   request.args.get("page_size", 25),
                                   request.args.get("search", ""))
    except ValueError as exc:
        return error(exc)
    if result is None:
        return error("CSV file not found", 404)
    return jsonify(result)


@app.get("/api/files/<file_id>/transactions/<int:row_number>")
def transaction(file_id, row_number):
    if not get_file(file_id):
        return error("CSV file not found", 404)
    row = get_transaction(file_id, row_number)
    if row is None:
        return error("Transaction row not found", 404)
    return jsonify({"file_id": file_id, "row_number": row_number,
                    "transaction": public_row(row)})


@app.get("/api/persons/<person_id>")
def person(person_id):
    profile = get_customer_profiles().get(person_id, {})
    try:
        cid = service.person_cluster(person_id)
    except (FileNotFoundError, ValueError, ImportError, OSError):
        cid = None
    return jsonify({"person_id": person_id, "profile": profile, "cluster_id": cid})


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return error("Provide JSON with file_id and row_number")
    file_id = payload.get("file_id")
    row_number = payload.get("row_number")
    if not isinstance(file_id, str) or not isinstance(row_number, int) or isinstance(row_number, bool) or row_number <= 0:
        return error("file_id (string) and row_number (positive integer) are required")
    if not get_file(file_id):
        return error("CSV file not found", 404)
    row = get_transaction(file_id, row_number)
    if row is None:
        return error("Transaction row not found", 404)
    context = payload.get("context") or {}
    if not isinstance(context, dict):
        return error("context must be an object")
    for field in context:
        if field not in {"transaction_purpose", "payment_medium"}:
            return error(f"Only transaction_purpose/payment_medium can be supplied; unsupported field: {field}")
    try:
        outcome = service.predict(row, context)
    except (FileNotFoundError, ValueError, ImportError, OSError) as exc:
        # Trained-artifact mismatches should stop scoring, not silently pass.
        return error(f"Frozen detector unavailable: {exc}", 503)
    return jsonify({"file_id": file_id, "row_number": row_number,
                    "transaction": public_row(row), "result": outcome})


@app.post("/api/reset")
def old_reset():
    # Keep the old endpoint name but never silently delete uploaded CSV data.
    return error("Old Random Forest reset is disabled. Uploaded CSVs are retained unchanged.", 410)


@app.get("/")
def root():
    if FRONTEND_DIST.joinpath("index.html").is_file():
        return send_from_directory(FRONTEND_DIST, "index.html")
    return error("React build not found. Run 'cd frontend && npm install && npm run build', "
                 "or use the Vite dev server at http://127.0.0.1:5173", 404)


@app.get("/<path:path>")
def frontend(path):
    if path.startswith("api/"):
        return error("Unknown API endpoint", 404)
    # Flask handles /api/* before this fallback. Never serve arbitrary files.
    target = (FRONTEND_DIST / path).resolve()
    if target.is_file() and target.is_relative_to(FRONTEND_DIST.resolve()):
        return send_from_directory(FRONTEND_DIST, path)
    if FRONTEND_DIST.joinpath("index.html").is_file():
        return send_from_directory(FRONTEND_DIST, "index.html")
    return error("Frontend build not found", 404)


if __name__ == "__main__":
    print(f"\nFraud Detection app at http://{HOST}:{PORT}")
    print(f"Research project: {FRAUD_PROJECT_DIR}")
    print(f"Shared V4 detector: {DETECTOR_PATH}")
    app.run(host=HOST, port=PORT, debug=False)
