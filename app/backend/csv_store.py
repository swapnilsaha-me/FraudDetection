"""Persistent, paginated local CSV import store backed by SQLite.

The uploaded CSV is retained unchanged under backend/data/uploads, and all
rows are copied into a DB for fast browsing by stable *row number*.
Synthetic evaluation labels are stored only as CSV content, NEVER sent to the
scorer, and are hidden from the pre-prediction table and details UI.
"""
from __future__ import annotations

import csv
import json
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from config import (
    CSV_DIRECTORY, DATA_DIR, DATABASE_PATH, EVALUATION_COLUMNS,
    MAX_CSV_ROWS, PAGE_SIZE_MAX, UPLOADS_DIR,
)


@contextmanager
def connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db():
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS files (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                columns_json TEXT NOT NULL,
                source_type TEXT NOT NULL,
                stored_path TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS transactions (
                file_id TEXT NOT NULL,
                row_number INTEGER NOT NULL,
                transaction_id TEXT,
                person_id TEXT,
                timestamp TEXT,
                transaction_type TEXT,
                amount_usd TEXT,
                original_currency TEXT,
                receiving_currency TEXT,
                row_json TEXT NOT NULL,
                PRIMARY KEY(file_id, row_number),
                FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_trans_person ON transactions(file_id, person_id);
            CREATE INDEX IF NOT EXISTS idx_trans_id ON transactions(file_id, transaction_id);
        """)


def public_row(row: dict):
    return {key: value for key, value in row.items()
            if key.strip().lower() not in EVALUATION_COLUMNS}


def _file_info(row):
    obj = dict(row)
    obj["columns"] = [c for c in json.loads(obj.pop("columns_json"))
                      if c.lower() not in EVALUATION_COLUMNS]
    obj.pop("stored_path", None)
    return obj


def list_files():
    with connect() as db:
        rows = db.execute("SELECT * FROM files ORDER BY uploaded_at DESC").fetchall()
    return [_file_info(r) for r in rows]


def get_file(file_id):
    with connect() as db:
        r = db.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
    return _file_info(r) if r else None


def _safe_local_path(name):
    if not name or Path(name).name != name or not name.lower().endswith(".csv"):
        raise ValueError("Select a CSV from the configured local CSV directory")
    path = (CSV_DIRECTORY / name).resolve()
    if not path.is_relative_to(CSV_DIRECTORY) or not path.is_file():
        raise ValueError("CSV was not found in the configured local directory")
    return path


def available_local_files():
    if not CSV_DIRECTORY.is_dir():
        return []
    return [{"name": p.name, "size_bytes": p.stat().st_size}
            for p in sorted(CSV_DIRECTORY.glob("*.csv"))
            if p.is_file() and p.resolve().is_relative_to(CSV_DIRECTORY)]


def import_csv(path: Path, display_name: str, source_type: str):
    """Import a CSV from an already safely selected path; never modify input."""
    init_db()
    file_id = uuid.uuid4().hex
    stored = UPLOADS_DIR / f"{file_id}.csv"
    shutil.copyfile(path, stored)
    try:
        with stored.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames
            if not columns or not all(c and c.strip() for c in columns):
                raise ValueError("CSV must have a non-empty header")
            if len(set(columns)) != len(columns):
                raise ValueError("CSV contains duplicate column names")
            count = 0
            with connect() as db:
                db.execute("INSERT INTO files VALUES (?,?,?,?,?,?,?)", (
                    file_id, display_name, datetime.now(timezone.utc).isoformat(),
                    0, json.dumps(columns), source_type, str(stored),
                ))
                for count, row in enumerate(reader, start=1):
                    if count > MAX_CSV_ROWS:
                        raise ValueError(f"CSV limit is {MAX_CSV_ROWS:,} rows")
                    if None in row:
                        raise ValueError(f"Too many cells in CSV row {count}")
                    if all((v is None or v == "") for v in row.values()):
                        continue  # blank line is not a transaction
                    db.execute("""
                        INSERT INTO transactions
                          (file_id,row_number,transaction_id,person_id,timestamp,
                           transaction_type,amount_usd,original_currency,
                           receiving_currency,row_json)
                        VALUES (?,?,?,?,?,?,?,?,?,?)
                        """, (
                            file_id, count, row.get("transaction_id"), row.get("person_id"),
                            row.get("timestamp"), row.get("transaction_type"),
                            row.get("amount_usd"), row.get("original_currency"),
                            row.get("receiving_currency"), json.dumps(row, ensure_ascii=False),
                        ))
                if not count:
                    raise ValueError("CSV contains no transaction rows")
                saved = db.execute("SELECT COUNT(*) FROM transactions WHERE file_id=?", (file_id,)).fetchone()[0]
                if not saved:
                    raise ValueError("CSV contains no non-empty rows")
                db.execute("UPDATE files SET row_count=? WHERE id=?", (saved, file_id))
    except Exception:
        stored.unlink(missing_ok=True)
        raise
    return get_file(file_id)


def import_local_csv(name):
    path = _safe_local_path(name)
    return import_csv(path, name, "local")


def get_transaction(file_id, row_number):
    with connect() as db:
        row = db.execute("SELECT row_json FROM transactions WHERE file_id=? AND row_number=?",
                         (file_id, row_number)).fetchone()
    return json.loads(row["row_json"]) if row else None


def list_transactions(file_id, page=1, page_size=25, search=""):
    if not get_file(file_id):
        return None
    try:
        page = max(1, int(page))
        page_size = max(1, min(PAGE_SIZE_MAX, int(page_size)))
    except (ValueError, TypeError):
        raise ValueError("Invalid page or page_size")
    search = str(search or "").strip()[:120]
    where = "file_id=?"
    params = [file_id]
    if search:
        # Search only non-label transaction information.
        where += " AND (transaction_id LIKE ? OR person_id LIKE ? OR transaction_type LIKE ?)"
        wildcard = "%" + search + "%"
        params.extend((wildcard, wildcard, wildcard))
    with connect() as db:
        total = db.execute(f"SELECT COUNT(*) FROM transactions WHERE {where}", params).fetchone()[0]
        rows = db.execute(f"""
            SELECT row_number,row_json FROM transactions WHERE {where}
            ORDER BY row_number LIMIT ? OFFSET ?
        """, [*params, page_size, (page-1)*page_size]).fetchall()
    return {
        "total": total, "page": page, "page_size": page_size,
        "pages": (total + page_size - 1)//page_size,
        "rows": [{"row_number": r["row_number"], **public_row(json.loads(r["row_json"]))}
                 for r in rows],
    }
