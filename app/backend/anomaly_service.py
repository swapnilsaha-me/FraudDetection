"""Read-only adapter for the actual frozen V4 Script 09 scorer.

NO separate supervised classifier, no inferred cluster memberships, no fitting,
and no ground-truth inputs. Single-transaction report-only scoring is a
joint-pattern/amount check; it does not assert complete-stream activity counts.
"""
from __future__ import annotations

import importlib.util
import json
import threading
from functools import lru_cache

import pandas as pd

from config import (
    ACTIVITY_POLICY, ASSIGNMENTS_CSV, CATALOG_DIR, DETECTOR_PATH, PROFILES_CSV,
)

INPUT_COLUMNS = (
    "transaction_id", "person_id", "timestamp", "transaction_type",
    "amount_usd", "original_currency", "receiving_currency",
    "transaction_purpose", "payment_medium", "payment_provider_id", "provider_id",
)
REQUIRED_COLUMNS = (
    "transaction_id", "person_id", "timestamp", "transaction_type",
    "amount_usd", "original_currency",
)


@lru_cache(maxsize=1)
def _scorer():
    if not DETECTOR_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen scorer: {DETECTOR_PATH}")
    spec = importlib.util.spec_from_file_location("v4_frozen_transaction_scorer", DETECTOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _as_text(value):
    if value is None or isinstance(value, (list, dict, tuple, set)):
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _float_or_none(value):
    try:
        return float(value) if pd.notna(value) else None
    except (TypeError, ValueError):
        return None


class FrozenAnomalyService:
    def __init__(self):
        self._lock = threading.RLock()
        self._loaded = False
        self._assignments = None
        self._patterns = None
        self._limits = None
        self._metadata = None
        self._cluster_by_person = {}

    def load(self):
        with self._lock:
            if self._loaded:
                return
            scorer = _scorer()
            required_files = {
                "cluster assignments": ASSIGNMENTS_CSV,
                "catalog metadata": CATALOG_DIR / "pattern_catalog_metadata.json",
                "joint patterns": CATALOG_DIR / "cluster_transaction_patterns.parquet",
                "period limits": CATALOG_DIR / "cluster_period_limits.parquet",
            }
            absent = [f"{name}: {path}" for name, path in required_files.items() if not path.is_file()]
            if absent:
                raise FileNotFoundError("Required trained artifact(s) missing: " + "; ".join(absent))
            meta = json.loads(required_files["catalog metadata"].read_text(encoding="utf-8"))
            expected = meta.get("assignments_sha256")
            if not expected or scorer.sha256(ASSIGNMENTS_CSV) != expected:
                raise ValueError("Assignment SHA256 does not match catalog metadata. "
                                 "Use assignments and catalog from the SAME completed training run.")
            assignments = scorer.read_table(ASSIGNMENTS_CSV)
            if not {"person_id", "cluster_id"}.issubset(assignments):
                raise ValueError("Cluster assignment CSV requires person_id and cluster_id")
            if assignments.person_id.astype(str).duplicated().any():
                raise ValueError("Repeated person_id in Hamerly assignments")
            patterns = scorer.read_table(required_files["joint patterns"])
            limits = scorer.read_table(required_files["period limits"])
            scorer.prepare_catalog(patterns, limits, meta)  # Validate once at startup.
            self._assignments = assignments
            self._patterns = patterns
            self._limits = limits
            self._metadata = meta
            self._cluster_by_person = dict(zip(assignments.person_id.astype(str),
                                               assignments.cluster_id.astype(int)))
            self._loaded = True

    def info(self):
        self.load()
        return {
            "ready": True,
            "model": "Hamerly K-Means + frozen cluster transaction patterns (V4)",
            "activity_policy": ACTIVITY_POLICY,
            "activity_stream_complete": False,
            "assigned_customers": len(self._cluster_by_person),
            "clusters": int(self._assignments.cluster_id.nunique()),
            "catalog_patterns": len(self._patterns),
            "catalog_method": self._metadata.get("method"),
            "training_history_end": self._metadata.get("history_end_timestamp"),
            "training_cutoff_exclusive": self._metadata.get("train_cutoff_exclusive"),
            "assignments_path": str(ASSIGNMENTS_CSV),
            "catalog_path": str(CATALOG_DIR),
            "detector_path": str(DETECTOR_PATH),
            "note": "Read-only statistical anomaly decisions, not verified fraud or fraud probability.",
        }

    def person_cluster(self, person_id):
        self.load()
        return self._cluster_by_person.get(str(person_id))

    def predict(self, original_row: dict, user_context: dict | None = None):
        self.load()
        scorer = _scorer()
        # Explicit allowlist protects against label leakage (e.g., is_anomaly,
        # is_fraud, scenario, or verification_status). Nothing else is supplied.
        selected = {key: original_row.get(key) for key in INPUT_COLUMNS if key in original_row}
        extra = {}
        for key in ("transaction_purpose", "payment_medium"):
            value = _as_text((user_context or {}).get(key))
            if value and not _as_text(selected.get(key)):
                selected[key] = value[:120]
                extra[key] = value[:120]

        transaction_id = _as_text(selected.get("transaction_id"))
        person_id = _as_text(selected.get("person_id"))
        cluster_id = self._cluster_by_person.get(person_id)
        base = {
            "transaction_id": transaction_id or None,
            "person_id": person_id or None,
            "cluster_id": cluster_id,
            "activity_policy": ACTIVITY_POLICY,
            "activity_stream_complete": False,
            "supplied_context": extra,
            "note": "One selected transaction scored against frozen historical patterns. "
                    "Activity-frequency checks require a verified complete event stream.",
        }

        def unscorable(reason, detail):
            return {**base, "match_status": "UNSCORABLE", "reason": reason,
                    "detail": detail, "predicted_anomaly": None,
                    "pattern_found": None, "pattern_transaction_count": None,
                    "pattern_customer_count": None,
                    "pattern_amount_lower_usd": None,
                    "pattern_amount_upper_usd": None}

        missing = [k for k in REQUIRED_COLUMNS if not _as_text(selected.get(k))]
        if missing:
            return unscorable("MISSING_REQUIRED_TRANSACTION_CONTEXT",
                              "Missing: " + ", ".join(missing))
        if cluster_id is None:
            return unscorable("UNKNOWN_CUSTOMER_NO_CLUSTER",
                              "Person ID not found in this model's Hamerly assignments.")
        if _as_text(selected.get("transaction_type")).lower() == "cross_currency_transfer":
            medium = next((_as_text(selected.get(k)) for k in
                           ("payment_medium", "payment_provider_id", "provider_id")
                           if _as_text(selected.get(k))), "")
            absent = [k for k, v in {
                "receiving_currency": _as_text(selected.get("receiving_currency")),
                "transaction_purpose": _as_text(selected.get("transaction_purpose")),
                "payment_medium_or_provider": medium,
            }.items() if not v]
            if absent:
                return unscorable("MISSING_REQUIRED_TRANSACTION_CONTEXT",
                                  "Missing FX attributes: " + ", ".join(absent))
        try:
            # No seed, because this is a SELECTED ROW, not a complete incoming
            # chronological stream. Under report-only this cannot change verdicts.
            result = scorer.score_transactions(
                pd.DataFrame([selected]), self._assignments, self._patterns,
                self._limits, self._metadata, seed=None,
                aligned_limits=None, activity_policy="report-only", complete_stream=False,
            ).iloc[0]
        except (ValueError, TypeError) as exc:
            return unscorable("INVALID_TRANSACTION_OR_TIME_WINDOW", str(exc))
        out = {**base,
               "match_status": str(result["match_status"]),
               "reason": str(result["reason"]),
               "detail": {
                   "NO_JOINT_PATTERN_IN_ASSIGNED_CLUSTER": "No matching joint transaction pattern in the assigned historical cluster.",
                   "PATTERN_NOT_ESTABLISHED": "Matching pattern has insufficient historical support.",
                   "AMOUNT_OUTSIDE_MATCHED_PATTERN": "Transaction USD amount is outside historical pattern limits.",
                   "ESTABLISHED_CLUSTER_PATTERN_MATCH": "Transaction matches the historical joint pattern and USD amount bounds.",
                   "MISSING_REQUIRED_TRANSACTION_CONTEXT": "Required transaction attributes were not supplied.",
               }.get(str(result["reason"]), "Detector decision from the frozen pattern catalog."),
               "predicted_anomaly": None if pd.isna(result["predicted_anomaly"]) else int(result["predicted_anomaly"]),
               "pattern_found": bool(result["pattern_found"]),
               "pattern_transaction_count": int(result["pattern_transaction_count"]),
               "pattern_customer_count": int(result["pattern_customer_count"]),
               "pattern_amount_lower_usd": _float_or_none(result["pattern_amount_lower_usd"]),
               "pattern_amount_upper_usd": _float_or_none(result["pattern_amount_upper_usd"]),
        }
        return out


service = FrozenAnomalyService()


@lru_cache(maxsize=1)
def get_customer_profiles():
    if not PROFILES_CSV.is_file():
        return {}
    df = pd.read_csv(PROFILES_CSV, dtype=str, keep_default_na=False)
    if "person_id" not in df:
        return {}
    return {str(row["person_id"]): row for row in df.to_dict("records")}
