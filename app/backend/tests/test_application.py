"""Offline regression tests for CSV selection and frozen V4 row inference.

Run: PYTHONPATH=backend python -m unittest discover -s backend/tests -v
The Flask HTTP integration requires Flask to be installed on the host.
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import csv_store
from anomaly_service import FrozenAnomalyService


class TestReadOnlyScorer(unittest.TestCase):
    def setUp(self):
        self.model = FrozenAnomalyService()
        self.model._loaded = True
        self.model._cluster_by_person = {"P1": 1}
        self.model._assignments = pd.DataFrame([{"person_id": "P1", "cluster_id": 1}])
        self.model._patterns = pd.DataFrame([
            {"cluster_id": 1, "transaction_type": "card_purchase", "original_currency": "USD",
             "receiving_currency": "__NA__", "transaction_purpose": "__NA__", "payment_medium": "__NA__",
             "transaction_count": 70, "customer_count": 5,
             "amount_lower_usd": 10, "amount_upper_usd": 200},
            {"cluster_id": 1, "transaction_type": "cross_currency_transfer", "original_currency": "USD",
             "receiving_currency": "INR", "transaction_purpose": "family_remittance",
             "payment_medium": "provider_1", "transaction_count": 45, "customer_count": 4,
             "amount_lower_usd": 100, "amount_upper_usd": 1500},
        ])
        self.model._limits = pd.DataFrame([
            {"cluster_id": 1, "grain": period, "count_upper": 10000,
             "fx_count_upper": 10000, "credit_expense_upper": 1e8}
            for period in ("day", "month", "year")
        ])
        self.model._metadata = {"train_cutoff_exclusive": "2023-01-13T00:00:00",
                                "min_support": 20, "min_customers": 2}
        self.base = {"transaction_id": "TEST-1", "person_id": "P1",
                     "timestamp": "2023-02-01T10:00:00", "transaction_type": "card_purchase",
                     "original_currency": "USD", "amount_usd": "25.50"}

    def test_matching_card_and_outside_amount(self):
        r = self.model.predict({**self.base, "is_anomaly": 1, "scenario": "should_not_leak"})
        self.assertEqual(r["match_status"], "NOT_FLAGGED")
        self.assertEqual(r["reason"], "ESTABLISHED_CLUSTER_PATTERN_MATCH")
        r = self.model.predict({**self.base, "amount_usd": "900.00", "is_anomaly": 0})
        self.assertEqual(r["match_status"], "FLAGGED")
        self.assertEqual(r["reason"], "AMOUNT_OUTSIDE_MATCHED_PATTERN")

    def test_fx_requires_context_and_can_score_supplied_context(self):
        fx = {**self.base, "transaction_type": "cross_currency_transfer",
              "receiving_currency": "INR", "amount_usd": "200"}
        self.assertEqual(self.model.predict(fx)["match_status"], "UNSCORABLE")
        self.assertEqual(self.model.predict(fx, {"transaction_purpose": "family_remittance"})["match_status"],
                         "UNSCORABLE")
        result = self.model.predict(fx, {"transaction_purpose": "family_remittance",
                                         "payment_medium": "provider_1"})
        self.assertEqual(result["match_status"], "NOT_FLAGGED")
        self.assertEqual(len(result["supplied_context"]), 2)

    def test_missing_customer_and_bad_date(self):
        self.assertEqual(self.model.predict({**self.base, "person_id": "P2"})["reason"],
                         "UNKNOWN_CUSTOMER_NO_CLUSTER")
        self.assertEqual(self.model.predict({**self.base, "timestamp": "2022-01-01"})["match_status"],
                         "UNSCORABLE")

    def test_ground_truth_does_not_enter_scorer(self):
        a = self.model.predict({**self.base, "is_anomaly": 0, "is_fraud": 0})
        b = self.model.predict({**self.base, "is_anomaly": 1, "is_fraud": 1})
        self.assertEqual(a, b)


class TestCsvIndex(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old = {k: getattr(csv_store, k) for k in
                    ("DATA_DIR", "UPLOADS_DIR", "DATABASE_PATH", "CSV_DIRECTORY")}
        csv_store.DATA_DIR = self.root / "data"
        csv_store.UPLOADS_DIR = self.root / "data" / "uploads"
        csv_store.DATABASE_PATH = self.root / "data" / "csv_browser.sqlite3"
        csv_store.CSV_DIRECTORY = self.root / "local"
        csv_store.CSV_DIRECTORY.mkdir()
        (csv_store.CSV_DIRECTORY / "sample.csv").write_text(
            "transaction_id,person_id,timestamp,transaction_type,amount_usd,original_currency,is_anomaly,is_fraud,scenario\n"
            "E1,P1,2023-02-01,card_purchase,42,USD,1,1,synthetic_flag\n"
            "E2,P2,2023-02-02,card_purchase,25,USD,0,0,normal\n", encoding="utf8")
        csv_store.init_db()

    def tearDown(self):
        for k, v in self.old.items():
            setattr(csv_store, k, v)
        self.tmp.cleanup()

    def test_file_import_list_search_and_hide_labels(self):
        self.assertEqual(csv_store.available_local_files()[0]["name"], "sample.csv")
        entry = csv_store.import_local_csv("sample.csv")
        self.assertEqual(entry["row_count"], 2)
        self.assertNotIn("is_anomaly", entry["columns"])
        self.assertEqual(len(csv_store.list_files()), 1)
        page = csv_store.list_transactions(entry["id"], page=1, page_size=1)
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["pages"], 2)
        self.assertNotIn("is_anomaly", page["rows"][0])
        self.assertNotIn("is_fraud", page["rows"][0])
        self.assertNotIn("scenario", page["rows"][0])
        self.assertEqual(csv_store.list_transactions(entry["id"], search="E2")["rows"][0]["transaction_id"], "E2")
        self.assertEqual(csv_store.get_transaction(entry["id"], 2)["transaction_id"], "E2")
        self.assertEqual(csv_store.public_row(csv_store.get_transaction(entry["id"], 1))["person_id"], "P1")

    def test_local_filename_traversal_rejected(self):
        for bad in ("../sample.csv", "/tmp/sample.csv", "sample.txt", ""):
            with self.assertRaises(ValueError):
                csv_store.import_local_csv(bad)

    def test_rows_preserved_and_no_input_modification(self):
        source = csv_store.CSV_DIRECTORY / "sample.csv"
        before = source.read_bytes()
        entry = csv_store.import_local_csv("sample.csv")
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(csv_store.get_transaction(entry["id"], 1)["is_anomaly"], "1")


if __name__ == "__main__":
    unittest.main()
