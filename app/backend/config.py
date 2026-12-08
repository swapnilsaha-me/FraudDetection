"""Paths and limits for the app nested under financial_fraud_codes_fixed/app/.

Research code, trained model files and input datasets live in the *parent*
project; this app only contains Flask, React and app-specific runtime files.
"""
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
APP_DIR = BACKEND_DIR.parent
PROJECT_DIR = APP_DIR  # Compatibility with the original Flask/React app layout.
RESEARCH_ROOT = APP_DIR.parent
FRONTEND_DIR = APP_DIR / "frontend"
FRONTEND_DIST = FRONTEND_DIR / "dist"

# By default: /home/amallik/financial_fraud_codes_fixed
# No special environment variables required when app is inside that folder.
FRAUD_PROJECT_DIR = Path(
    os.environ.get("FRAUD_PROJECT_DIR", str(RESEARCH_ROOT))
).expanduser().resolve()
RESULTS_DIR = Path(
    os.environ.get("FRAUD_RESULTS_DIR", str(FRAUD_PROJECT_DIR / "feature_clustering_results"))
).expanduser().resolve()
ASSIGNMENTS_CSV = Path(
    os.environ.get("FRAUD_ASSIGNMENTS_PATH", str(RESULTS_DIR / "hamerly_results" / "customer_cluster_assignments.csv"))
).expanduser().resolve()
CATALOG_DIR = Path(
    os.environ.get("FRAUD_CATALOG_DIR", str(RESULTS_DIR / "cluster_behavior"))
).expanduser().resolve()
CSV_DIRECTORY = Path(
    os.environ.get("FRAUD_CSV_DIRECTORY", str(FRAUD_PROJECT_DIR / "reference_grounded_100k"))
).expanduser().resolve()
PROFILES_CSV = Path(
    os.environ.get("FRAUD_PROFILES_PATH", str(FRAUD_PROJECT_DIR / "output" / "pilot" / "synthetic_customer_profiles.csv"))
).expanduser().resolve()

# IMPORTANT: import the existing parent-project Script 09; do not bundle a
# second copy under app/backend or this project could score with stale logic.
DETECTOR_PATH = Path(
    os.environ.get("FRAUD_DETECTOR_PATH", str(FRAUD_PROJECT_DIR / "09_transaction_profile_anomaly_dynamic_k.py"))
).expanduser().resolve()

DATA_DIR = BACKEND_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DATABASE_PATH = DATA_DIR / "csv_browser.sqlite3"
HOST = os.environ.get("FRAUD_APP_HOST", "127.0.0.1")
PORT = int(os.environ.get("FRAUD_APP_PORT", "5050"))

MAX_UPLOAD_MB = 100
MAX_CSV_ROWS = 1_000_000
PAGE_SIZE_MAX = 100
ACTIVITY_POLICY = "report-only"  # A selected row is not a certified complete stream.

# Never expose synthetic test-only labels before inference or pass them to model.
EVALUATION_COLUMNS = {
    "is_anomaly", "is_fraud", "is_legitimate", "ground_truth_class",
    "scenario", "verification_status", "injected_scenario_label", "label",
    "fraud_label", "anomaly_label", "tx_fraud", "tx_fraud_scenario",
}
