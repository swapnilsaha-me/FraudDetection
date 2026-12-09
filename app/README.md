# Fraud Detection Web Application — inside the research project

This is the existing **Flask + React/Vite** `FraudDetection-Progress_2` application,
adapted to use **your trained unsupervised Hamerly K-Means and historical joint-pattern catalog**.
Component and API names are maintained: `backend/app.py`, `backend/config.py`,
`backend/anomaly_service.py`, `backend/csv_store.py`, `frontend/src/App.jsx`,
`TransactionForm.jsx`, `HistoryTable.jsx`, `PersonPanel.jsx`, `ResultPanel.jsx`,
and `ModelInfo.jsx`.

## 1. Exact directory structure

Install only the `app/` folder inside your **existing research project**:

```text
/home/amallik/financial_fraud_codes_fixed/
├── 09_transaction_profile_anomaly_dynamic_k.py    # EXISTING; no duplicate
├── behavioral_profile_schema.py                   # EXISTING
├── feature_clustering_results/                    # EXISTING
│   ├── hamerly_results/customer_cluster_assignments.csv
│   └── cluster_behavior/
│       ├── pattern_catalog_metadata.json
│       ├── cluster_transaction_patterns.parquet
│       └── cluster_period_limits.parquet
├── output/pilot/                                  # EXISTING training data
├── reference_grounded_100k/                       # EXISTING CSV inputs
│   └── all_transactions_100k.csv
└── app/                                           # ONLY new app files
    ├── backend/
    │   ├── app.py
    │   ├── config.py
    │   ├── anomaly_service.py
    │   ├── csv_store.py
    │   ├── tests/
    │   └── data/                                  # generated, gitignored
    ├── frontend/
    │   ├── src/
    │   ├── package.json
    │   └── vite.config.js
    ├── requirements.txt
    ├── .gitignore
    ├── README.md
    └── CHANGELOG.md
```

**No `09_transaction_profile_anomaly_dynamic_k.py` is included inside `app/`.**
`app/backend/config.py` automatically finds your one and only copy at
`../09_transaction_profile_anomaly_dynamic_k.py` (relative to `app/`).
All trained model artifacts are loaded from the parent project. Neither
`09_transaction_profile_anomaly_dynamic_k.py` nor the trained artifacts are
modified by the application.

## 2. Install dependencies and start backend

From **any terminal**, with your Conda environment active:

```bash
conda activate financial-dataset
cd /home/amallik/financial_fraud_codes_fixed
python -m pip install -r app/requirements.txt
python 09_transaction_profile_anomaly_dynamic_k.py --self-test
python -m unittest discover -s app/backend/tests -v
python app/backend/app.py
```

Flask runs on http://127.0.0.1:5050, and uses the frozen V4 scorer at:

```text
/home/amallik/financial_fraud_codes_fixed/09_transaction_profile_anomaly_dynamic_k.py
```

If you launch the app from another working directory, absolute `__file__`
paths still locate the parent research directory and frontend correctly.

Optional configuration (usually **not needed** in this layout):
`FRAUD_PROJECT_DIR`, `FRAUD_DETECTOR_PATH`, `FRAUD_RESULTS_DIR`,
`FRAUD_ASSIGNMENTS_PATH`, `FRAUD_CATALOG_DIR`, `FRAUD_CSV_DIRECTORY`,
`FRAUD_PROFILES_PATH`, `FRAUD_APP_PORT`, `FRAUD_APP_HOST`.

## 3. Start React frontend

In a second terminal:

```bash
cd /home/amallik/financial_fraud_codes_fixed/app/frontend
npm ci
npm run dev
```

Open **http://127.0.0.1:5173**. Vite forwards `/api/*` to Flask on port 5050.

To serve a built frontend through Flask instead, run `npm run build`
in `app/frontend` and open **http://127.0.0.1:5050**. The Flask backend
is still launched via `python app/backend/app.py`.

## 4. Select a CSV and check one transaction

1. Pick an existing CSV in the configured `reference_grounded_100k/` directory,
   such as `all_transactions_100k.csv`, or **upload any CSV** via the UI.
2. Search, paginate and select a transaction row.
3. Review the selected row and associated Hamerly cluster.
4. Click **Check Transaction for Anomaly**.
5. Review `FLAGGED`, `NOT_FLAGGED` or `UNSCORABLE`, reason and historical
   joint-pattern evidence. **UNSCORABLE does not mean legitimate.**

The app supports up to 100 MB per uploaded file and one million CSV rows.
Rows remain unchanged and are indexed under the ignored `app/backend/data/`.
For local import, the file must reside in the configured local CSV directory;
for other directories, use the upload control or set `FRAUD_CSV_DIRECTORY`.

Minimum transaction fields:

```text
transaction_id,person_id,timestamp,transaction_type,amount_usd,original_currency
```

For `cross_currency_transfer`, also provide:

```text
receiving_currency,transaction_purpose,(payment_medium OR payment_provider_id OR provider_id)
```

If FX context is missing, the app reports `UNSCORABLE`. Optional manual
purpose and medium inputs must come from trustworthy source records; they
are never inferred from the synthetic evaluation labels.

**Research safeguards:** no RandomForest, no retraining, no synthetic-data
generation, no label leakage. Synthetic `is_anomaly`, `is_fraud`, `scenario`
and related labels are hidden from pre-score UI and excluded from scorer input.
The activity policy is fixed to `report-only` because a selected row is not
a verified complete chronological stream. A flag indicates *statistical*
anomaly, not confirmed fraud.

The backend checks `assignments_sha256` from the catalog metadata against the
Hamerly assignment CSV and fails closed on a mismatch. Rebuild Script 08b
when you regenerate cluster assignments; do not disable the check.

## 5. GitHub update

The ZIP contains **only `app/`**; unpack or copy it into the root of your
existing research-project Git clone. Don't overwrite `.git` or the research
scripts. The original Flask/React component filenames are unchanged.

```bash
cd /home/amallik/financial_fraud_codes_fixed
git status
git add app/
git diff --cached --stat
git commit -m "Integrate CSV transaction anomaly checker under app"
git push
```

Your research project's **root** `.gitignore` should exclude training/test
CSV files, model artifacts, credentials and virtual environments separately
if they are stored in the Git repo. `app/.gitignore` excludes only app runtime
files, generated uploads/SQLite, Node dependencies and builds.

## 6. Verification notes

The bundled backend regression tests cover joint-pattern/amount inference,
customer lookup, missing FX context, label exclusion, CSV indexing, local path
safety, and the **shared parent-project Script 09 import**. Some require
installed pandas/numpy; the Flask server requires Flask. The full browser
build must be verified on the Ubuntu host after `npm ci`.
