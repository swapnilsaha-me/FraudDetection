# Change log — Nested app layout

- **Moved (not renamed):** The original React frontend and Flask backend now
  live under `<research_root>/app/`. Existing original components and Flask
  entrypoint names are preserved.
- **Removed duplicate:** `app/backend/09_transaction_profile_anomaly_dynamic_k.py`
  is **not included**. The actual frozen research implementation is imported
  from `<research_root>/09_transaction_profile_anomaly_dynamic_k.py` by
  `app/backend/config.py` and `app/backend/anomaly_service.py`.
- **Model/data paths:** Default to the research root (parent of `app/`),
  including `feature_clustering_results/`, `output/pilot/` profiles,
  and `reference_grounded_100k/` evaluation CSVs.
- **App runtime:** `app/backend/data/` and `app/frontend/node_modules/` are
  excluded by `app/.gitignore`.
- **Tests:** Parent-script import/layout tests added; Python 3.11 unittest
  discovery supported with `__init__.py` in backend/tests.
- **Existing workflow retained:** CSV import/upload, searchable transaction
  browser, row selection, read-only V4 Hamerly-pattern scoring, no label leakage,
  `report-only` activity policy, and separate UNSCORABLE status.
- **Disabled legacy code retained:** `backend/train_model.py`, `generate_data.py`,
  and `features.py` remain inert stubs for Git naming continuity.
