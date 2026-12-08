# Sync audit and update notes (2026-12-07)

Checked all 21 files in Library `/codes`, plus separately uploaded original Script 03 and Script 09 versions. Repaired V4 data flow **without fitting a new clustering model**.

## Corrected / renamed scripts
- `09_transaction_profile_anomaly_dynamic_k.py`: V4 activity policies; aligned reference integration; complete-stream gate; nine nullable metric flags and granular reasons; fixed-cluster, timestamp, checksum, and missing-input guardrails.
- `09_score_100k_skip_unknown.py`: previously `Flagged_checked.py`; same detector, unsupported IDs become `UNSCORABLE`; retains V4 diagnostic columns; optional FX context; matching assignment SHA.
- `09c_frequency_metric_diagnostics.py`: accepts `--label-column` for separate evaluation files (`is_anomaly`, `is_fraud`, or other 0/1 labels).
- `09b_activity_ablation_from_predictions.py`: recognizes V4 granular aligned reasons plus legacy period reasons; does not modify the original prediction file.
- `09_evaluate_pattern_flags.py`: label-specific interpretations, explicit label column in output.

## Retained unchanged to avoid altering trained results
- `08b_build_cluster_behavior_patterns.py` was **already a V4 builder** producing `cluster_aligned_activity_limits.parquet`, but the Library scorer was an older incompatible version. The consumer has been upgraded to the existing builder's column schema and metadata.
- Existing scripts 01, 02, 03_oomfix, 03b, 04, 05, 06, 07, 08, and `behavioral_profile_schema.py` were not rewritten. Script 03_oomfix is the recommended large-data generation variant. Neither saved centroids nor stored assignments nor catalog files have been changed here.
- Moved prior non-OOM Script 03 and `NEXT_DIAGNOSTIC.md` into `archive/`; omitted the redundant Script 09 launcher and the completed one-time projection diagnostic.

## Automated checks
- All delivered `.py` files compiled successfully.
- 16 new unit/regression tests passed (including no-veto report-only, certified aligned burst flags, FX/card amount, missing reference coverage, temporal guard, unscorable FX, frozen labels, ablation and missing-customer output).
- Built-in checks for Script 07 Hamerly, Script 08 RMD, Script 09 scorer and unknown-customer adapter passed.
- End-to-end **CSV CLI smoke test** for Script 09c, Script 09 evaluator and Script 09b ablation passed using a small synthetic fixture.

## Not verified in this environment
- No full 118-million-row DuckDB feature/catalog rebuild or Parquet-based inference run. The full data and local DuckDB/Parquet runtime were not accessible here. The PyPI server was inaccessible in this environment, so DuckDB and PyArrow could not be installed for that integration test.
- The old million-customer catalog/centroids cannot be assumed compatible with the reference-grounded 100K source (previous diagnostic found disagreement in 7 of 10 overlapping customer IDs). No true fraud accuracy conclusion follows from this patch.
- `--complete-stream` is **a certification by the caller** and cannot be inferred from a sampled CSV.

See README.md for exact commands, data caveats, and separate instructions for the 100K adapter.
