# Next diagnostic: Separate transaction count, FX count and card expenditure

Version 4 changes frequency from a combined hard veto to separately measurable
calendar-aligned metrics. Historical training and testing are **already separate**;
no second split and no mandatory cutoff. The fixed customer cluster is unchanged
at inference.

Run `09c_frequency_metric_diagnostics.py` on a **V4-generated prediction file**
created by `09_transaction_profile_anomaly_dynamic_k.py`; previous V3 CSV files
do not contain per-metric columns. The diagnostic produces:

- `frequency_metric_by_outcome.csv` (nine independently counted frequency/expense
  breaches by TP/TN/FP/FN/UNSCORABLE when ground truth is supplied).
- `frequency_reference_coverage.csv` (available/unsupported/insufficient/
  unverified frequency baselines by day/month/year).
- `classification_reasons.json`.

If the 100k test file is only a *sample*, do NOT use `--complete-stream`.
Frequency-based classification needs a continuous/full event stream for each
customer since the historical cutoff. The previous 98.35% amount/category
ablation result on the inspected 100k test remains exploratory, and is **not**
evidence that frequency anomaly detection works.

With the existing ~165-day training history, annual frequency is estimated in
customer profiling and cannot be an independent observed 365-day reference.
Annual matching will remain unsupported until full-year historical data exists.
