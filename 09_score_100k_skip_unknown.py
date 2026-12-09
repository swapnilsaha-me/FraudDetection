#!/usr/bin/env python3
"""Score evaluation transactions with the existing Script 09, tolerating unknown customers.

This is an adapter, NOT a new anomaly detector:
  - Uses 09_transaction_profile_anomaly_dynamic_k.score_transactions (V4).
  - Unknown person_id -> UNSCORABLE / UNKNOWN_CUSTOMER_NO_CLUSTER (no invented cluster).
  - Retains historical-catalog checksum and chronological leakage checks.
  - Keeps evaluation labels entirely out of model inference.
  - Saves one output record for every incoming transaction, in original order.

Important: An ID matching an old assignment does not prove that it belongs to
that model's original synthetic population. Predictions in that circumstance are
exploratory, not validated estimates of anomaly-detection performance.

Run from the project directory or any other directory:
  python 09_score_100k_skip_unknown.py

Optional:
  python 09_score_100k_skip_unknown.py --incoming-fx-context path/to/fx.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_TX = ROOT / 'reference_grounded_100k' / 'all_transactions_100k.csv'
DEFAULT_ASSN = ROOT / 'feature_clustering_results' / 'hamerly_results' / 'customer_cluster_assignments.csv'
DEFAULT_CATALOG = ROOT / 'feature_clustering_results' / 'cluster_behavior'
DEFAULT_OUT = ROOT / 'reference_grounded_100k' / 'predictions_100k_skip_unknown.csv'
DEFAULT_DETECTOR = ROOT / '09_transaction_profile_anomaly_dynamic_k.py'

ALLOWED_INPUT_COLS = (
    'transaction_id', 'person_id', 'timestamp', 'transaction_type',
    'amount_usd', 'original_currency', 'receiving_currency',
    'transaction_purpose', 'payment_medium', 'payment_provider_id', 'provider_id',
)
BASE_PREDICTION_COLS = (
    'transaction_id', 'person_id', 'cluster_id', 'match_status', 'reason',
    'predicted_anomaly', 'transaction_type', 'original_currency',
    'receiving_currency', 'transaction_purpose', 'payment_medium',
    'amount_usd', 'pattern_found', 'pattern_transaction_count',
    'pattern_customer_count', 'pattern_amount_lower_usd',
    'pattern_amount_upper_usd', 'day_count_after_transaction',
    'month_count_after_transaction', 'year_count_after_transaction',
)

V4_DIAGNOSTIC_COLS = (
    'activity_policy', 'activity_stream_complete',
    *(f'{grain}_aligned_reference_status' for grain in ('day', 'month', 'year')),
    *(f'{grain}_aligned_reference_observations' for grain in ('day', 'month', 'year')),
    *(f'{grain}_{metric}_aligned_exceeded'
      for grain in ('day', 'month', 'year')
      for metric in ('tx_count', 'fx_count', 'credit_expense')),
)


def detector_module(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Original Script 09 not found: {path}')
    spec = importlib.util.spec_from_file_location('existing_transaction_detector', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import original detector: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add_fx_context(tx: pd.DataFrame, fx_file: Path, detector) -> pd.DataFrame:
    """Same FX-context fill behavior as the original Script 09 main()."""
    ctx = detector.read_table(fx_file)
    if 'transaction_id' not in ctx or ctx.transaction_id.isna().any() or ctx.transaction_id.astype(str).duplicated().any():
        raise ValueError('FX context must have a unique, nonmissing transaction_id')
    allowed = ['transaction_purpose', 'provider_id', 'payment_provider_id', 'payment_medium']
    present = [c for c in allowed if c in ctx]
    if not present:
        raise ValueError(f'FX context file has none of {allowed}')
    tx = tx.copy()
    tx['transaction_id'] = tx['transaction_id'].astype(str)
    ctx['transaction_id'] = ctx['transaction_id'].astype(str)
    tx = tx.merge(ctx[['transaction_id', *present]], on='transaction_id', how='left',
                  validate='one_to_one', suffixes=('', '_fx'))
    for col in present:
        if col + '_fx' in tx:
            tx[col] = tx[col].fillna(tx[col + '_fx']) if col in tx else tx[col + '_fx']
            tx.drop(columns=[col + '_fx'], inplace=True)
    return tx


def assemble_output(tx: pd.DataFrame, scored: pd.DataFrame, known: pd.Series) -> pd.DataFrame:
    """Combine original predictions and unknown-customer outcomes, in CSV order."""
    unknown = tx.loc[~known, ['transaction_id', 'person_id']].copy()
    unknown['cluster_id'] = pd.NA
    unknown['match_status'] = 'UNSCORABLE'
    unknown['reason'] = 'UNKNOWN_CUSTOMER_NO_CLUSTER'
    unknown['predicted_anomaly'] = pd.NA
    unknown['predicted_anomaly'] = unknown['predicted_anomaly'].astype('Int8')
    if not scored.empty:
        scored = scored.copy()
        scored['transaction_id'] = scored['transaction_id'].astype(str)
        scored['person_id'] = scored['person_id'].astype(str)
    merged = pd.concat([scored, unknown], ignore_index=True)
    # Preserve all V4 aligned-metric fields from scored rows, not only legacy columns.
    columns = list(dict.fromkeys([*BASE_PREDICTION_COLS, *V4_DIAGNOSTIC_COLS, *scored.columns]))
    for col in columns:
        if col not in merged:
            merged[col] = pd.NA
    # transaction_id is unique; reindex to *input* sequence, not timestamp order
    index = pd.Index(merged['transaction_id'].astype(str))
    if index.has_duplicates:
        raise ValueError('Output has duplicate transaction IDs')
    merged.index = index
    output = merged.loc[tx['transaction_id'].astype(str), columns].reset_index(drop=True)
    output['predicted_anomaly'] = pd.array(output['predicted_anomaly'], dtype='Int8')
    return output


def run(args) -> dict:
    detector = detector_module(args.detector)
    if not args.transactions.is_file():
        raise FileNotFoundError(f'Transaction CSV not found: {args.transactions}')
    if not args.assignments.is_file():
        raise FileNotFoundError(f'Cluster assignment CSV not found: {args.assignments}')

    tx = detector.read_table(args.transactions)
    required = {'transaction_id', 'person_id', 'timestamp', 'transaction_type', 'amount_usd', 'original_currency'}
    if not required.issubset(tx.columns):
        raise ValueError(f'Transaction data missing: {sorted(required - set(tx.columns))}')
    if tx.empty or tx['transaction_id'].isna().any() or tx['person_id'].isna().any():
        raise ValueError('Empty dataset or missing transaction/customer IDs')
    tx['transaction_id'] = tx['transaction_id'].astype(str)
    tx['person_id'] = tx['person_id'].astype(str)
    if tx.transaction_id.str.strip().eq('').any() or tx.transaction_id.duplicated().any():
        raise ValueError('Missing or duplicate transaction IDs')
    if tx.person_id.str.strip().eq('').any():
        raise ValueError('Blank customer IDs')

    assignments = detector.read_table(args.assignments)
    if not {'person_id', 'cluster_id'}.issubset(assignments.columns):
        raise ValueError('Assignments must contain person_id, cluster_id')
    assignments['person_id'] = assignments['person_id'].astype(str)
    if assignments.person_id.duplicated().any():
        raise ValueError('Duplicate cluster assignments')
    known = tx['person_id'].isin(set(assignments['person_id']))
    known_count = int(known.sum())
    unknown_count = int((~known).sum())
    scored = pd.DataFrame(columns=list(BASE_PREDICTION_COLS))

    if known_count:
        meta_path = args.catalog_dir / 'pattern_catalog_metadata.json'
        if not meta_path.is_file():
            raise FileNotFoundError(f'Missing historical pattern catalog: {meta_path}')
        meta = json.loads(meta_path.read_text())
        if detector.sha256(args.assignments) != meta.get('assignments_sha256'):
            raise ValueError(
                'Assignments do not match the historical pattern catalog SHA256. '
                'Use the original matching assignments and catalog together; do not overwrite or bypass this check.'
            )
        tx_for_scoring = tx.loc[known, [c for c in ALLOWED_INPUT_COLS if c in tx.columns]].copy()
        if args.incoming_fx_context:
            tx_for_scoring = add_fx_context(tx_for_scoring, args.incoming_fx_context, detector)
        patterns_path = args.catalog_dir / 'cluster_transaction_patterns.parquet'
        limits_path = args.catalog_dir / 'cluster_period_limits.parquet'
        patterns = detector.read_table(patterns_path)
        limits = detector.read_table(limits_path)
        aligned_file = args.catalog_dir / meta.get('aligned_activity_catalog', 'cluster_aligned_activity_limits.parquet')
        if args.activity_policy == 'aligned' and not aligned_file.is_file():
            raise FileNotFoundError(f'Missing aligned activity catalog: {aligned_file}')
        aligned_limits = (detector.read_table(aligned_file)
                          if aligned_file.is_file() and args.complete_stream else None)
        seed_path = args.catalog_dir / 'customer_period_seed.parquet'
        seed = detector.load_period_seed(seed_path, tx_for_scoring['person_id']) if seed_path.exists() else None
        # ORIGINAL detector's logic and time-leakage checks; no relaxed anomaly rules.
        scored = detector.score_transactions(
            tx_for_scoring, assignments, patterns, limits, meta, seed,
            aligned_limits=aligned_limits, activity_policy=args.activity_policy,
            complete_stream=args.complete_stream)

    output = assemble_output(tx, scored, known)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False)
    counts = output['match_status'].value_counts(dropna=False)
    summary = {
        'input_transactions': len(tx),
        'input_customers': int(tx['person_id'].nunique()),
        'customers_with_assignment': int(tx.loc[known, 'person_id'].nunique()),
        'customers_without_assignment': int(tx.loc[~known, 'person_id'].nunique()),
        'transactions_with_assignment': known_count,
        'transactions_without_assignment': unknown_count,
        'activity_policy': args.activity_policy,
        'activity_stream_complete': args.complete_stream,
        'flagged': int(counts.get('FLAGGED', 0)),
        'not_flagged': int(counts.get('NOT_FLAGGED', 0)),
        'unscorable': int(counts.get('UNSCORABLE', 0)),
        'output_csv': str(args.out),
        'warning': (
            'This adapter does not establish population compatibility. The 100-customer reference '
            'dataset disagreed with original cluster assignments for 7 of 10 overlapping IDs. '
            'Use results as exploratory only, not validated anomaly accuracy.'
        )
    }
    report = args.out.with_suffix('.summary.json')
    report.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def self_test():
    detector = detector_module(DEFAULT_DETECTOR)
    detector.self_test()
    original = pd.DataFrame({
        'transaction_id': ['A', 'B', 'C'],
        'person_id': ['FOUND', 'MISSING', 'FOUND'],
    })
    predictions = pd.DataFrame({
        'transaction_id': ['C', 'A'],
        'person_id': ['FOUND', 'FOUND'],
        'cluster_id': [2, 2],
        'match_status': ['FLAGGED', 'NOT_FLAGGED'],
        'reason': ['AMOUNT_OUTSIDE_MATCHED_PATTERN', 'ESTABLISHED_CLUSTER_PATTERN_MATCH'],
        'predicted_anomaly': pd.array([1, 0], dtype='Int8'),
    })
    output = assemble_output(original, predictions, original.person_id.eq('FOUND'))
    assert output.transaction_id.tolist() == ['A', 'B', 'C']
    assert output.match_status.tolist() == ['NOT_FLAGGED', 'UNSCORABLE', 'FLAGGED']
    assert output.predicted_anomaly.isna().sum() == 1
    assert output.loc[1, 'reason'] == 'UNKNOWN_CUSTOMER_NO_CLUSTER'
    print('PASS: missing customers are UNSCORABLE; original transaction order preserved')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transactions', type=Path, default=DEFAULT_TX)
    parser.add_argument('--assignments', type=Path, default=DEFAULT_ASSN)
    parser.add_argument('--catalog-dir', type=Path, default=DEFAULT_CATALOG)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--detector', type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument('--incoming-fx-context', type=Path)
    parser.add_argument('--activity-policy', choices=('report-only', 'aligned', 'strict'), default='report-only')
    parser.add_argument('--complete-stream', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.activity_policy != 'report-only' and not args.complete_stream:
        parser.error('aligned/strict activity policies require --complete-stream')
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == '__main__':
    main()
