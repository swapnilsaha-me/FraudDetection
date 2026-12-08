#!/usr/bin/env python3
"""V4 transaction-pattern scorer using one *frozen* cluster per customer.

Predicts behavioral anomaly, not verified fraud. Does NOT use ground-truth labels.
Default ``--activity-policy report-only`` scores on joint transaction context,
support, and historical amount envelopes only. Aligned activity checks require
``--complete-stream``: caller certification of complete chronological coverage.
``strict`` reproduces the legacy full-period veto and is NOT recommended.

Build a matching catalog with 08b_build_cluster_behavior_patterns.py first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ('cluster_id', 'transaction_type', 'original_currency',
        'receiving_currency', 'transaction_purpose', 'payment_medium')
GRAINS = ('day', 'month', 'year')
METRICS = ('tx_count', 'fx_count', 'credit_expense')
REF_COLUMNS = ('count_upper', 'fx_count_upper', 'credit_expense_upper')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_table(path: Path):
    if path.suffix.lower() == '.parquet':
        return pd.read_parquet(path)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path, dtype={'person_id': str, 'transaction_id': str})
    raise ValueError(f'Expected CSV/Parquet: {path}')


def norm(value, case='lower'):
    if value is None or pd.isna(value) or str(value).strip() == '':
        return '__MISSING__'
    return str(value).strip().lower() if case == 'lower' else str(value).strip().upper()


def normalize_row(row):
    tx_type = norm(row.get('transaction_type'))
    medium = next((v for v in (row.get('payment_medium'),
                                row.get('payment_provider_id'), row.get('provider_id'))
                   if v is not None and not pd.isna(v) and str(v).strip()), None)
    fx = tx_type == 'cross_currency_transfer'
    return {
        'transaction_type': tx_type,
        'original_currency': norm(row.get('original_currency'), 'upper'),
        'receiving_currency': norm(row.get('receiving_currency'), 'upper') if fx else '__NA__',
        'transaction_purpose': norm(row.get('transaction_purpose')) if fx else '__NA__',
        'payment_medium': norm(medium) if fx else '__NA__',
    }


def periods(ts):
    ts = pd.Timestamp(ts)
    return {'day': ts.strftime('%Y-%m-%d'),
            'month': ts.strftime('%Y-%m-01'),
            'year': ts.strftime('%Y-01-01')}


def phases(ts, hours_per_bin):
    ts = pd.Timestamp(ts)
    return {'day': int(ts.hour // hours_per_bin),
            'month': int(ts.day),
            'year': int(ts.dayofyear)}


def prepare_catalog(patterns: pd.DataFrame, limits: pd.DataFrame, meta: dict):
    need = set(KEYS) | {'transaction_count', 'customer_count',
                        'amount_lower_usd', 'amount_upper_usd'}
    if not need.issubset(patterns):
        raise ValueError(f'Pattern catalog missing columns: {sorted(need-set(patterns))}')
    lookup = {}
    for row in patterns.to_dict('records'):
        key = (int(row['cluster_id']), *(str(row[k]) for k in KEYS[1:]))
        if key in lookup:
            raise ValueError(f'Duplicate pattern catalog key: {key}')
        lookup[key] = row
    need = {'cluster_id', 'grain', *REF_COLUMNS}
    if not need.issubset(limits):
        raise ValueError(f'Period catalog missing {sorted(need-set(limits))}')
    period_lookup = {}
    for row in limits.to_dict('records'):
        key = (int(row['cluster_id']), str(row['grain']))
        if key in period_lookup:
            raise ValueError(f'Duplicate period reference: {key}')
        period_lookup[key] = row
    return lookup, period_lookup


def prepare_aligned_catalog(aligned_limits, meta):
    if aligned_limits is None:
        return {}
    required = {'cluster_id', 'grain', 'phase', 'reference_observations', *REF_COLUMNS}
    if not required.issubset(aligned_limits):
        raise ValueError(f'Aligned catalog missing {sorted(required-set(aligned_limits))}')
    lookup = {}
    for row in aligned_limits.to_dict('records'):
        key = (int(row['cluster_id']), str(row['grain']), int(row['phase']))
        if key in lookup:
            raise ValueError(f'Duplicate aligned reference: {key}')
        lookup[key] = row
    return lookup


def _as_utc_timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError('Invalid historical timestamp')
    return stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')


def score_transactions(tx: pd.DataFrame, assignments: pd.DataFrame,
                       patterns: pd.DataFrame, limits: pd.DataFrame, meta: dict,
                       seed: pd.DataFrame | None = None,
                       aligned_limits: pd.DataFrame | None = None,
                       activity_policy: str = 'report-only',
                       complete_stream: bool = False) -> pd.DataFrame:
    """Score a chronological batch, without training or using fraud labels.

    If complete_stream=True, caller certifies ALL relevant post-history events
    are present, not just sampled/evaluated examples. Including flagged events,
    incoming events advance observed activity counters. A positive decision is
    a statistical outlier flag, not verified fraud.
    """
    if activity_policy not in {'report-only', 'aligned', 'strict'}:
        raise ValueError('activity_policy must be report-only, aligned or strict')
    if activity_policy != 'report-only' and not complete_stream:
        raise ValueError(f'{activity_policy} requires --complete-stream; do not certify sampled data')
    if activity_policy == 'aligned' and aligned_limits is None:
        raise ValueError('Aligned activity policy requires cluster_aligned_activity_limits.parquet')
    if activity_policy == 'aligned' and meta.get('method') != 'fixed_customer_cluster_joint_transaction_pattern_match_v4':
        raise ValueError('Aligned activity policy requires a Version 4 historical catalog; rebuild 08b')
    if complete_stream and aligned_limits is None and activity_policy == 'report-only':
        # Valid score, but no aligned frequency diagnostic is possible.
        pass
    required = {'transaction_id', 'person_id', 'timestamp', 'transaction_type',
                'amount_usd', 'original_currency'}
    if not required.issubset(tx):
        raise ValueError(f'Transactions missing {sorted(required-set(tx))}')
    if not {'person_id', 'cluster_id'}.issubset(assignments):
        raise ValueError('Assignments need person_id,cluster_id')
    assignments = assignments[['person_id', 'cluster_id']].copy()
    assignments['person_id'] = assignments.person_id.astype(str)
    if assignments.person_id.duplicated().any():
        raise ValueError('Duplicate customer assignments')
    tx = tx.copy()
    if (tx.empty or tx.transaction_id.isna().any()
            or tx.transaction_id.astype(str).str.strip().eq('').any()
            or tx.transaction_id.astype(str).duplicated().any()):
        raise ValueError('Missing/duplicate IDs or empty transaction input')
    tx['transaction_id'] = tx.transaction_id.astype(str)
    tx['person_id'] = tx.person_id.astype(str)
    tx = tx.merge(assignments, on='person_id', how='left', validate='many_to_one')
    if tx.cluster_id.isna().any():
        raise ValueError(f"Unknown customer IDs: {tx.loc[tx.cluster_id.isna(),'person_id'].unique()[:6].tolist()}")
    tx['_ts'] = pd.to_datetime(tx.timestamp, errors='raise', utc=True)
    if tx._ts.isna().any():
        raise ValueError('Missing transaction timestamp')
    if meta.get('train_cutoff_exclusive') is not None:
        cutoff = _as_utc_timestamp(meta['train_cutoff_exclusive'])
        if (tx._ts < cutoff).any():
            raise ValueError('Incoming transactions precede exclusive training cutoff')
    else:
        history_end = meta.get('history_end_timestamp')
        if not history_end:
            raise ValueError('Missing historical end timestamp in catalog metadata')
        if (tx._ts <= _as_utc_timestamp(history_end)).any():
            raise ValueError('Incoming transactions must follow training history')

    tx['_order'] = np.arange(len(tx))
    tx = tx.sort_values(['_ts', 'transaction_id'], kind='stable')
    lookup, full_period = prepare_catalog(patterns, limits, meta)
    aligned = prepare_aligned_catalog(aligned_limits, meta)
    hour_bin = int(meta.get('aligned_hour_bin_width', 4))
    if hour_bin <= 0 or 24 % hour_bin:
        raise ValueError('Invalid aligned_hour_bin_width')
    min_ref = int(meta.get('min_activity_reference', 30))
    min_support = int(meta.get('min_support', 20))
    min_customers = int(meta.get('min_customers', 2))
    state = defaultdict(lambda: [0, 0, 0.0])
    if seed is not None and not seed.empty:
        need = {'person_id', 'grain', 'period_key', 'tx_count', 'fx_count', 'credit_expense'}
        if not need.issubset(seed):
            raise ValueError(f'Period seed missing {sorted(need-set(seed))}')
        persons = set(tx.person_id)
        for entry in seed.to_dict('records'):
            pid = str(entry['person_id'])
            if pid in persons:
                key = (pid, str(entry['grain']), str(pd.Timestamp(entry['period_key']).date()))
                if key in state:
                    raise ValueError('Duplicate customer-period seed')
                state[key] = [int(entry['tx_count']), int(entry['fx_count']),
                              float(entry['credit_expense'])]

    decisions = []
    for row in tx.to_dict('records'):
        cid, pid = int(row['cluster_id']), str(row['person_id'])
        attrs = normalize_row(row)
        key = (cid, *(attrs[k] for k in KEYS[1:]))
        pattern = lookup.get(key)
        amount = float(row['amount_usd'])
        if not np.isfinite(amount) or amount < 0:
            raise ValueError(f'Invalid USD amount for {row["transaction_id"]}')
        missing_fx = (attrs['transaction_type'] == 'cross_currency_transfer'
                      and any(attrs[k] == '__MISSING__' for k in
                              ('receiving_currency', 'transaction_purpose', 'payment_medium')))
        if (attrs['transaction_type'] == '__MISSING__'
                or attrs['original_currency'] == '__MISSING__' or missing_fx):
            status, reason, anomaly = 'UNSCORABLE', 'MISSING_REQUIRED_TRANSACTION_CONTEXT', pd.NA
        elif pattern is None:
            status, reason, anomaly = 'FLAGGED', 'NO_JOINT_PATTERN_IN_ASSIGNED_CLUSTER', 1
        elif (int(pattern['transaction_count']) < min_support
              or int(pattern['customer_count']) < min_customers):
            status, reason, anomaly = 'FLAGGED', 'PATTERN_NOT_ESTABLISHED', 1
        elif not (float(pattern['amount_lower_usd']) <= amount
                  <= float(pattern['amount_upper_usd'])):
            status, reason, anomaly = 'FLAGGED', 'AMOUNT_OUTSIDE_MATCHED_PATTERN', 1
        else:
            status, reason, anomaly = 'NOT_FLAGGED', 'ESTABLISHED_CLUSTER_PATTERN_MATCH', 0

        # All transaction events (including flagged and unscorable) advance the
        # observed counter. No learned profile, centroid or catalog is changed.
        projected = {}
        for grain, bucket in periods(row['_ts']).items():
            previous = state[(pid, grain, bucket)]
            projected[grain] = [previous[0]+1,
                                previous[1]+int(attrs['transaction_type']=='cross_currency_transfer'),
                                previous[2]+(amount if attrs['transaction_type']=='card_purchase' else 0.0)]

        columns = {}
        for grain, phase in phases(row['_ts'], hour_bin).items():
            ref = aligned.get((cid, grain, phase)) if complete_stream else None
            if not complete_stream:
                ref_status = 'UNVERIFIED_STREAM'
            elif grain == 'year' and int(meta.get('complete_calendar_years', 0)) == 0:
                ref_status = 'NO_COMPLETE_TRAINING_YEAR'
            elif aligned_limits is None:
                ref_status = 'NO_ALIGNED_CATALOG'
            elif ref is None:
                ref_status = 'NO_REFERENCE'
            elif int(ref['reference_observations']) < min_ref:
                ref_status = 'INSUFFICIENT_REFERENCE'
            else:
                ref_status = 'CHECKED'
            columns[f'{grain}_aligned_reference_status'] = ref_status
            columns[f'{grain}_aligned_reference_observations'] = (int(ref['reference_observations'])
                                                                    if ref is not None else pd.NA)
            for idx, metric in enumerate(METRICS):
                field = f'{grain}_{metric}_aligned_exceeded'
                columns[field] = (bool(projected[grain][idx] > float(ref[REF_COLUMNS[idx]]))
                                  if ref_status == 'CHECKED' else pd.NA)

        if status == 'NOT_FLAGGED' and activity_policy == 'aligned':
            for grain in GRAINS:
                for metric in METRICS:
                    if columns[f'{grain}_{metric}_aligned_exceeded'] is True:
                        status, reason, anomaly = ('FLAGGED',
                            f'{grain.upper()}_{metric.upper()}_ALIGNED_ACTIVITY_EXCEEDED', 1)
                        break
                if status == 'FLAGGED':
                    break
        elif status == 'NOT_FLAGGED' and activity_policy == 'strict':
            for grain in GRAINS:
                ref = full_period.get((cid, grain))
                if ref is None:
                    status, reason, anomaly = ('UNSCORABLE',
                                               f'MISSING_{grain.upper()}_CLUSTER_REFERENCE', pd.NA)
                    break
                if (projected[grain][0] > float(ref['count_upper'])
                        or projected[grain][1] > float(ref['fx_count_upper'])
                        or projected[grain][2] > float(ref['credit_expense_upper'])):
                    status, reason, anomaly = ('FLAGGED',
                        f'{grain.upper()}_ACTIVITY_OUTSIDE_CLUSTER_PATTERN', 1)
                    break

        for grain, bucket in periods(row['_ts']).items():
            state[(pid, grain, bucket)] = projected[grain]
        decisions.append({
            '_order': row['_order'], 'transaction_id': row['transaction_id'],
            'person_id': pid, 'cluster_id': cid,
            **attrs, 'amount_usd': amount,
            'pattern_found': pattern is not None,
            'pattern_transaction_count': int(pattern['transaction_count']) if pattern else 0,
            'pattern_customer_count': int(pattern['customer_count']) if pattern else 0,
            'pattern_amount_lower_usd': float(pattern['amount_lower_usd']) if pattern else np.nan,
            'pattern_amount_upper_usd': float(pattern['amount_upper_usd']) if pattern else np.nan,
            'day_count_after_transaction': projected['day'][0],
            'month_count_after_transaction': projected['month'][0],
            'year_count_after_transaction': projected['year'][0],
            'match_status': status, 'reason': reason, 'predicted_anomaly': anomaly,
            'activity_policy': activity_policy, 'activity_stream_complete': bool(complete_stream),
            **columns,
        })
    result = pd.DataFrame(decisions).sort_values('_order').drop(columns='_order')
    result['predicted_anomaly'] = pd.array(result['predicted_anomaly'], dtype='Int8')
    for grain in GRAINS:
        for metric in METRICS:
            name = f'{grain}_{metric}_aligned_exceeded'
            result[name] = pd.array(result[name], dtype='boolean')
    return result


def load_period_seed(path: Path, person_ids: pd.Series):
    if path.suffix.lower() == '.csv':
        return read_table(path)
    import duckdb
    con = duckdb.connect()
    people = pd.DataFrame({'person_id': person_ids.astype(str).unique()})
    con.register('requested_customers', people)
    result = con.execute('''SELECT s.* FROM read_parquet(?) s
        JOIN requested_customers r ON CAST(s.person_id AS VARCHAR)=r.person_id''',
        [str(path)]).fetchdf()
    con.close()
    return result


def add_fx_context(tx: pd.DataFrame, context: pd.DataFrame):
    """Merge supplemental FX attributes keyed by transaction ID, without labels."""
    if ('transaction_id' not in context or context.transaction_id.isna().any()
            or context.transaction_id.astype(str).duplicated().any()):
        raise ValueError('FX context needs unique non-null transaction_id')
    fields = [c for c in ('transaction_purpose', 'payment_medium', 'payment_provider_id',
                          'provider_id') if c in context]
    if not fields:
        raise ValueError('FX context requires purpose or payment medium/provider')
    tx, context = tx.copy(), context.copy()
    tx['transaction_id'] = tx.transaction_id.astype(str)
    context['transaction_id'] = context.transaction_id.astype(str)
    tx = tx.merge(context[['transaction_id', *fields]], on='transaction_id',
                  how='left', validate='one_to_one', suffixes=('', '_fx'))
    for field in fields:
        alternate = field + '_fx'
        if alternate in tx:
            tx[field] = tx[field].fillna(tx[alternate]) if field in tx else tx[alternate]
            tx.drop(columns=[alternate], inplace=True)
    return tx


def self_test():
    patterns = pd.DataFrame([
        {'cluster_id': 1, 'transaction_type': 'card_purchase', 'original_currency': 'USD',
         'receiving_currency': '__NA__', 'transaction_purpose': '__NA__', 'payment_medium': '__NA__',
         'transaction_count': 200, 'customer_count': 10, 'amount_lower_usd': 10, 'amount_upper_usd': 300},
        {'cluster_id': 2, 'transaction_type': 'card_purchase', 'original_currency': 'USD',
         'receiving_currency': '__NA__', 'transaction_purpose': '__NA__', 'payment_medium': '__NA__',
         'transaction_count': 300, 'customer_count': 12, 'amount_lower_usd': 1000, 'amount_upper_usd': 6000},
        {'cluster_id': 1, 'transaction_type': 'cross_currency_transfer', 'original_currency': 'USD',
         'receiving_currency': 'INR', 'transaction_purpose': 'tuition', 'payment_medium': 'provider_a',
         'transaction_count': 120, 'customer_count': 8, 'amount_lower_usd': 800, 'amount_upper_usd': 6000},
    ])
    limits = pd.DataFrame([{'cluster_id': c, 'grain': g, 'count_upper': 1000,
                            'fx_count_upper': 1000, 'credit_expense_upper': 1e7}
                           for c in (1, 2) for g in GRAINS])
    assignments = pd.DataFrame({'person_id': ['C1', 'C2'], 'cluster_id': [1, 2]})
    tx = pd.DataFrame([
        {'transaction_id': '1', 'person_id': 'C1', 'timestamp': '2024-01-01 09:00:00',
         'transaction_type': 'card_purchase', 'original_currency': 'USD', 'amount_usd': 150},
        {'transaction_id': '2', 'person_id': 'C1', 'timestamp': '2024-01-01 09:01:00',
         'transaction_type': 'card_purchase', 'original_currency': 'USD', 'amount_usd': 5000},
        {'transaction_id': '3', 'person_id': 'C1', 'timestamp': '2024-01-01 09:02:00',
         'transaction_type': 'account_transfer', 'original_currency': 'USD', 'amount_usd': 200},
        {'transaction_id': '4', 'person_id': 'C1', 'timestamp': '2024-01-01 09:03:00',
         'transaction_type': 'cross_currency_transfer', 'original_currency': 'USD',
         'receiving_currency': 'INR', 'transaction_purpose': 'tuition',
         'payment_provider_id': 'provider_a', 'amount_usd': 5000},
        {'transaction_id': '5', 'person_id': 'C1', 'timestamp': '2024-01-01 09:04:00',
         'transaction_type': 'cross_currency_transfer', 'original_currency': 'USD',
         'receiving_currency': 'EUR', 'transaction_purpose': 'tuition',
         'payment_provider_id': 'provider_a', 'amount_usd': 5000},
        {'transaction_id': '6', 'person_id': 'C2', 'timestamp': '2024-01-01 09:05:00',
         'transaction_type': 'card_purchase', 'original_currency': 'USD', 'amount_usd': 5000},
    ])
    meta = {'train_cutoff_exclusive': '2023-12-31T00:00:00',
            'min_support': 20, 'min_customers': 2}
    result = score_transactions(tx, assignments, patterns, limits, meta)
    assert result.predicted_anomaly.tolist() == [0, 1, 1, 0, 1, 0]
    assert (result.activity_policy == 'report-only').all()
    assert result['day_tx_count_aligned_exceeded'].isna().all()
    print('PASS: joint pattern, USD limits, FX context, default report-only, fixed clusters')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--transactions', type=Path)
    parser.add_argument('--assignments', type=Path,
                        default=Path('feature_clustering_results/hamerly_results/customer_cluster_assignments.csv'))
    parser.add_argument('--catalog-dir', type=Path,
                        default=Path('feature_clustering_results/cluster_behavior'))
    parser.add_argument('--out', type=Path,
                        default=Path('feature_clustering_results/cluster_behavior/predictions.csv'))
    parser.add_argument('--incoming-fx-context', type=Path)
    parser.add_argument('--activity-policy', choices=('report-only', 'aligned', 'strict'),
                        default='report-only')
    parser.add_argument('--complete-stream', action='store_true',
                        help='CERTIFY every post-history event for each customer is included; not for samples')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.transactions or not args.transactions.is_file():
        parser.error('Provide --transactions <CSV/Parquet>')
    if args.activity_policy != 'report-only' and not args.complete_stream:
        parser.error(f'{args.activity_policy} requires --complete-stream')
    meta_file = args.catalog_dir / 'pattern_catalog_metadata.json'
    meta = json.loads(meta_file.read_text())
    if sha256(args.assignments) != meta['assignments_sha256']:
        raise ValueError('Assignments changed since pattern fitting: rebuild the catalog')
    tx = read_table(args.transactions)
    if args.incoming_fx_context:
        tx = add_fx_context(tx, read_table(args.incoming_fx_context))
    patterns = read_table(args.catalog_dir / 'cluster_transaction_patterns.parquet')
    limits = read_table(args.catalog_dir / 'cluster_period_limits.parquet')
    aligned_file = args.catalog_dir / meta.get('aligned_activity_catalog',
                                               'cluster_aligned_activity_limits.parquet')
    if args.activity_policy == 'aligned' and not aligned_file.is_file():
        raise FileNotFoundError(f'Aligned reference not found: {aligned_file}')
    aligned_limits = read_table(aligned_file) if aligned_file.is_file() and args.complete_stream else None
    seed_file = args.catalog_dir / 'customer_period_seed.parquet'
    seed = load_period_seed(seed_file, tx.person_id) if seed_file.is_file() else None
    result = score_transactions(tx, read_table(args.assignments), patterns, limits, meta,
                                seed, aligned_limits=aligned_limits,
                                activity_policy=args.activity_policy,
                                complete_stream=args.complete_stream)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(json.dumps({'activity_policy': args.activity_policy,
                      'activity_stream_complete': bool(args.complete_stream),
                      'transactions': len(result),
                      'scored': int(result.predicted_anomaly.notna().sum()),
                      'flagged': int(result.predicted_anomaly.eq(1).sum()),
                      'not_flagged': int(result.predicted_anomaly.eq(0).sum()),
                      'unscorable': int(result.predicted_anomaly.isna().sum()),
                      'out': str(args.out)}, indent=2))


if __name__ == '__main__':
    main()
