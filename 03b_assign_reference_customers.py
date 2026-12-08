#!/usr/bin/env python3
"""Project reference-only customer histories onto a SAVED Hamerly model.

Consumes only the 100 reference profiles and their earlier historical transactions,
not the 100k labeled evaluation records. Does NOT fit new K-Means, scaler, or encoder.
Generates a separate assignment file and diagnostic report; does not alter original
cluster centers or customer assignment files.

Run from the existing project_processing directory after copying this script there:
  python 03b_assign_reference_customers.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from behavioral_profile_schema import (CATEGORICAL, GENERAL, CONDITIONAL,
                                       NUMERIC, transform)

DAYS_PER_YEAR = 365.0
MONTHS_PER_YEAR = 12.0


def dominant(series: pd.Series, fallback: str) -> str:
    values = series.dropna().astype(str).str.strip()
    values = values[values != '']
    if values.empty:
        return fallback
    counts = values.value_counts(dropna=True)
    highest = int(counts.max())
    return sorted(counts.index[counts.eq(highest)].tolist())[0]


def _span_days(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return (end.date() - start.date()).days + 1


def calendar_median_monthly_counts(person_history: pd.DataFrame,
                                   start: pd.Timestamp,
                                   end: pd.Timestamp) -> float | None:
    """Replicate Script 03's normalized calendar-month MEDIAN, including zero months.

    Exclude months with fewer than 14 observed calendar days. Return None if no
    complete-enough months exist, so the annualized monthly mean is used instead.
    """
    start_date, end_date = start.date(), end.date()
    first_month = pd.Timestamp(start_date).to_period('M')
    last_month = pd.Timestamp(end_date).to_period('M')
    counts = person_history['timestamp'].dt.tz_localize(None).dt.to_period('M').value_counts()
    values = []
    for period in pd.period_range(first_month, last_month, freq='M'):
        month_first = period.start_time.date()
        month_last = period.end_time.date()
        overlap = (min(end_date, month_last) - max(start_date, month_first)).days + 1
        if overlap < 14:
            continue
        values.append(float(counts.get(period, 0)) * period.days_in_month / overlap)
    return float(np.median(values)) if values else None


def observed_annual_median(person_history: pd.DataFrame,
                           start: pd.Timestamp,
                           end: pd.Timestamp) -> float | None:
    full_years = [year for year in range(start.year, end.year + 1)
                  if start.date() <= pd.Timestamp(year, 1, 1).date()
                  and end.date() >= pd.Timestamp(year, 12, 31).date()]
    if not full_years:
        return None
    counts = person_history['timestamp'].dt.year.value_counts()
    return float(np.median([counts.get(year, 0) for year in full_years]))


def build_features(profiles: pd.DataFrame, hist: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    needed_profile = {'person_id', 'monthly_income_usd_reference',
                      'credit_score_simulated', 'num_bank_accounts',
                      'num_credit_cards', 'total_credit_limit_usd'}
    needed_history = {'person_id', 'transaction_id', 'timestamp',
                      'transaction_type', 'original_currency', 'amount_usd',
                      'receiving_currency', 'transaction_purpose',
                      'payment_provider_id'}
    if needed_profile - set(profiles):
        raise ValueError('Missing profile columns: ' + str(sorted(needed_profile - set(profiles))))
    if needed_history - set(hist):
        raise ValueError('Missing history columns: ' + str(sorted(needed_history - set(hist))))
    if profiles['person_id'].isna().any() or profiles['person_id'].astype(str).duplicated().any():
        raise ValueError('Reference profiles must contain unique, nonempty person_id values')
    if hist['transaction_id'].isna().any() or hist['transaction_id'].astype(str).duplicated().any():
        raise ValueError('Reference history must have unique, nonempty transaction_id values')

    profiles = profiles.copy()
    hist = hist.copy()
    profiles['person_id'] = profiles['person_id'].astype(str).str.strip()
    hist['person_id'] = hist['person_id'].astype(str).str.strip()
    if (not len(hist)) or hist['person_id'].isna().any() or hist['person_id'].eq('').any():
        raise ValueError('Reference history is missing customer IDs or empty')
    profile_ids, hist_ids = set(profiles.person_id), set(hist.person_id)
    if profile_ids != hist_ids:
        raise ValueError(f'Profile/history customer mismatch: '
                         f'{len(profile_ids - hist_ids)} without history, '
                         f'{len(hist_ids - profile_ids)} without profile')
    hist['timestamp'] = pd.to_datetime(hist['timestamp'], errors='raise', utc=True)
    if hist['timestamp'].isna().any():
        raise ValueError('Null reference timestamps')
    hist['amount_usd'] = pd.to_numeric(hist['amount_usd'], errors='raise')
    if (not np.isfinite(hist['amount_usd']).all()) or hist['amount_usd'].lt(0).any():
        raise ValueError('Invalid or negative historical USD amounts')

    start, end = hist['timestamp'].min(), hist['timestamp'].max()
    days = _span_days(start, end)
    output = []
    missing_fx_values = 0
    for profile in profiles.to_dict('records'):
        pid = str(profile['person_id'])
        tx = hist.loc[hist['person_id'].eq(pid)]
        cards = tx.loc[tx['transaction_type'].eq('card_purchase')]
        fx = tx.loc[tx['transaction_type'].eq('cross_currency_transfer')]
        total_count = len(tx)
        card_sum = float(cards['amount_usd'].sum())
        annualized_card_sum = card_sum * DAYS_PER_YEAR / days
        annualized_count = total_count * DAYS_PER_YEAR / days
        monthly_med = calendar_median_monthly_counts(tx, start, end)
        annual_med = observed_annual_median(tx, start, end)
        credit_limit = float(profile['total_credit_limit_usd'])
        row = {
            'person_id': pid,
            'annual_income_usd': float(profile['monthly_income_usd_reference']) * 12.0,
            'num_bank_accounts': float(profile['num_bank_accounts']),
            'num_credit_cards': float(profile['num_credit_cards']),
            'dominant_currency': dominant(tx['original_currency'], '__UNKNOWN__'),
            'dominant_transaction_type': dominant(tx['transaction_type'], '__UNKNOWN__'),
            'credit_score': float(profile['credit_score_simulated']),
            'credit_limit_to_expense_ratio': (credit_limit / annualized_card_sum
                                              if annualized_card_sum else 0.0),
            'avg_daily_txn_count': total_count / days,
            'avg_daily_credit_expense_usd': card_sum / days,
            'avg_monthly_txn_count': (monthly_med if monthly_med is not None else
                                      total_count * DAYS_PER_YEAR / (days * MONTHS_PER_YEAR)),
            'avg_monthly_credit_expense_usd': card_sum * DAYS_PER_YEAR / (days * MONTHS_PER_YEAR),
            'usual_annual_txn_count': (annual_med if annual_med is not None else annualized_count),
            'usual_annual_credit_expense_usd': annualized_card_sum,
            'cross_currency_monthly_frequency': len(fx) * DAYS_PER_YEAR / (days * MONTHS_PER_YEAR),
            'dominant_destination_currency': (dominant(fx['receiving_currency'], '__NO_FX__')
                                              if len(fx) else '__NO_FX__'),
            'avg_cross_currency_amount_usd': float(fx['amount_usd'].mean()) if len(fx) else 0.0,
            'dominant_cross_currency_purpose': (dominant(fx['transaction_purpose'], '__NO_FX__')
                                                if len(fx) else '__NO_FX__'),
            'dominant_provider_id': (dominant(fx['payment_provider_id'], '__NO_FX__')
                                     if len(fx) else '__NO_FX__'),
        }
        missing_fx_values += sum(
            len(fx) > 0 and row[k] == '__NO_FX__'
            for k in ('dominant_destination_currency',
                      'dominant_cross_currency_purpose', 'dominant_provider_id')
        )
        output.append(row)
    frame = pd.DataFrame(output)
    expected = set(GENERAL + CONDITIONAL)
    if not expected.issubset(frame.columns) or len(NUMERIC) != 13 or len(CATEGORICAL) != 5:
        raise RuntimeError('Constructed behavioral feature schema differs from canonical schema')
    return frame, {
        'reference_start': start.isoformat(),
        'reference_end': end.isoformat(),
        'observed_calendar_days': days,
        'historical_transactions': len(hist),
        'historical_customers': len(hist_ids),
        'fx_categorical_fields_without_observed_value': missing_fx_values,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    base = Path('reference_grounded_100k')
    p.add_argument('--profiles', type=Path, default=base / 'customer_profiles_100_reference.csv')
    p.add_argument('--history', type=Path, default=base / 'reference_history_selected_customers.csv')
    p.add_argument('--manifest', type=Path, default=base / 'dataset_manifest.json')
    p.add_argument('--preprocessing', type=Path, default=Path('feature_clustering_results/k_selection/preprocessing.joblib'))
    p.add_argument('--centroids', type=Path, default=Path('feature_clustering_results/hamerly_results/cluster_centers_scaled.npy'))
    p.add_argument('--existing-assignments', type=Path, default=Path('feature_clustering_results/hamerly_results/customer_cluster_assignments.csv'))
    p.add_argument('--output-dir', type=Path, default=Path('feature_clustering_results/reference_grounded_100k'))
    args = p.parse_args()

    profiles = pd.read_csv(args.profiles, dtype={'person_id': str})
    history = pd.read_csv(args.history, dtype={'person_id': str, 'transaction_id': str})
    features, diagnostics = build_features(profiles, history)

    # Check chronological separation using metadata, without reading evaluation labels.
    if not args.manifest.exists():
        raise FileNotFoundError('Missing dataset manifest; cannot validate reference/evaluation chronology')
    manifest = json.loads(args.manifest.read_text())
    time_window = manifest['time_window']
    history_end = pd.Timestamp(diagnostics['reference_end'])
    evaluation_start = pd.Timestamp(time_window['evaluation_min'])
    if evaluation_start.tzinfo is None:
        evaluation_start = evaluation_start.tz_localize('UTC')
    else:
        evaluation_start = evaluation_start.tz_convert('UTC')
    if not history_end < evaluation_start:
        raise ValueError('Historical reference is not strictly earlier than evaluation')
    if 'reference_max' in time_window:
        max_allowed = pd.Timestamp(time_window['reference_max'])
        if max_allowed.tzinfo is None:
            max_allowed = max_allowed.tz_localize('UTC')
        else:
            max_allowed = max_allowed.tz_convert('UTC')
        if history_end > max_allowed:
            raise ValueError('Historical reference extends beyond manifest reference_max')

    artifact = joblib.load(args.preprocessing)
    centers = np.load(args.centroids)
    x = transform(features, artifact)  # Original canonical log/scale/one-hot/weights
    if centers.ndim != 2 or centers.shape[1] != x.shape[1]:
        raise ValueError(f'Centroid dimension {centers.shape} mismatches encoded data {x.shape}')
    if x.shape[1] != len(artifact['encoded_feature_names']):
        raise ValueError('Saved encoded feature names do not match transformed dimension')

    distances_sq = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = distances_sq.argmin(axis=1).astype(int)
    assigned = pd.DataFrame({'person_id': features['person_id'].to_numpy(),
                             'cluster_id': labels})
    if assigned.person_id.nunique() != len(profiles):
        raise RuntimeError('Assignment coverage is not 100%')

    # Diagnose overlap with old model assignments, but DO NOT merge or overwrite them.
    existing = pd.read_csv(args.existing_assignments, usecols=['person_id', 'cluster_id'],
                           dtype={'person_id': str, 'cluster_id': int})
    compare = assigned.merge(existing, on='person_id', how='inner', suffixes=('_projected', '_existing'))
    diagnostics['original_assignment_overlap'] = len(compare)
    diagnostics['same_cluster_as_existing'] = int(
        (compare['cluster_id_projected'] == compare['cluster_id_existing']).sum())
    diagnostics['different_cluster_from_existing'] = len(compare) - diagnostics['same_cluster_as_existing']
    diagnostics['encoded_dimensions'] = x.shape[1]
    diagnostics['centroids'] = len(centers)
    diagnostics['customer_assignments'] = len(assigned)
    diagnostics['cluster_sizes'] = {str(k): int((labels == k).sum()) for k in range(len(centers))}
    diagnostics['mean_squared_centroid_distance'] = float(distances_sq.min(axis=1).mean())

    # Diagnostic for categorical unknowns: OneHotEncoder ignores novel categories.
    cat = features[CATEGORICAL].fillna('__UNKNOWN__').astype(str).replace('', '__UNKNOWN__').copy()
    inactive = features['cross_currency_monthly_frequency'].eq(0)
    for key in CONDITIONAL:
        if key in CATEGORICAL:
            cat.loc[inactive, key] = '__NO_FX__'
    raw_encoded = artifact['encoder'].transform(cat)
    if hasattr(raw_encoded, 'toarray'):
        raw_encoded = raw_encoded.toarray()
    feature_names = artifact['encoder'].get_feature_names_out(CATEGORICAL)
    cursor = 0
    empty_blocks = {}
    for category in CATEGORICAL:
        n = sum(name.startswith(category + '_') for name in feature_names)
        empty_blocks[category] = int((raw_encoded[:, cursor:cursor+n].sum(axis=1) == 0).sum())
        cursor += n
    diagnostics['all_zero_categorical_blocks'] = empty_blocks
    diagnostics['warning'] = (
        'Projection into saved centroids is mathematically defined, but the short '
        'reference window and synthetic source may be out of distribution. '
        'Historical reference profiles must be confirmed to represent values '
        'available before the evaluation start. This is NOT equivalent to '
        'retraining on 100 customers or validating anomaly-detection quality.'
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    assigned.to_csv(args.output_dir / 'customer_cluster_assignments_reference100.csv', index=False)
    features.to_csv(args.output_dir / 'customer_behavioral_features_reference100.csv', index=False)
    compare.to_csv(args.output_dir / 'original_overlap_diagnostic.csv', index=False)
    (args.output_dir / 'projection_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    print(json.dumps(diagnostics, indent=2))
    print('\nSaved:', args.output_dir / 'customer_cluster_assignments_reference100.csv')
    print('Next: build a NEW reference-only pattern catalog from the 11,201 historical rows;')
    print('do not pass these assignments with the OLD catalog (SHA256/model mismatch).')


if __name__ == '__main__':
    main()
