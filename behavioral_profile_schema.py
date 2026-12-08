"""Canonical 13 general + 5 conditional multicurrency *concepts*.

A customer is a row, a customer receives exactly one Hamerly cluster, and
that cluster is fixed at transaction-scoring time. The categorical concepts
are one-hot encoded, so the numerical model dimension is NOT 18.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

GENERAL = [
    'annual_income_usd', 'num_bank_accounts', 'num_credit_cards',
    'dominant_currency', 'dominant_transaction_type', 'credit_score',
    'credit_limit_to_expense_ratio', 'avg_daily_txn_count',
    'avg_daily_credit_expense_usd', 'avg_monthly_txn_count',
    'avg_monthly_credit_expense_usd', 'usual_annual_txn_count',
    'usual_annual_credit_expense_usd',
]
CONDITIONAL = [
    'cross_currency_monthly_frequency', 'dominant_destination_currency',
    'avg_cross_currency_amount_usd', 'dominant_cross_currency_purpose',
    'dominant_provider_id',
]
NUMERIC = [
    'annual_income_usd', 'num_bank_accounts', 'num_credit_cards',
    'credit_score', 'credit_limit_to_expense_ratio', 'avg_daily_txn_count',
    'avg_daily_credit_expense_usd', 'avg_monthly_txn_count',
    'avg_monthly_credit_expense_usd', 'usual_annual_txn_count',
    'usual_annual_credit_expense_usd', 'cross_currency_monthly_frequency',
    'avg_cross_currency_amount_usd',
]
CATEGORICAL = [
    'dominant_currency', 'dominant_transaction_type',
    'dominant_destination_currency', 'dominant_cross_currency_purpose',
    'dominant_provider_id',
]
LOG_FEATURES = [
    'annual_income_usd', 'credit_limit_to_expense_ratio',
    'avg_daily_txn_count', 'avg_daily_credit_expense_usd',
    'avg_monthly_txn_count', 'avg_monthly_credit_expense_usd',
    'usual_annual_txn_count', 'usual_annual_credit_expense_usd',
    'cross_currency_monthly_frequency', 'avg_cross_currency_amount_usd',
]
SCHEMA_VERSION = 'behavioral_cluster_13_plus_5_v2_calendar_frequency'
assert len(GENERAL) == 13 and len(CONDITIONAL) == 5
assert set(GENERAL + CONDITIONAL) == set(NUMERIC + CATEGORICAL)


def _input(frame: pd.DataFrame):
    missing = sorted(set(NUMERIC + CATEGORICAL) - set(frame.columns))
    if missing:
        raise ValueError(f'Missing required behavioral features: {missing}')
    numeric = frame[NUMERIC].apply(pd.to_numeric, errors='raise').to_numpy(np.float64)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError('Behavioral numeric features must be nonnegative and finite')
    for feature in LOG_FEATURES:
        numeric[:, NUMERIC.index(feature)] = np.log1p(numeric[:, NUMERIC.index(feature)])
    cat = frame[CATEGORICAL].fillna('__UNKNOWN__').astype(str).replace('', '__UNKNOWN__')
    for key in CONDITIONAL:
        if key in CATEGORICAL:
            # Multicurrency inactive is distinct from a missing active value.
            mask = pd.to_numeric(frame['cross_currency_monthly_frequency'], errors='coerce').eq(0)
            cat.loc[mask, key] = '__NO_FX__'
    return numeric, cat


def fit_transform(frame: pd.DataFrame, max_categories: int = 12):
    numeric, cat = _input(frame)
    scaler = StandardScaler()
    num_z = scaler.fit_transform(numeric)
    enc = OneHotEncoder(handle_unknown='ignore', max_categories=max_categories,
                        min_frequency=0.001, sparse_output=False, dtype=np.float32)
    cats = enc.fit_transform(cat)
    # Equalize influence of a categorical concept as the number of classes grows.
    names = enc.get_feature_names_out(CATEGORICAL)
    block_lengths = [sum(name.startswith(f'{feature}_') for name in names)
                     for feature in CATEGORICAL]
    cat_weights = np.concatenate([
        np.full(n, 1 / np.sqrt(max(1, n)), dtype=np.float32)
        for n in block_lengths
    ])
    if len(cat_weights) != cats.shape[1]:
        raise ValueError('Unexpected categorical encoder output size')
    result = np.column_stack((num_z.astype(np.float32), cats * cat_weights))
    artifact = {'schema_version': SCHEMA_VERSION, 'numeric': NUMERIC,
                'categorical': CATEGORICAL, 'log_features': LOG_FEATURES,
                'scaler': scaler, 'encoder': enc, 'category_weights': cat_weights,
                'encoded_feature_names': NUMERIC + enc.get_feature_names_out(CATEGORICAL).tolist()}
    return result.astype(np.float64), artifact


def transform(frame: pd.DataFrame, artifact: dict):
    if artifact.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Incompatible feature schema; rerun SGES')
    numeric, cat = _input(frame)
    scaled = artifact['scaler'].transform(numeric)
    encoded = artifact['encoder'].transform(cat) * artifact['category_weights']
    result = np.column_stack((scaled, encoded)).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite transformed customer features')
    return result
