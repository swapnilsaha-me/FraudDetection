#!/usr/bin/env python3
"""Cluster-wise regularized Mahalanobis anomaly scoring for existing Hamerly results.

Usage (from project_processing):
  python 08_regularized_mahalanobis.py
  python 08_regularized_mahalanobis.py --self-test
  python 08_regularized_mahalanobis.py --score-npy new_profiles_scaled.npy

Inputs must use the SAME encoded 13+5 behavioral profile representation.
A customer-level score is NOT an individual-transaction fraud decision.

Calibration is a diagnostic holdout from the original clustering population. Because
K-means itself used all those observations, this is NOT a fully independent test.
For production, use temporally held-out trusted legitimate profiles for calibration.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

ROOT = Path('feature_clustering_results')
SELECT = ROOT / 'k_selection'
HAMERLY = ROOT / 'hamerly_results'
OUT = ROOT / 'rmd_results'


def fit_cluster_covariances(X, labels, centers, fit_mask, ridge=1e-8):
    """Fit regularized covariance and stable Cholesky factors for each cluster."""
    k, p = centers.shape
    factors = np.empty((k, p, p), dtype=np.float64)
    shrinkage = []
    counts = []
    for j in range(k):
        idx = np.flatnonzero((labels == j) & fit_mask)
        if len(idx) <= p + 1:
            raise ValueError(f'Cluster {j}: insufficient fit profiles ({len(idx)})')
        model = LedoitWolf(assume_centered=False).fit(np.asarray(X[idx], dtype=np.float64))
        cov = model.covariance_.copy()
        scale = max(float(np.trace(cov) / p), 1e-12)
        cov.flat[::p+1] += ridge * scale
        factors[j] = np.linalg.cholesky(cov)
        shrinkage.append(float(model.shrinkage_))
        counts.append(len(idx))
    return factors, shrinkage, counts


def distances(X, centers, factors, batch_size=50000):
    """Return N x K Mahalanobis distances, no matrix inversion."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != centers.shape[1]:
        raise ValueError(f'Expected shape (N,{centers.shape[1]})')
    n, k = X.shape[0], centers.shape[0]
    result = np.empty((n, k), dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = np.asarray(X[start:end], dtype=np.float64)
        if not np.isfinite(chunk).all():
            raise ValueError(f'Nonfinite values in rows {start}:{end}')
        for j in range(k):
            # L L^T = covariance; solve L y = x - centroid.
            whitened = np.linalg.solve(factors[j], (chunk - centers[j]).T)
            result[start:end, j] = np.sqrt(np.sum(whitened**2, axis=0))
    return result


def calibrate(X, labels, centers, factors, calibration_mask, quantile, batch_size):
    """Calibrate each cluster on held-out members of that cluster."""
    k = centers.shape[0]
    thresholds = np.empty(k, dtype=np.float64)
    counts = []
    for j in range(k):
        idx = np.flatnonzero(calibration_mask & (labels == j))
        if len(idx) < 20:
            raise ValueError(f'Cluster {j}: too few calibration profiles ({len(idx)})')
        # Only compute the assigned cluster's distance for calibration.
        ds = []
        for start in range(0, len(idx), batch_size):
            batch = np.asarray(X[idx[start:start+batch_size]], dtype=np.float64)
            y = np.linalg.solve(factors[j], (batch - centers[j]).T)
            ds.append(np.sqrt(np.sum(y**2, axis=0)))
        thresholds[j] = np.quantile(np.concatenate(ds), quantile)
        counts.append(len(idx))
    if np.any(thresholds <= 0):
        raise ValueError('Nonpositive calibration threshold')
    return thresholds, counts


def score(X, centers, factors, thresholds, batch_size=50000):
    d = distances(X, centers, factors, batch_size)
    normalized = d / thresholds[None, :]
    winner = np.argmin(normalized, axis=1)
    minimum = normalized[np.arange(len(X)), winner]
    return winner, minimum, minimum > 1.0


def self_test():
    rng = np.random.default_rng(42)
    p = 18
    X = np.vstack([rng.normal(-2, 0.6, (250, p)), rng.normal(2, 0.9, (250, p))])
    labels = np.repeat([0, 1], 250)
    centers = np.stack([X[labels == j].mean(axis=0) for j in range(2)])
    mask = np.ones(len(X), dtype=bool)
    mask[np.arange(len(X)) % 5 == 0] = False
    factors, _, _ = fit_cluster_covariances(X, labels, centers, mask)
    thresholds, _ = calibrate(X, labels, centers, factors, ~mask, .99, 200)
    winner, minimum, flags = score(X, centers, factors, thresholds)
    assert winner.shape == (500,) and minimum.shape == (500,)
    assert np.isfinite(minimum).all() and np.all(thresholds > 0)
    assert flags.dtype == bool
    assert np.array_equal(winner[:100], np.zeros(100, dtype=int))
    assert np.array_equal(winner[-100:], np.ones(100, dtype=int))
    print('PASS: synthetic covariance, threshold, six-way-compatible scoring logic')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--score-npy', type=Path, help='Score new, already transformed/scaled (N,d) profiles using saved model')
    ap.add_argument('--quantile', type=float, default=.99)
    ap.add_argument('--calibration-fraction', type=float, default=.2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch-size', type=int, default=50000)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.score_npy:
        model = np.load(OUT / 'rmd_model.npz', allow_pickle=False)
        X = np.load(args.score_npy, mmap_mode='r')
        winners, scores, flags = score(X, model['centers'], model['factors'], model['thresholds'], args.batch_size)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'closest_calibrated_cluster': winners, 'rmd_score': scores,
                      'potential_anomaly': flags}).to_csv(OUT / 'new_profile_scores.csv', index=False)
        print(f'Scored {len(X):,} profiles; flagged {int(flags.sum()):,}. Output: {OUT / "new_profile_scores.csv"}')
        return
    if not 0 < args.quantile < 1 or not 0 < args.calibration_fraction < .5:
        ap.error('Require 0 < quantile < 1 and 0 < calibration-fraction < 0.5')
    X = np.load(SELECT / 'X_scaled.npy', mmap_mode='r')
    centers = np.load(HAMERLY / 'cluster_centers_scaled.npy')
    labels = pd.read_csv(HAMERLY / 'customer_cluster_assignments.csv', usecols=['cluster_id'])['cluster_id'].to_numpy()
    if X.ndim != 2 or centers.ndim != 2 or X.shape[1] != centers.shape[1] or len(labels) != len(X):
        raise ValueError('Feature/center/assignment shape mismatch')
    if not np.isfinite(centers).all() or np.any(labels < 0) or np.any(labels >= len(centers)):
        raise ValueError('Invalid cluster centers or labels')
    # Critical assumption: assignments CSV rows have same order as X_scaled.npy.
    # Script 07 writes them in that order. Do not sort the CSV independently.
    rng = np.random.default_rng(args.seed)
    calibration_mask = rng.random(len(X)) < args.calibration_fraction
    fit_mask = ~calibration_mask
    factors, shrinkage, fit_counts = fit_cluster_covariances(X, labels, centers, fit_mask)
    thresholds, calibration_counts = calibrate(X, labels, centers, factors, calibration_mask,
                                               args.quantile, args.batch_size)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'rmd_model.npz', centers=centers, factors=factors,
                        thresholds=thresholds)
    summary = {'algorithm': 'cluster-wise Ledoit-Wolf regularized Mahalanobis',
               'n_profiles': len(X), 'k': len(centers), 'features': X.shape[1],
               'calibration_quantile': args.quantile, 'seed': args.seed,
               'fit_counts': fit_counts, 'calibration_counts': calibration_counts,
               'ledoit_wolf_shrinkage': shrinkage, 'thresholds': thresholds.tolist(),
               'limitations': ['K-means centroids were fit using the full original population; calibration is not fully independent.',
                               'Customer-profile anomaly score, not transaction-level fraud probability.',
                               'Production thresholds require time-separated trusted legitimate validation profiles.']}
    (OUT / 'rmd_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'Saved model: {OUT / "rmd_model.npz"}')

if __name__ == '__main__':
    main()
