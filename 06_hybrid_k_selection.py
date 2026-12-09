#!/usr/bin/env python3
"""Silhouette-Guided Elbow Selection (SGES) for unified 15-feature K-means.

Run from the project_processing directory:
    python 06_hybrid_k_selection.py

Dependencies: duckdb numpy pandas scikit-learn matplotlib joblib
"""
from pathlib import Path
import json
import argparse
import os
import time
import warnings

import duckdb
import joblib
import matplotlib
# On Ubuntu desktops, display figures interactively when requested.
# On headless servers, keep the noninteractive backend for PNG output.
if os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):
    try:
        matplotlib.use('TkAgg')
    except ImportError:
        matplotlib.use('Agg')
else:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from behavioral_profile_schema import (GENERAL, CONDITIONAL, NUMERIC, CATEGORICAL,
                                       SCHEMA_VERSION, fit_transform)

DATA_FILE = Path('feature_clustering_results/customer_clustering_features.parquet')
OUT_DIR = Path('feature_clustering_results/k_selection')
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
K_VALUES = list(range(2, 16))
LANDMARKS_PER_CLUSTER = 24
SIL_CHUNK_SIZE = 4096
TOP_N = 5
N_INIT = 10
MAX_ITER = 300

FEATURES = GENERAL + CONDITIONAL
LOG_FEATURES = []  # Encoding is centralized in behavioral_profile_schema.py


def elbow_kneedle(k_values, inertia):
    """Maximum perpendicular distance from line joining curve endpoints.

    This is a geometric elbow heuristic, not a statistical guarantee.
    """
    x = np.asarray(k_values, dtype=float)
    y = np.asarray(inertia, dtype=float)
    if len(x) < 3 or not np.all(np.isfinite(y)):
        return None, None
    xr = (x - x[0]) / (x[-1] - x[0])
    yr = (y - y[-1]) / (y[0] - y[-1]) if y[0] != y[-1] else np.zeros_like(y)
    # Distance below the diagonal from (0,1) to (1,0).
    distance = (xr + yr - 1.0) / np.sqrt(2.0)
    # For a convex decreasing inertia curve, interior points lie above
    # the straight line in y-vs-x plot => yr is lower than 1-x.
    distance = (1.0 - xr - yr) / np.sqrt(2.0)
    distance[0] = -np.inf
    distance[-1] = -np.inf
    index = int(np.argmax(distance))
    return int(x[index]), distance


def main():
    parser = argparse.ArgumentParser(description='Hybrid silhouette-first elbow K selection')
    parser.add_argument('--no-show', action='store_true',
                        help='Save plots without opening interactive windows')
    args = parser.parse_args()
    show_plots = not args.no_show and matplotlib.get_backend().lower() != 'agg'
    started = time.perf_counter()
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f'Cannot find {DATA_FILE.resolve()}')

    print('Reading 13 general + 5 conditional behavioral concepts...', flush=True)
    con = duckdb.connect()
    columns = ', '.join(['person_id'] + FEATURES)
    df = con.execute(
        f'SELECT {columns} FROM read_parquet(?) ORDER BY person_id',
        [str(DATA_FILE)],
    ).fetchdf()
    con.close()
    n = len(df)
    if not df['person_id'].is_unique or n < 2:
        raise ValueError(f'Expected unique customer rows; found {n} records')
    X, artifact = fit_transform(df)
    if not np.isfinite(X).all():
        raise ValueError('Non-finite encoded customer features')
    np.save(OUT_DIR / 'X_scaled.npy', X)
    id_strings = df['person_id'].astype(str)
    max_len = max(1, int(id_strings.str.len().max()))
    np.save(OUT_DIR / 'person_ids.npy', id_strings.to_numpy(dtype=f'U{max_len}'))
    joblib.dump(artifact, OUT_DIR / 'preprocessing.joblib')
    del df
    print(f'Encoded customer profile matrix: {X.shape}; concept count=18', flush=True)

    # Approximate silhouette: each of the n customers is evaluated against
    # cluster-stratified landmark points, not against all n-1 other customers.
    # This is NOT the exact sklearn silhouette score. Reference customers
    # are sampled once per K from the complete fitted partition.
    def full_population_landmark_silhouette(X, labels, k, seed):
        rng = np.random.default_rng(seed)
        reference_idx = []
        reference_clusters = []
        for cluster in range(k):
            members = np.flatnonzero(labels == cluster)
            if len(members) == 0:
                return float('nan')
            chosen = rng.choice(members, size=min(LANDMARKS_PER_CLUSTER, len(members)), replace=False)
            reference_idx.extend(chosen.tolist())
            reference_clusters.extend([cluster] * len(chosen))
        reference_idx = np.asarray(reference_idx, dtype=np.int64)
        reference_clusters = np.asarray(reference_clusters, dtype=np.int32)
        reference = X[reference_idx]
        refs_by_cluster = [np.flatnonzero(reference_clusters == c) for c in range(k)]
        total = 0.0
        evaluated = 0
        for start in range(0, len(X), SIL_CHUNK_SIZE):
            stop = min(start + SIL_CHUNK_SIZE, len(X))
            distances = pairwise_distances(X[start:stop], reference, metric='euclidean', n_jobs=1)
            means = np.empty((stop - start, k), dtype=np.float64)
            for c, cols in enumerate(refs_by_cluster):
                means[:, c] = distances[:, cols].mean(axis=1)
            own_labels = labels[start:stop]
            rows_local = np.arange(stop - start)
            a = means[rows_local, own_labels].copy()
            # Exclude self-distances when a reference customer occurs in this chunk.
            # With m reference points, its own-cluster mean uses m-1 other points.
            ref_in_chunk = (reference_idx >= start) & (reference_idx < stop)
            for ref_global, ref_cluster in zip(reference_idx[ref_in_chunk], reference_clusters[ref_in_chunk]):
                row = ref_global - start
                m = len(refs_by_cluster[int(ref_cluster)])
                if m > 1:
                    a[row] *= m / (m - 1)
                else:
                    a[row] = 0.0
            means[rows_local, own_labels] = np.inf
            b = means.min(axis=1)
            denominator = np.maximum(a, b)
            scores = np.divide(b - a, denominator, out=np.zeros_like(a), where=denominator > 0)
            total += scores.sum(dtype=np.float64)
            evaluated += len(scores)
        return float(total / evaluated)

    rows = []
    for k in K_VALUES:
        tick = time.perf_counter()
        model = KMeans(
            n_clusters=k, init='k-means++', n_init=N_INIT,
            max_iter=MAX_ITER, algorithm='lloyd', random_state=SEED,
        )
        model.fit(X)
        score = full_population_landmark_silhouette(X, model.labels_, k, SEED + k)
        counts = np.bincount(model.labels_, minlength=k)
        row = {
            'K': k, 'Silhouette': score, 'Inertia': float(model.inertia_),
            'Min_cluster_size': int(counts.min()),
            'Max_cluster_size': int(counts.max()),
            'Runtime_seconds': round(time.perf_counter() - tick, 2),
        }
        rows.append(row)
        print(f'K={k:2d}  landmark_silhouette={score:.5f}  full_inertia={model.inertia_:,.2f}  '
              f'time={row["Runtime_seconds"]:.1f}s', flush=True)
        del model

    results = pd.DataFrame(rows)
    results['Relative_inertia_improvement'] = (
        (results['Inertia'].shift(1) - results['Inertia']) /
        results['Inertia'].shift(1)
    )
    if results['Silhouette'].isna().all():
        raise RuntimeError('No valid silhouette scores')
    shortlist = (
        results.dropna(subset=['Silhouette'])
        .sort_values(['Silhouette', 'K'], ascending=[False, True])
        .head(TOP_N)['K'].astype(int).tolist()
    )
    results['Silhouette_shortlist'] = results['K'].isin(shortlist)

    # Stage 2: elbow is located on FULL, CONSECUTIVE inertia curve.
    elbow, distances = elbow_kneedle(results['K'], results['Inertia'])
    results['Elbow_distance'] = distances
    # Explicit deterministic decision: closest shortlisted K to geometric elbow;
    # tie: higher silhouette, then smaller K. Report disagreement when gap > 1.
    shortlisted = results.loc[results['Silhouette_shortlist']].copy()
    shortlisted['Distance_to_elbow_K'] = (shortlisted['K'] - elbow).abs()
    selected = shortlisted.sort_values(
        ['Distance_to_elbow_K', 'Silhouette', 'K'],
        ascending=[True, False, True],
    ).iloc[0]
    selected_k = int(selected['K'])
    gap = abs(selected_k - elbow)
    status = 'supported' if gap <= 1 else 'review_required'

    results.to_csv(OUT_DIR / 'optimal_k_results.csv', index=False)
    results.loc[results['Silhouette_shortlist']].sort_values(
        'Silhouette', ascending=False,
    ).to_csv(OUT_DIR / 'silhouette_top5.csv', index=False)

    selection = {
        'method': 'Silhouette-Guided Elbow Selection (SGES)',
        'silhouette_top5_K': shortlist,
        'geometric_elbow_K': elbow,
        'selected_K': selected_k,
        'selection_status': status,
        'distance_to_elbow_K': gap,
        'note': ('Landmark silhouette is approximate, not exact. K selection is heuristic; inspect plots and cluster sizes. '
                 'If review_required, do not treat selected_K as finalized.'),
        'seed': SEED, 'train_sample_size': n,
        'silhouette_evaluated_customers': n,
        'silhouette_method': 'Full-population cluster-stratified landmark approximation (not exact silhouette)',
        'landmarks_per_cluster': LANDMARKS_PER_CLUSTER,
        'features': FEATURES, 'encoded_dimension': int(X.shape[1]),
        'schema_version': SCHEMA_VERSION, 'categorical_concepts': CATEGORICAL,
    }
    (OUT_DIR / 'hybrid_k_selection.json').write_text(
        json.dumps(selection, indent=2), encoding='utf-8',
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(results['K'], results['Silhouette'], marker='o')
    ax.scatter(shortlist, [results.set_index('K').loc[k, 'Silhouette'] for k in shortlist],
               marker='s', s=75, label='Top 5 silhouette candidates')
    ax.set(xlabel='Number of clusters K', ylabel='Approximate landmark silhouette score',
           title='Stage 1 — Silhouette candidate screening')
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'stage1_silhouette.png', dpi=200)
    if show_plots:
        plt.show(block=False)
        plt.pause(0.5)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(results['K'], results['Inertia'], marker='o')
    ax.axvline(elbow, linestyle='--', label=f'Geometric elbow: K={elbow}')
    ax.axvline(selected_k, linestyle=':', label=f'SGES candidate: K={selected_k}')
    ax.scatter(shortlist, [results.set_index('K').loc[k, 'Inertia'] for k in shortlist],
               marker='s', s=75, label='Silhouette shortlist')
    ax.set(xlabel='Number of clusters K', ylabel='Full-dataset inertia (WCSS)',
           title='Stage 2 — Elbow evaluation on full K range')
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'stage2_elbow.png', dpi=200)
    if show_plots:
        plt.show(block=True)
    else:
        print('Plots saved as PNG files (interactive display unavailable or disabled).')
    plt.close(fig)

    print('\n' + results.to_string(index=False))
    print(f'\nSilhouette shortlist: {shortlist}')
    print(f'Geometric elbow: K={elbow}')
    print(f'SGES candidate: K={selected_k} | status={status}')
    print(f'Elapsed: {(time.perf_counter() - started) / 60:.2f} minutes')
    print(f'Files saved to {OUT_DIR.resolve()}')


if __name__ == '__main__':
    main()
