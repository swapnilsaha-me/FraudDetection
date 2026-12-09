#!/usr/bin/env python3
"""Exact Hamerly accelerated K-means for the unified 15-feature customer matrix.

Run from project_processing:
  python 07_hamerly_kmeans.py
  python 07_hamerly_kmeans.py --k 6   # override reviewed K-selection
  python 07_hamerly_kmeans.py --validate-only  # run synthetic correctness tests

Requires: numpy pandas scikit-learn numba matplotlib
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from sklearn.cluster import KMeans, kmeans_plusplus
import matplotlib.pyplot as plt

ROOT = Path('feature_clustering_results')
SELECT = ROOT / 'k_selection'
OUT = ROOT / 'hamerly_results'


@njit(cache=True)
def _distance(x, c):
    sq = 0.0
    for j in range(x.shape[0]):
        delta = x[j] - c[j]
        sq += delta * delta
    return np.sqrt(sq)


@njit(cache=True)
def initialize_bounds(X, centers):
    n, k = X.shape[0], centers.shape[0]
    labels = np.empty(n, np.int32)
    upper = np.empty(n, np.float64)
    lower = np.empty(n, np.float64)
    for i in range(n):
        best = 1e300
        second = 1e300
        best_k = 0
        for c in range(k):
            d = _distance(X[i], centers[c])
            if d < best:
                second = best
                best = d
                best_k = c
            elif d < second:
                second = d
        labels[i] = best_k
        upper[i] = best
        lower[i] = second
    return labels, upper, lower


@njit(cache=True)
def center_separation(centers):
    k = centers.shape[0]
    s = np.full(k, 1e300, dtype=np.float64)
    for a in range(k):
        for b in range(a + 1, k):
            d = _distance(centers[a], centers[b]) * 0.5
            if d < s[a]:
                s[a] = d
            if d < s[b]:
                s[b] = d
    return s


@njit(cache=True)
def assign_hamerly(X, centers, labels, upper, lower, separation):
    n, k = X.shape[0], centers.shape[0]
    pruned = 0
    tight_checks = 0
    full_scans = 0
    changed = 0
    for i in range(n):
        a = labels[i]
        bound = max(lower[i], separation[a])
        if upper[i] <= bound:
            pruned += 1
            continue
        # Tighten the upper bound using the current assigned center.
        upper[i] = _distance(X[i], centers[a])
        tight_checks += 1
        if upper[i] <= bound:
            pruned += 1
            continue
        best = upper[i]
        second = 1e300
        best_k = a
        for c in range(k):
            if c == a:
                continue
            d = _distance(X[i], centers[c])
            if d < best:
                second = best
                best = d
                best_k = c
            elif d < second:
                second = d
        full_scans += 1
        if best_k != a:
            changed += 1
        labels[i] = best_k
        upper[i] = best
        lower[i] = second
    return pruned, tight_checks, full_scans, changed


@njit(cache=True)
def update_centers(X, labels, k):
    d = X.shape[1]
    sums = np.zeros((k, d), np.float64)
    counts = np.zeros(k, np.int64)
    for i in range(X.shape[0]):
        a = labels[i]
        counts[a] += 1
        for j in range(d):
            sums[a, j] += X[i, j]
    for a in range(k):
        if counts[a] > 0:
            for j in range(d):
                sums[a, j] /= counts[a]
    return sums, counts


@njit(cache=True)
def shift_bounds(labels, upper, lower, shifts):
    largest = 0.0
    second = 0.0
    argmax = 0
    for c in range(shifts.shape[0]):
        shift = shifts[c]
        if shift > largest:
            second = largest
            largest = shift
            argmax = c
        elif shift > second:
            second = shift
    for i in range(labels.shape[0]):
        a = labels[i]
        upper[i] += shifts[a]
        lower[i] -= second if a == argmax else largest
        if lower[i] < 0.0:
            lower[i] = 0.0


@njit(cache=True)
def exact_inertia(X, centers, labels):
    inertia = 0.0
    for i in range(X.shape[0]):
        a = labels[i]
        for j in range(X.shape[1]):
            diff = X[i, j] - centers[a, j]
            inertia += diff * diff
    return inertia


def hamerly_fit(X, k, seed=42, max_iter=300, tol=1e-4, verbose=True):
    """Hamerly single upper/lower bound, exact assignments (not Elkan)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError('X contains non-finite values')
    if not (2 <= k <= len(X)):
        raise ValueError('k must be between 2 and the number of observations')

    centers, _ = kmeans_plusplus(X, n_clusters=k, random_state=seed)
    centers = np.ascontiguousarray(centers, dtype=np.float64)
    labels, upper, lower = initialize_bounds(X, centers)
    stats = []
    for iteration in range(1, max_iter + 1):
        # Recompute centers based on the exact current assignments.
        new_centers, counts = update_centers(X, labels, k)
        if np.any(counts == 0):
            # Rare degeneracy: deterministic fallback to an exact Lloyd fit.
            # Avoid silently returning an invalid Hamerly solution.
            raise RuntimeError(
                f'Empty cluster at iteration {iteration}: {np.where(counts == 0)[0].tolist()}. '
                'Try a different --seed or --k.'
            )
        shifts = np.linalg.norm(new_centers - centers, axis=1)
        max_shift = float(shifts.max())
        centers = np.ascontiguousarray(new_centers)
        shift_bounds(labels, upper, lower, shifts)
        separation = center_separation(centers)
        pruned, tight, scans, changed = assign_hamerly(
            X, centers, labels, upper, lower, separation
        )
        row = {
            'iteration': iteration, 'max_center_shift': max_shift,
            'pruned_customers': int(pruned), 'tightened_upper_bounds': int(tight),
            'full_center_scans': int(scans), 'reassigned_customers': int(changed),
        }
        stats.append(row)
        if verbose:
            print(f'Iter {iteration:3d} | shift={max_shift:.7f} | '
                  f'pruned={pruned:,} | full scans={scans:,} | changed={changed:,}',
                  flush=True)
        # Stop only after stable assignments; avoids premature termination.
        if changed == 0:
            break
    else:
        raise RuntimeError(f'No convergence after {max_iter} iterations; increase --max-iter')

    # Ensure final centers are means of final assignments (if last step changed none,
    # this already holds), and verify exact nearest-center condition on every row.
    final_centers, counts = update_centers(X, labels, k)
    verify_labels, _, _ = initialize_bounds(X, final_centers)
    mismatches = int(np.count_nonzero(verify_labels != labels))
    if mismatches:
        # Exact nearest-center labels can differ only in numerical ties or a bug.
        raise RuntimeError(f'Exact nearest-center verification failed for {mismatches} rows')
    inertia = float(exact_inertia(X, final_centers, labels))
    return {
        'labels': labels, 'centers': final_centers, 'counts': counts,
        'inertia': inertia, 'n_iter': len(stats), 'iterations': stats,
        'verification_mismatches': mismatches,
    }


def self_test():
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=1200, centers=4, n_features=5,
                      cluster_std=0.8, random_state=42)
    X = np.asarray(X, dtype=np.float64)
    result = hamerly_fit(X, 4, verbose=False)
    reference = KMeans(n_clusters=4, init=result['centers'].copy(),
                       n_init=1, algorithm='lloyd', max_iter=300).fit(X)
    if not np.isclose(result['inertia'], reference.inertia_, rtol=1e-9, atol=1e-7):
        raise AssertionError('Hamerly/Lloyd inertia mismatch on test data')
    print('Self-test passed: exact nearest centers and Lloyd-equivalent inertia.')



def get_feature_names(n_features):
    import joblib
    art = joblib.load(SELECT / 'preprocessing.joblib')
    names = art.get('encoded_feature_names', [])
    if len(names) != n_features:
        raise ValueError('Clustering preprocessing dimension differs from feature matrix')
    return names


def save_cluster_visualizations(X, result, out, seed=42, sample_size=20000,
                                show_plots=False):
    """Plot original standardized features; PCA is not used anywhere."""
    out.mkdir(parents=True, exist_ok=True)
    labels = result['labels']
    centers = result['centers']
    k = centers.shape[0]
    n = len(X)
    sample_size = min(sample_size, n)
    rng = np.random.default_rng(seed)
    indices = rng.choice(n, size=sample_size, replace=False)
    X_vis = np.asarray(X[indices], dtype=np.float64)
    y_vis = labels[indices]
    palette = plt.get_cmap('tab20', k)
    feature_names = get_feature_names(X.shape[1])
    figures = []

    # 2D view of two original features, not principal components.
    ix2 = [0, 1]
    fig, ax = plt.subplots(figsize=(11, 8))
    for cluster in range(k):
        mask = y_vis == cluster
        ax.scatter(X_vis[mask, ix2[0]], X_vis[mask, ix2[1]],
                   s=5, alpha=0.35, color=palette(cluster),
                   label=f'Cluster {cluster} (sample n={mask.sum():,})',
                   rasterized=True)
    ax.scatter(centers[:, ix2[0]], centers[:, ix2[1]], s=220, marker='X',
               color='black', edgecolors='white', linewidths=1.5,
               label='Cluster centers', zorder=10)
    ax.set(xlabel=f'{feature_names[ix2[0]]} (encoded)',
           ylabel=f'{feature_names[ix2[1]]} (encoded)',
           title=f'Hamerly K-means: K={k} | Actual feature view (sample {sample_size:,})')
    ax.legend(loc='best', fontsize=8, markerscale=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / 'cluster_scatter_2d_features.png', dpi=220)
    figures.append(fig)

    # Cap 3D visualizations to the first 15 encoded dimensions.
    for start in range(0, min(len(feature_names) - 2, 15), 3):
        ix = [start, start + 1, start + 2]
        fig3d = plt.figure(figsize=(12, 9))
        ax3d = fig3d.add_subplot(111, projection='3d')
        for cluster in range(k):
            mask = y_vis == cluster
            ax3d.scatter(X_vis[mask, ix[0]], X_vis[mask, ix[1]],
                         X_vis[mask, ix[2]], s=3, alpha=0.24,
                         color=palette(cluster), label=f'Cluster {cluster}',
                         rasterized=True, depthshade=False)
        ax3d.scatter(centers[:, ix[0]], centers[:, ix[1]], centers[:, ix[2]],
                     s=130, marker='X', color='black', edgecolors='white',
                     linewidths=1, depthshade=False, label='Cluster centers')
        for setter, j in zip((ax3d.set_xlabel, ax3d.set_ylabel, ax3d.set_zlabel), ix):
            setter(feature_names[j] + ' (encoded)' , labelpad=13)
        ax3d.set_title(f'Hamerly K-means (K={k}) — Actual features {ix[0]+1}–{ix[-1]+1}\n'
                       f'Visualization sample: {sample_size:,} customers')
        ax3d.view_init(elev=22, azim=42)
        ax3d.legend(loc='upper left', bbox_to_anchor=(0, 1), fontsize=8)
        fig3d.subplots_adjust(left=0.04, right=0.93, bottom=0.10, top=0.89)
        filename = f'cluster_scatter_3d_features_{ix[0]+1:02d}_{ix[-1]+1:02d}.png'
        fig3d.savefig(out / filename, dpi=220, bbox_inches='tight')
        figures.append(fig3d)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    cluster_ids = np.arange(k)
    counts = result['counts']
    ax2.bar(cluster_ids, counts, color=[palette(i) for i in cluster_ids])
    for i, count in enumerate(counts):
        ax2.text(i, count, f'{count:,}\n({count/n:.1%})',
                 ha='center', va='bottom', fontsize=8)
    ax2.set(xlabel='Cluster ID', ylabel='Customers',
            title=f'Customer distribution across {k} clusters')
    ax2.set_xticks(cluster_ids)
    ax2.set_ylim(0, max(counts) * 1.17)
    ax2.grid(axis='y', alpha=0.2)
    fig2.tight_layout()
    fig2.savefig(out / 'cluster_sizes.png', dpi=220)
    figures.append(fig2)

    fig3, ax3 = plt.subplots(figsize=(13, max(4, k * 0.65 + 2)))
    scale = max(1, np.percentile(np.abs(centers), 95))
    im = ax3.imshow(centers[:, :min(len(feature_names), 35)], aspect='auto', cmap='coolwarm',
                    vmin=-scale, vmax=scale)
    show_dims = min(len(feature_names), 35)
    ax3.set_xticks(np.arange(show_dims), labels=feature_names[:show_dims],
                   rotation=60, ha='right', fontsize=8)
    ax3.set_yticks(np.arange(k), labels=[f'Cluster {i}' for i in range(k)])
    ax3.set_title('Cluster centers in encoded behavioral-profile space')
    fig3.colorbar(im, ax=ax3, label='Standardized feature value', shrink=0.85)
    fig3.tight_layout()
    fig3.savefig(out / 'cluster_centroid_heatmap.png', dpi=220)
    figures.append(fig3)

    print('\nCluster visualization files:')
    for name in ['cluster_scatter_2d_features.png'] + [
        f'cluster_scatter_3d_features_{i+1:02d}_{i+3:02d}.png'
        for i in range(0, min(len(feature_names) - 2, 15), 3)
    ] + ['cluster_sizes.png', 'cluster_centroid_heatmap.png']:
        print('  ', out / name)
    if show_plots:
        plt.show()
    for f in figures:
        plt.close(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, help='Override reviewed K selection')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-iter', type=int, default=300)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--skip-self-test', action='store_true')
    parser.add_argument('--allow-review-required', action='store_true',
                        help='Accept SGES K marked review_required (requires conscious approval)')
    parser.add_argument('--show-plots', action='store_true',
                        help='Open plot windows after saving figures (desktop GUI required)')
    parser.add_argument('--plot-sample', type=int, default=20000,
                        help='Maximum points in the 2D and 3D feature scatters (default: 20000)')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip cluster visualizations')
    args = parser.parse_args()
    if args.plot_sample < 2:
        parser.error('--plot-sample must be >= 2')
    if not args.skip_self_test:
        self_test()
    if args.validate_only:
        return

    selection_path = SELECT / 'hybrid_k_selection.json'
    selection = None
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
    if args.k is not None:
        k = args.k
        print(f'Using explicitly provided K={k}')
    elif selection is None:
        raise FileNotFoundError(f'Missing {selection_path}; run 06_hybrid_k_selection.py or pass --k')
    else:
        k = int(selection['selected_K'])
        if selection.get('selection_status') != 'supported' and not args.allow_review_required:
            raise RuntimeError(
                f'SGES selected K={k} but status={selection.get("selection_status")!r}. '
                'Review both plots; then pass --k <approved K> or --allow-review-required.'
            )
    if k < 2:
        raise ValueError('K must be >= 2')

    matrix_path = SELECT / 'X_scaled.npy'
    ids_path = SELECT / 'person_ids.npy'
    if not matrix_path.exists() or not ids_path.exists():
        raise FileNotFoundError('Missing X_scaled.npy/person_ids.npy. Run 06_hybrid_k_selection.py')
    X = np.load(matrix_path, mmap_mode='r')
    # Fixed-width Unicode IDs; never deserialize arbitrary object arrays.
    person_ids = np.load(ids_path, allow_pickle=False)

    if X.ndim != 2 or X.shape[0] != len(person_ids):
        raise ValueError(f'Unexpected feature matrix shape: {X.shape}, IDs: {len(person_ids)}')
    if len(np.unique(person_ids)) != len(person_ids):
        raise ValueError('Duplicate person IDs')
    print(f'Running exact Hamerly K-means: N={len(X):,}, features={X.shape[1]}, K={k}')
    start = time.perf_counter()
    result = hamerly_fit(X, k, seed=args.seed, max_iter=args.max_iter)
    duration = time.perf_counter() - start
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'person_id': person_ids, 'cluster_id': result['labels']}).to_csv(
        OUT / 'customer_cluster_assignments.csv', index=False
    )
    np.save(OUT / 'cluster_centers_scaled.npy', result['centers'])
    pd.DataFrame(result['iterations']).to_csv(OUT / 'hamerly_iteration_statistics.csv', index=False)
    summary = {
        'algorithm': 'Hamerly exact accelerated k-means (one upper and one lower bound)',
        'n_customers': int(len(X)), 'n_features': int(X.shape[1]),
        'k': int(k), 'seed': args.seed, 'iterations': result['n_iter'],
        'inertia': result['inertia'], 'cluster_sizes': result['counts'].tolist(),
        'verification_mismatches': result['verification_mismatches'],
        'runtime_seconds': round(duration, 2),
        'selection_status': selection.get('selection_status') if selection else None,
    }
    (OUT / 'hamerly_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nFinished. Summary:\n', json.dumps(summary, indent=2))
    if not args.no_plots:
        save_cluster_visualizations(
            X, result, OUT, seed=args.seed,
            sample_size=args.plot_sample, show_plots=args.show_plots
        )
    print(f'Output directory: {OUT.resolve()}')


if __name__ == '__main__':
    main()
