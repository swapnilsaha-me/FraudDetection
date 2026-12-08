from behavioral_profile_schema import NUMERIC, CATEGORICAL
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("feature_clustering_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILE = OUTPUT_DIR / "customer_clustering_features.parquet"

# Convert to an absolute path and escape SQL quotes
file_path = FILE.resolve().as_posix().replace("'", "''")

con = duckdb.connect()

con.execute(f"""
CREATE OR REPLACE VIEW features AS
SELECT *
FROM read_parquet('{file_path}')
""")

# Inspect precisely the numeric and categorical concepts used for clustering.
GLOBAL_FEATURES = NUMERIC
INTERNATIONAL_FEATURES = NUMERIC
CATEGORICAL_FEATURES = CATEGORICAL


def analyze_numeric(df, columns, name):

    print(f"\n{'=' * 65}")
    print(f"{name}: NUMERICAL FEATURE ANALYSIS")
    print("=" * 65)

    data = df[columns].copy()

    # Pearson correlation
    pearson = data.corr(method="pearson")

    # Spearman rank correlation
    spearman = data.corr(method="spearman")

    pearson.to_csv(
        OUTPUT_DIR / f"{name}_pearson_correlation.csv"
    )

    spearman.to_csv(
        OUTPUT_DIR / f"{name}_spearman_correlation.csv"
    )

    print("\nStrong Pearson correlations (|r| >= 0.85):")

    found = False

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            value = pearson.iloc[i, j]

            if pd.notna(value) and abs(value) >= 0.85:
                print(
                    f"{columns[i]} <-> {columns[j]}: "
                    f"{value:.4f}"
                )
                found = True

    if not found:
        print("None detected.")

    print("\nFeature distributions:")

    rows = []

    for column in columns:

        series = data[column].dropna()

        rows.append({
            "feature": column,
            "mean": series.mean(),
            "std": series.std(),
            "skewness": series.skew(),
            "min": series.min(),
            "median": series.median(),
            "p95": series.quantile(0.95),
            "p99": series.quantile(0.99),
            "max": series.max(),
        })

    stats = pd.DataFrame(rows)

    stats.to_csv(
        OUTPUT_DIR / f"{name}_feature_statistics.csv",
        index=False
    )

    print(stats.to_string(index=False))


# ------------------------------------------------------------
# 1. GLOBAL SAMPLE
# ------------------------------------------------------------

print("Loading global customer sample...")

global_sample = con.execute("""
SELECT *
FROM features
USING SAMPLE 100000 ROWS
""").fetchdf()

print(f"Global sample: {len(global_sample):,}")

analyze_numeric(
    global_sample,
    GLOBAL_FEATURES,
    "global"
)

# ------------------------------------------------------------
# 2. INTERNATIONAL SAMPLE
# ------------------------------------------------------------

print("\nLoading international customer sample...")

international_sample = con.execute("""
SELECT *
FROM features
WHERE has_cross_currency_txn = 1
USING SAMPLE 100000 ROWS
""").fetchdf()

print(
    f"International sample: "
    f"{len(international_sample):,}"
)

analyze_numeric(
    international_sample,
    INTERNATIONAL_FEATURES,
    "international"
)

# ------------------------------------------------------------
# 3. CATEGORICAL FEATURE ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CATEGORICAL FEATURE ANALYSIS")
print("=" * 65)

for column in CATEGORICAL_FEATURES:

    print(f"\nFeature: {column}")

    result = con.execute(f"""
    SELECT
        COUNT(DISTINCT {column}) AS unique_categories,
        COUNT(*) FILTER (
            WHERE {column} IS NULL
        ) AS missing_values
    FROM features
    """).fetchone()

    print(f"Unique categories: {result[0]}")
    print(f"Missing values: {result[1]:,}")

    top_categories = con.execute(f"""
    SELECT
        {column} AS category,
        COUNT(*) AS customer_count
    FROM features
    WHERE {column} IS NOT NULL
    GROUP BY {column}
    ORDER BY customer_count DESC, category
    LIMIT 10
    """).fetchdf()

    print(top_categories.to_string(index=False))

con.close()

print("\nFeature analysis completed.")
