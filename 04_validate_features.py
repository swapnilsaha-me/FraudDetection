from behavioral_profile_schema import NUMERIC, CATEGORICAL
import duckdb

FILE = (
    "feature_clustering_results/"
    "customer_clustering_features.parquet"
)

con = duckdb.connect()

con.execute(f"""
CREATE VIEW features AS
SELECT *
FROM read_parquet('{FILE}')
""")

print("=" * 65)
print("CUSTOMER FEATURE VALIDATION")
print("=" * 65)

# -------------------------------------------------
# 1. Customer counts
# -------------------------------------------------

summary = con.execute("""
SELECT
    COUNT(*) AS total_customers,
    COUNT(DISTINCT person_id) AS unique_persons,
    SUM(total_transactions) AS total_transactions,
    SUM(cross_currency_txn_count)
        AS international_transactions,
    SUM(has_cross_currency_txn)
        AS international_customers
FROM features
""").fetchdf()

print("\nCustomer summary:")
print(summary.to_string(index=False))

# -------------------------------------------------
# 2. Missing and non-finite numerical values
# -------------------------------------------------

numerical_columns = [
    "annual_income_usd",
    "credit_score",
    "num_bank_accounts",
    "num_credit_cards",
    "total_credit_limit_usd",
    "total_outstanding_usd",
    "credit_utilization_ratio",
    "avg_daily_txn_count",
    "avg_daily_credit_expense_usd",
    "avg_credit_purchase_amount_usd",
    "active_transaction_days_ratio",
    "credit_limit_to_expense_ratio",
    "credit_expense_to_income_ratio",
    "cross_currency_txn_count",
    "avg_cross_currency_amount_usd",
    "cross_currency_txn_ratio",
]
# Enforce all requested 13 numeric concepts, not only legacy validation fields.
numerical_columns = list(dict.fromkeys(numerical_columns + NUMERIC))
columns_present = {r[0] for r in con.execute('DESCRIBE SELECT * FROM features').fetchall()}
required = set(NUMERIC + CATEGORICAL + ['person_id'])
if missing := required - columns_present:
    raise ValueError(f'Customer-profile schema is incomplete: {sorted(missing)}')


print("\nMissing / non-finite values:")

for column in numerical_columns:

    result = con.execute(f"""
    SELECT
        COUNT(*) FILTER (
            WHERE {column} IS NULL
        ) AS missing_count,

        COUNT(*) FILTER (
            WHERE {column} IS NOT NULL
              AND NOT isfinite(
                  CAST({column} AS DOUBLE)
              )
        ) AS non_finite_count

    FROM features
    """).fetchone()

    print(
        f"{column:38s} "
        f"Missing: {result[0]:8,} "
        f"Non-finite: {result[1]:8,}"
    )

# -------------------------------------------------
# 3. Feature distributions
# -------------------------------------------------

print("\nNumerical feature distributions:")

for column in numerical_columns:

    result = con.execute(f"""
    SELECT
        MIN({column}),
        AVG({column}),
        MAX({column}),
        STDDEV_POP({column})
    FROM features
    WHERE {column} IS NOT NULL
      AND isfinite(CAST({column} AS DOUBLE))
    """).fetchone()

    print(f"\n{column}")
    print(f"  Min:  {result[0]}")
    print(f"  Mean: {result[1]}")
    print(f"  Max:  {result[2]}")
    print(f"  Std:  {result[3]}")

# -------------------------------------------------
# 4. International customer consistency
# -------------------------------------------------

print("\nInternational customer consistency:")

result = con.execute("""
SELECT
    COUNT(*) FILTER (
        WHERE has_cross_currency_txn = 1
          AND cross_currency_txn_count = 0
    ) AS inconsistent_international_flag,

    COUNT(*) FILTER (
        WHERE has_cross_currency_txn = 0
          AND cross_currency_txn_count > 0
    ) AS inconsistent_transaction_count,

    COUNT(*) FILTER (
        WHERE cross_currency_txn_ratio > 1
    ) AS invalid_cross_currency_ratio

FROM features
""").fetchdf()

print(result.to_string(index=False))

con.close()

print("\nFeature validation completed.")
