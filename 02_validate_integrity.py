from pathlib import Path
import duckdb

DATA_DIR = Path("/home/amallik/financial_fraud_codes_fixed/output/pilot")

con = duckdb.connect()

con.execute("SET threads = 8")

files = {
    "persons": "synthetic_persons.csv",
    "customers": "synthetic_customer_profiles.csv",
    "credit": "synthetic_credit_profiles.csv",
    "accounts": "synthetic_bank_accounts.csv",
    "cards": "synthetic_credit_cards.csv",
    "transactions": "synthetic_transactions.csv",
    "international": "synthetic_international_transfers.csv",
}

for table, filename in files.items():
    path = (DATA_DIR / filename).as_posix().replace("'", "''")

    con.execute(
        f"""
        CREATE VIEW {table} AS
        SELECT *
        FROM read_csv_auto('{path}', header=true)
        """
    )


def check(description, query):
    print(f"\n{description}")
    result = con.execute(query).fetchone()
    print(f"Result: {result[0]:,}")


print("=" * 60)
print("DATA INTEGRITY VALIDATION")
print("=" * 60)

# ----------------------------------------
# 1. Duplicate identifiers
# ----------------------------------------

check(
    "Duplicate person IDs",
    """
    SELECT COUNT(*) - COUNT(DISTINCT person_id)
    FROM persons
    """
)

check(
    "Duplicate customer profile person IDs",
    """
    SELECT COUNT(*) - COUNT(DISTINCT person_id)
    FROM customers
    """
)

check(
    "Duplicate credit profile person IDs",
    """
    SELECT COUNT(*) - COUNT(DISTINCT person_id)
    FROM credit
    """
)

check(
    "Duplicate transaction IDs",
    """
    SELECT COUNT(*) - COUNT(DISTINCT transaction_id)
    FROM transactions
    """
)

check(
    "Duplicate bank account IDs",
    """
    SELECT COUNT(*) - COUNT(DISTINCT account_id)
    FROM accounts
    """
)

check(
    "Duplicate credit card IDs",
    """
    SELECT COUNT(*) - COUNT(DISTINCT card_id)
    FROM cards
    """
)

# ----------------------------------------
# 2. Missing monetary information
# ----------------------------------------

check(
    "Transactions with missing USD amounts",
    """
    SELECT COUNT(*)
    FROM transactions
    WHERE amount_usd IS NULL
    """
)

check(
    "Transactions with invalid USD exchange rates",
    """
    SELECT COUNT(*)
    FROM transactions
    WHERE usd_per_original_unit IS NULL
       OR usd_per_original_unit <= 0
       OR NOT isfinite(usd_per_original_unit)
    """
)

check(
    "Transactions with inconsistent USD conversion",
    """
    SELECT COUNT(*)
    FROM transactions
    WHERE original_amount IS NOT NULL
      AND amount_usd IS NOT NULL
      AND usd_per_original_unit IS NOT NULL
      AND isfinite(original_amount)
      AND isfinite(amount_usd)
      AND isfinite(usd_per_original_unit)
      AND ABS(
          amount_usd -
          original_amount * usd_per_original_unit
      ) > GREATEST(0.01, ABS(amount_usd) * 0.000001)
    """
)

# ----------------------------------------
# 3. Credit information
# ----------------------------------------

check(
    "Credit profiles with missing credit scores",
    """
    SELECT COUNT(*)
    FROM credit
    WHERE credit_score_simulated IS NULL
    """
)

check(
    "Credit profiles with utilization outside [0,1]",
    """
    SELECT COUNT(*)
    FROM credit
    WHERE credit_utilization_ratio < 0
       OR credit_utilization_ratio > 1
    """
)

# ----------------------------------------
# 4. Customer relationships
# ----------------------------------------

check(
    "Transactions referencing unknown persons",
    """
    SELECT COUNT(*)
    FROM transactions t
    ANTI JOIN persons p
      ON t.person_id = p.person_id
    """
)

check(
    "International transfers referencing unknown persons",
    """
    SELECT COUNT(*)
    FROM international i
    ANTI JOIN persons p
      ON i.person_id = p.person_id
    """
)

# ----------------------------------------
# 5. Observation period
# ----------------------------------------

print("\nTransaction observation period:")

print(
    con.execute(
        """
        SELECT
            MIN(timestamp) AS start_date,
            MAX(timestamp) AS end_date,
            COUNT(DISTINCT CAST(timestamp AS DATE))
                AS observed_dates
        FROM transactions
        """
    ).fetchdf().to_string(index=False)
)

con.close()

print("\nValidation completed.")
