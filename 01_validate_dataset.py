from pathlib import Path
import duckdb

DATA_DIR = Path("/home/amallik/financial_fraud_codes_fixed/output/pilot")

FILES = {
    "persons": "synthetic_persons.csv",
    "customers": "synthetic_customer_profiles.csv",
    "credit_profiles": "synthetic_credit_profiles.csv",
    "bank_accounts": "synthetic_bank_accounts.csv",
    "credit_cards": "synthetic_credit_cards.csv",
    "transactions": "synthetic_transactions.csv",
    "international_transfers": "synthetic_international_transfers.csv",
}

con = duckdb.connect()

for name, filename in FILES.items():
    path = DATA_DIR / filename

    if not path.exists():
        print(f"[MISSING] {filename}")
        continue

    print(f"\n{'=' * 60}")
    print(f"Dataset: {filename}")

    sql_path = str(path).replace("'", "''")

    result = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_csv_auto('{sql_path}', header=true)
        """
    ).fetchone()[0]

    print(f"Total records: {result:,}")

    schema = con.execute(
        f"""
        DESCRIBE
        SELECT *
        FROM read_csv_auto('{sql_path}', header=true)
        """
    ).fetchdf()

    print(schema[["column_name", "column_type"]].to_string(index=False))

con.close()
