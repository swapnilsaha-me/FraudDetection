from pathlib import Path
import argparse
import json
import duckdb
import time

# ============================================================
# CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser(description='Build chronological 13+5 behavioral customer profiles')
parser.add_argument('--data-dir', type=Path,
                    default=Path('/home/amallik/Financial_Fraud_Detection/output/full'))
parser.add_argument('--output-dir', type=Path, default=Path('feature_clustering_results'))
parser.add_argument('--train-cutoff', default=None,
                    help='OPTIONAL exclusive end for a combined chronological source. '
                         'Omit when --data-dir already contains a separate training dataset.')
parser.add_argument('--threads', type=int, default=4)
parser.add_argument('--resume-after-month', action='store_true',
    help='Resume a failed V4 run using completed bank/card/transaction/month tables '
         'in the existing output DuckDB database. Input files, optional cutoff, '
         'and --output-dir must be unchanged.')
parser.add_argument('--daily-buckets', type=int, default=128,
    help='Hash partitions for exact daily profiles; increase to 256 if a '
         'single partition still exceeds memory (default: 128).')
parser.add_argument('--memory-limit', default='8GB')
args = parser.parse_args()
if not 8 <= args.daily_buckets <= 2048:
    parser.error('--daily-buckets must be between 8 and 2048')
DATA_DIR = args.data_dir
OUTPUT_DIR = args.output_dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = OUTPUT_DIR / "feature_engineering.duckdb"

DAYS_PER_YEAR = 365.0
MONTHS_PER_YEAR = 12.0
THREADS = args.threads
MEMORY_LIMIT = args.memory_limit

# ============================================================
# DATABASE CONNECTION
# ============================================================

start = time.time()

con = duckdb.connect(str(DB_PATH))

con.execute(f"SET threads = {THREADS}")
con.execute(f"SET memory_limit = '{MEMORY_LIMIT}'")
con.execute('SET preserve_insertion_order = false')
con.execute('SET partitioned_write_max_open_files = 16')
con.execute(
    f"SET temp_directory = "
    f"'{(OUTPUT_DIR / 'duckdb_temp').as_posix()}'"
)

# ============================================================
# REGISTER DATASETS
# ============================================================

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

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    sql_path = path.resolve().as_posix().replace("'", "''")

    con.execute(
        f"""
        CREATE OR REPLACE VIEW {table} AS
        SELECT *
        FROM read_csv_auto(
            '{sql_path}',
            header = true
        )
        """
    )

# The source training CSV and the evaluation CSV are distinct datasets.
# Default: use EVERY transaction in the supplied training CSV. A cutoff is
# optional and only applies when the input source itself must be time-filtered.
from datetime import datetime, timezone
if args.train_cutoff is not None:
    try:
        parsed = datetime.fromisoformat(args.train_cutoff.replace('Z', '+00:00'))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        cutoff_sql = parsed.isoformat(sep=' ')
    except ValueError as exc:
        parser.error(f'Invalid --train-cutoff timestamp: {exc}')
    transaction_source = (DATA_DIR / 'synthetic_transactions.csv').resolve().as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW transactions AS "
                f"SELECT * FROM read_csv_auto('{transaction_source}', header=true) "
                f"WHERE TRY_CAST(timestamp AS TIMESTAMP) < TIMESTAMP '{cutoff_sql}'")

observed = con.execute("""SELECT COUNT(*) AS n,
      COUNT(*) FILTER (WHERE TRY_CAST(timestamp AS TIMESTAMP) IS NULL) AS invalid_ts,
      MIN(TRY_CAST(timestamp AS TIMESTAMP)) AS start_ts,
      MAX(TRY_CAST(timestamp AS TIMESTAMP)) AS end_ts
      FROM transactions""").fetchone()
if observed[0] == 0:
    raise ValueError('No historical training transactions were found')
if observed[1]:
    raise ValueError(f'{observed[1]} training transactions have missing or invalid timestamps')
OBSERVED_DAYS = (observed[3].date() - observed[2].date()).days + 1
print(f'Training transactions: {observed[0]:,}; span {OBSERVED_DAYS} calendar days; '
      f'explicit cutoff: {args.train_cutoff or "none (full training CSV)"}.')

start_day = observed[2].date().isoformat()
end_day = observed[3].date().isoformat()

# Preserve the completed V4 tables instead of repeating 113.8M-row scans.
if args.resume_after_month:
    required = ['bank_features', 'card_features', 'transaction_features',
                'calendar_month_coverage', 'customer_month_counts',
                'monthly_frequency_profiles']
    present = {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='main' "
        "AND table_type='BASE TABLE'").fetchall()}
    missing = sorted(set(required) - present)
    if missing:
        raise RuntimeError('--resume-after-month requires existing completed tables: '
                           + ', '.join(missing))
    previous_tx_count = con.execute(
        'SELECT SUM(total_transactions) FROM transaction_features').fetchone()[0]
    if int(previous_tx_count or 0) != int(observed[0]):
        raise RuntimeError('Existing transaction_features count differs from current '
                           'training CSV. Do not resume across different input data.')
    prior_start, prior_end = con.execute('''
        SELECT MIN(month_key), MAX(month_key) FROM calendar_month_coverage
    ''').fetchone()
    if prior_start != observed[2].date().replace(day=1) or \
       prior_end != observed[3].date().replace(day=1):
        raise RuntimeError('Existing monthly coverage does not match current training dates.')
    print('RESUME: verified completed bank/card/transaction/month tables; skipping rebuild.',
          flush=True)
else:
    # ============================================================
    # STEP A — BANK ACCOUNT COUNTS
    # ============================================================

    print("Aggregating bank accounts...")

    con.execute("""
    CREATE OR REPLACE TABLE bank_features AS
    SELECT
        person_id,
        COUNT(DISTINCT account_id) AS num_bank_accounts
    FROM accounts
    GROUP BY person_id
    """)

    # ============================================================
    # STEP B — CREDIT CARD COUNTS
    # ============================================================

    print("Aggregating credit cards...")

    con.execute("""
    CREATE OR REPLACE TABLE card_features AS
    SELECT
        person_id,
        COUNT(DISTINCT card_id) AS num_credit_cards
    FROM cards
    GROUP BY person_id
    """)

    # ============================================================
    # STEP C — TRANSACTION FEATURES
    # ============================================================

    print("Aggregating transaction behavior...")

    con.execute(f"""
    CREATE OR REPLACE TABLE transaction_features AS
    SELECT
        person_id,

        COUNT(*) AS total_transactions,

        COUNT(*) * 1.0 / {OBSERVED_DAYS}
            AS avg_daily_txn_count,

        COUNT(*) * {DAYS_PER_YEAR}
            / ({OBSERVED_DAYS} * {MONTHS_PER_YEAR})
            AS avg_monthly_txn_count,

        COUNT(*) * {DAYS_PER_YEAR}
            / {OBSERVED_DAYS}
            AS annualized_txn_count,

        SUM(
            CASE
                WHEN transaction_type = 'card_purchase'
                THEN amount_usd
                ELSE 0
            END
        ) AS total_credit_expense_usd,

        SUM(
            CASE
                WHEN transaction_type = 'card_purchase'
                THEN amount_usd
                ELSE 0
            END
        ) / {OBSERVED_DAYS}
            AS avg_daily_credit_expense_usd,

        SUM(
            CASE
                WHEN transaction_type = 'card_purchase'
                THEN amount_usd
                ELSE 0
            END
        ) * {DAYS_PER_YEAR}
            / ({OBSERVED_DAYS} * {MONTHS_PER_YEAR})
            AS avg_monthly_credit_expense_usd,

        SUM(
            CASE
                WHEN transaction_type = 'card_purchase'
                THEN amount_usd
                ELSE 0
            END
        ) * {DAYS_PER_YEAR}
            / {OBSERVED_DAYS}
            AS annualized_credit_expense_usd,

        AVG(
            CASE
                WHEN transaction_type = 'card_purchase'
                THEN amount_usd
            END
        ) AS avg_credit_purchase_amount_usd,

        COUNT(*) FILTER (
            WHERE transaction_type = 'card_purchase'
        ) AS credit_purchase_count,

        COUNT(DISTINCT CAST(timestamp AS DATE))
            AS active_transaction_days

    FROM transactions
    GROUP BY person_id
    """)

    # ============================================================
    # STEP C2 — INDEPENDENT CALENDAR-MONTH BEHAVIOR (INCLUDING ZERO MONTHS)
    # ============================================================
    # Average daily counts remain N / observed_days. Monthly frequency is now
    # the MEDIAN of normalized counts in the observed calendar months (rather
    # than 365/12 times the daily average). Every month, including months with
    # zero transactions for a person, contributes to that person's median.
    # Months with <14 observed days are excluded to avoid projecting a small
    # slice of a month into a misleading full-month estimate.
    # ============================================================
    print("Aggregating calendar-month profiles (including zero-transaction months)...")
    start_day = observed[2].date().isoformat()
    end_day = observed[3].date().isoformat()
    con.execute(f"""
    CREATE OR REPLACE TABLE calendar_month_coverage AS
    WITH months AS (
        SELECT DATE_TRUNC('month', DATE '{start_day}')
               + CAST(i AS INTEGER) * INTERVAL '1 month' AS month_key
        FROM range(0, 1 + DATE_DIFF('month', DATE '{start_day}', DATE '{end_day}')) r(i)
    )
    SELECT CAST(month_key AS DATE) month_key,
           DATE_DIFF('day',
             GREATEST(CAST(month_key AS DATE),DATE '{start_day}'),
             LEAST(LAST_DAY(month_key),DATE '{end_day}')) + 1 AS observed_days,
           DAY(LAST_DAY(month_key)) AS calendar_days
    FROM months
    """)
    con.execute("""
    CREATE OR REPLACE TABLE customer_month_counts AS
    SELECT person_id, CAST(DATE_TRUNC('month',CAST(timestamp AS TIMESTAMP)) AS DATE) month_key,
           COUNT(*) AS tx_count
    FROM transactions
    GROUP BY 1,2
    """)
    con.execute("""
    CREATE OR REPLACE TABLE monthly_frequency_profiles AS
    WITH month_observations AS (
        SELECT p.person_id, m.month_key,
               COALESCE(c.tx_count,0) * m.calendar_days * 1.0 /
                   NULLIF(m.observed_days,0) AS normalized_month_count
        FROM persons p
        CROSS JOIN calendar_month_coverage m
        LEFT JOIN customer_month_counts c
          ON CAST(p.person_id AS VARCHAR)=CAST(c.person_id AS VARCHAR)
          AND c.month_key=m.month_key
        WHERE m.observed_days>=14
    )
    SELECT person_id,
           MEDIAN(normalized_month_count) AS typical_monthly_txn_count,
           STDDEV_POP(normalized_month_count) AS monthly_txn_std,
           QUANTILE_CONT(normalized_month_count,0.95) AS monthly_txn_p95,
           COUNT(*) AS observed_comparable_months
    FROM month_observations GROUP BY person_id
    """)
# Daily tail/variability characterize burstiness rather than duplicating
# the average. Upper percentiles are computed on ACTIVE days; zero-day
# prevalence is already in active_transaction_days_ratio.
# Exact group-by (person_id, day) is too large when executed over the entire
# 113.8M-row transaction stream. Partition a narrow person/day projection first;
# each bucket then fits into a much smaller hash aggregation.
# The Parquet partition store and per-bucket outputs are resumable.
import shutil

bucket_root = (OUTPUT_DIR / 'daily_person_day_buckets').resolve()
ready_path = bucket_root / '_READY.json'
source_info = {
    'source_transactions': str((DATA_DIR / 'synthetic_transactions.csv').resolve()),
    'source_size': (DATA_DIR / 'synthetic_transactions.csv').stat().st_size,
    'training_count': int(observed[0]),
    'history_start': observed[2].isoformat(sep=' '),
    'history_end': observed[3].isoformat(sep=' '),
    'explicit_cutoff': args.train_cutoff,
    'buckets': args.daily_buckets,
}
valid_partition_store = False
if args.resume_after_month and ready_path.is_file():
    try:
        valid_partition_store = json.loads(ready_path.read_text()) == source_info
    except (ValueError, OSError):
        pass

if not valid_partition_store:
    if bucket_root.exists():
        print('Clearing incomplete/stale daily partitions in', bucket_root, flush=True)
        shutil.rmtree(bucket_root)
    bucket_root.mkdir(parents=True, exist_ok=True)
    quoted_bucket_root = bucket_root.as_posix().replace("'", "''")
    print(f'Partitioning {observed[0]:,} narrow transaction rows into '
          f'{args.daily_buckets} customer-ID buckets...', flush=True)
    con.execute(f"""
        COPY (
            SELECT person_id,
                   CAST(timestamp AS DATE) AS day_key,
                   CAST(hash(person_id) % {args.daily_buckets} AS INTEGER) AS bucket
            FROM transactions
        ) TO '{quoted_bucket_root}'
        (FORMAT PARQUET, PARTITION_BY (bucket), COMPRESSION ZSTD,
         FILENAME_PATTERN 'data_{{uuid}}', OVERWRITE_OR_IGNORE TRUE)
    """)
    # Verify all source rows were written before marking the dataset reusable.
    check_glob = (bucket_root / 'bucket=*' / '*.parquet').as_posix().replace("'", "''")
    partitioned_rows = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{check_glob}', hive_partitioning=false)"
    ).fetchone()[0]
    if partitioned_rows != observed[0]:
        raise RuntimeError(f'Daily partitions contain {partitioned_rows:,} rows, '
                           f'expected {observed[0]:,}; cannot continue.')
    # COPY must complete and row counts must match before READY is written.
    ready_path.write_text(json.dumps(source_info, indent=2))
    print('Narrow daily partitions written successfully.', flush=True)
else:
    check_glob = (bucket_root / 'bucket=*' / '*.parquet').as_posix().replace("'", "''")
    partitioned_rows = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{check_glob}', hive_partitioning=false)"
    ).fetchone()[0]
    if partitioned_rows != observed[0]:
        raise RuntimeError(f'Resumed daily partitions have {partitioned_rows:,} rows '
                           f'instead of {observed[0]:,}; cannot safely resume.')
    print('RESUME: reusing existing verified daily Parquet partitions.', flush=True)

if not valid_partition_store:
    con.execute('DROP TABLE IF EXISTS daily_frequency_profiles')
    con.execute('DROP TABLE IF EXISTS daily_bucket_completed')

con.execute('''CREATE TABLE IF NOT EXISTS daily_frequency_profiles AS
    SELECT person_id, CAST(NULL AS DOUBLE) AS active_day_txn_p95,
           CAST(NULL AS BIGINT) AS max_day_txn_count,
           CAST(NULL AS DOUBLE) AS active_day_txn_std
    FROM transaction_features WHERE FALSE''')
con.execute('''CREATE TABLE IF NOT EXISTS daily_bucket_completed
               (bucket INTEGER PRIMARY KEY)''')
finished = {int(row[0]) for row in con.execute(
    'SELECT bucket FROM daily_bucket_completed').fetchall()}
if valid_partition_store and not finished:
    # No earlier progress is recorded, so start from an empty result table.
    con.execute('DELETE FROM daily_frequency_profiles')

for bucket in range(args.daily_buckets):
    if bucket in finished:
        continue
    partition_files = sorted((bucket_root / f'bucket={bucket}').glob('*.parquet'))
    if not partition_files:
        # A partition may be empty for a small dataset.
        con.execute('INSERT INTO daily_bucket_completed VALUES (?)', [bucket])
        continue
    parquet_pattern = (bucket_root / f'bucket={bucket}' / '*.parquet')
    escaped_pattern = parquet_pattern.as_posix().replace("'", "''")
    # Atomic data+checkpoint insert: a restart never doubles a bucket.
    con.begin()
    try:
        con.execute(f"""
            INSERT INTO daily_frequency_profiles
            WITH daily AS (
                SELECT person_id, day_key, COUNT(*) AS n
                FROM read_parquet('{escaped_pattern}', hive_partitioning=false)
                GROUP BY person_id, day_key
            )
            SELECT person_id,
                   QUANTILE_CONT(CAST(n AS DOUBLE), 0.95),
                   MAX(n), STDDEV_POP(CAST(n AS DOUBLE))
            FROM daily GROUP BY person_id
        """)
        con.execute('INSERT INTO daily_bucket_completed VALUES (?)', [bucket])
        con.commit()
    except Exception:
        con.rollback()
        raise
    if (bucket + 1) % 8 == 0 or bucket == args.daily_buckets - 1:
        print(f'Daily frequency buckets complete: {bucket+1}/{args.daily_buckets}',
              flush=True)

profiled = con.execute('SELECT COUNT(*) FROM daily_frequency_profiles').fetchone()[0]
expected = con.execute('SELECT COUNT(*) FROM transaction_features').fetchone()[0]
if profiled != expected:
    raise RuntimeError(f'Expected {expected:,} customer daily frequency profiles, '
                       f'got {profiled:,}. Check daily bucket results.')
print(f'Completed exact daily p95/max/std for {profiled:,} customers.', flush=True)
# A genuine *observed* annual frequency is only possible when a complete
# calendar year is inside the training interval. Otherwise the existing
# annualized N/D * 365 estimate is retained, but tagged as an estimate.
con.execute(f"""
CREATE OR REPLACE TABLE complete_years AS
SELECT CAST(y AS INTEGER) AS yr
FROM range(YEAR(DATE '{start_day}'), YEAR(DATE '{end_day}')+1) t(y)
WHERE MAKE_DATE(CAST(y AS INTEGER),1,1) >= DATE '{start_day}'
  AND MAKE_DATE(CAST(y AS INTEGER),12,31) <= DATE '{end_day}'
""")
full_years = con.execute('SELECT COUNT(*) FROM complete_years').fetchone()[0]
if full_years:
    con.execute("""
    CREATE OR REPLACE TABLE annual_frequency_profiles AS
    WITH yearly AS (
        SELECT person_id, YEAR(CAST(timestamp AS TIMESTAMP)) AS yr, COUNT(*) AS n
        FROM transactions GROUP BY 1,2
    ), annual_observations AS (
        SELECT p.person_id, y.yr, COALESCE(t.n,0) AS count_year
        FROM persons p CROSS JOIN complete_years y
        LEFT JOIN yearly t ON CAST(t.person_id AS VARCHAR)=CAST(p.person_id AS VARCHAR)
             AND t.yr=y.yr
    )
    SELECT person_id, MEDIAN(CAST(count_year AS DOUBLE)) AS observed_annual_txn_count
    FROM annual_observations GROUP BY 1
    """)
else:
    con.execute("""CREATE OR REPLACE TABLE annual_frequency_profiles AS
                   SELECT person_id, CAST(NULL AS DOUBLE) observed_annual_txn_count
                   FROM persons""")
print(f"Frequency profile calendar: {OBSERVED_DAYS} observed days; "
      f"{full_years} complete calendar years.")

# ============================================================
# STEP D — DOMINANT TRANSACTION CURRENCY
# ============================================================

print("Calculating dominant transaction currency...")

con.execute("""
CREATE OR REPLACE TABLE dominant_currency AS
WITH counts AS (
    SELECT
        person_id,
        original_currency,
        COUNT(*) AS frequency
    FROM transactions
    WHERE original_currency IS NOT NULL
    GROUP BY person_id, original_currency
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY person_id
            ORDER BY frequency DESC, original_currency
        ) AS rn
    FROM counts
)
SELECT
    person_id,
    original_currency AS dominant_currency
FROM ranked
WHERE rn = 1
""")

# ============================================================
# STEP E — DOMINANT TRANSACTION TYPE
# ============================================================

print("Calculating dominant transaction type...")

con.execute("""
CREATE OR REPLACE TABLE dominant_type AS
WITH counts AS (
    SELECT
        person_id,
        transaction_type,
        COUNT(*) AS frequency
    FROM transactions
    WHERE transaction_type IS NOT NULL
    GROUP BY person_id, transaction_type
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY person_id
            ORDER BY frequency DESC, transaction_type
        ) AS rn
    FROM counts
)
SELECT
    person_id,
    transaction_type AS dominant_transaction_type
FROM ranked
WHERE rn = 1
""")

# ============================================================
# STEP F — INTERNATIONAL TRANSACTION FEATURES
# ============================================================

print("Aggregating international transfers...")

# Use the transaction_id to retrieve the existing USD value.
# This avoids converting source_amount using an unrelated
# or current-day exchange rate.

con.execute("""
CREATE OR REPLACE TABLE international_features AS
WITH fx_transactions AS (
    SELECT
        i.person_id,
        i.transaction_id,
        i.destination_currency,
        i.transaction_purpose,
        i.provider_id,
        t.amount_usd
    FROM international i
    INNER JOIN transactions t
        ON i.transaction_id = t.transaction_id
)
SELECT
    person_id,

    COUNT(*) AS cross_currency_txn_count,

    SUM(amount_usd) AS total_cross_currency_amount_usd,

    AVG(amount_usd) AS avg_cross_currency_amount_usd,

    COUNT(DISTINCT destination_currency)
        AS num_destination_currencies,

    COUNT(DISTINCT provider_id)
        AS num_payment_providers,

    ARG_MAX(
        destination_currency,
        transaction_id
    ) AS last_destination_currency

FROM fx_transactions
GROUP BY person_id
""")

# ============================================================
# STEP G — INTERNATIONAL CATEGORICAL PREFERENCES
# ============================================================

print("Calculating international preferences...")

con.execute("""
CREATE OR REPLACE TABLE international_preferences AS
WITH currency_counts AS (
    SELECT
        i.person_id,
        i.destination_currency AS category,
        COUNT(*) AS n
    FROM international i JOIN transactions t ON i.transaction_id = t.transaction_id
    WHERE i.destination_currency IS NOT NULL
    GROUP BY i.person_id, i.destination_currency
),
purpose_counts AS (
    SELECT
        i.person_id,
        i.transaction_purpose AS category,
        COUNT(*) AS n
    FROM international i JOIN transactions t ON i.transaction_id = t.transaction_id
    WHERE i.transaction_purpose IS NOT NULL
    GROUP BY i.person_id, i.transaction_purpose
),
provider_counts AS (
    SELECT
        i.person_id,
        i.provider_id AS category,
        COUNT(*) AS n
    FROM international i JOIN transactions t ON i.transaction_id = t.transaction_id
    WHERE i.provider_id IS NOT NULL
    GROUP BY i.person_id, i.provider_id
),
all_preferences AS (
    SELECT
        person_id,
        'currency' AS preference_type,
        category,
        n
    FROM currency_counts

    UNION ALL

    SELECT
        person_id,
        'purpose',
        category,
        n
    FROM purpose_counts

    UNION ALL

    SELECT
        person_id,
        'provider',
        category,
        n
    FROM provider_counts
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY person_id, preference_type
            ORDER BY n DESC, category
        ) AS rn
    FROM all_preferences
)
SELECT
    person_id,

    MAX(category) FILTER (
        WHERE preference_type = 'currency'
    ) AS dominant_destination_currency,

    MAX(category) FILTER (
        WHERE preference_type = 'purpose'
    ) AS dominant_cross_currency_purpose,

    MAX(category) FILTER (
        WHERE preference_type = 'provider'
    ) AS dominant_provider_id

FROM ranked
WHERE rn = 1
GROUP BY person_id
""")

# ============================================================
# STEP H — CONSOLIDATED CUSTOMER FEATURES
# ============================================================

print("Building consolidated customer profiles...")

con.execute(f"""
CREATE OR REPLACE TABLE customer_clustering_features AS
SELECT
    p.person_id,

    p.passport_country,
    p.residence_country,
    p.residence_status,
    p.primary_currency,
    p.age,
    p.occupation_category,

    p.monthly_income_usd_reference,

    p.monthly_income_usd_reference * 12
        AS annual_income_usd,

    c.credit_score_simulated AS credit_score,

    COALESCE(
        b.num_bank_accounts, 0
    ) AS num_bank_accounts,

    COALESCE(
        ca.num_credit_cards, 0
    ) AS num_credit_cards,

    cr.total_credit_limit_usd,
    cr.total_outstanding_usd,
    cr.credit_utilization_ratio,

    COALESCE(t.total_transactions, 0)
        AS total_transactions,

    COALESCE(t.avg_daily_txn_count, 0)
        AS avg_daily_txn_count,

    COALESCE(mf.typical_monthly_txn_count, t.avg_monthly_txn_count, 0)
        AS avg_monthly_txn_count,

    COALESCE(mf.monthly_txn_std, 0) AS monthly_txn_std,
    COALESCE(mf.monthly_txn_p95, 0) AS monthly_txn_p95,
    COALESCE(mf.observed_comparable_months, 0) AS observed_comparable_months,
    COALESCE(df.active_day_txn_p95, 0) AS active_day_txn_p95,
    COALESCE(df.max_day_txn_count, 0) AS max_day_txn_count,
    COALESCE(df.active_day_txn_std, 0) AS active_day_txn_std,

    COALESCE(t.annualized_txn_count, 0)
        AS annualized_txn_count,
    COALESCE(yf.observed_annual_txn_count, t.annualized_txn_count, 0)
        AS usual_annual_txn_count,
    CASE WHEN yf.observed_annual_txn_count IS NOT NULL THEN 0 ELSE 1 END
        AS annual_frequency_is_estimated,

    COALESCE(t.total_credit_expense_usd, 0)
        AS total_credit_expense_usd,

    COALESCE(t.avg_daily_credit_expense_usd, 0)
        AS avg_daily_credit_expense_usd,

    COALESCE(t.avg_monthly_credit_expense_usd, 0)
        AS avg_monthly_credit_expense_usd,

    COALESCE(t.annualized_credit_expense_usd, 0)
        AS annualized_credit_expense_usd,
    COALESCE(t.annualized_credit_expense_usd, 0)
        AS usual_annual_credit_expense_usd,

    COALESCE(t.avg_credit_purchase_amount_usd, 0)
        AS avg_credit_purchase_amount_usd,

    COALESCE(t.credit_purchase_count, 0)
        AS credit_purchase_count,

    COALESCE(t.active_transaction_days, 0)
        AS active_transaction_days,

    COALESCE(t.active_transaction_days, 0) * 1.0
        / {OBSERVED_DAYS}
        AS active_transaction_days_ratio,

    COALESCE(dc.dominant_currency, '__UNKNOWN__') AS dominant_currency,
    COALESCE(dt.dominant_transaction_type, '__UNKNOWN__') AS dominant_transaction_type,

    COALESCE(cr.total_credit_limit_usd
        / NULLIF(COALESCE(t.annualized_credit_expense_usd, 0), 0), 0)
        AS credit_limit_to_expense_ratio,

    COALESCE(t.annualized_credit_expense_usd, 0)
        / NULLIF(
            p.monthly_income_usd_reference * 12,
            0
        ) AS credit_expense_to_income_ratio,

    CASE
        WHEN COALESCE(i.cross_currency_txn_count, 0) > 0
        THEN 1
        ELSE 0
    END AS has_cross_currency_txn,

    COALESCE(i.cross_currency_txn_count, 0)
        AS cross_currency_txn_count,
    COALESCE(i.cross_currency_txn_count, 0) * {DAYS_PER_YEAR}
        / ({OBSERVED_DAYS} * {MONTHS_PER_YEAR})
        AS cross_currency_monthly_frequency,

    COALESCE(i.total_cross_currency_amount_usd, 0)
        AS total_cross_currency_amount_usd,

    COALESCE(i.avg_cross_currency_amount_usd, 0)
        AS avg_cross_currency_amount_usd,

    COALESCE(i.num_destination_currencies, 0)
        AS num_destination_currencies,

    COALESCE(i.num_payment_providers, 0)
        AS num_payment_providers,

    COALESCE(i.cross_currency_txn_count, 0) * 1.0
        / NULLIF(COALESCE(t.total_transactions, 0), 0)
        AS cross_currency_txn_ratio,

    COALESCE(ip.dominant_destination_currency, '__NO_FX__') AS dominant_destination_currency,
    COALESCE(ip.dominant_cross_currency_purpose, '__NO_FX__') AS dominant_cross_currency_purpose,
    COALESCE(ip.dominant_provider_id, '__NO_FX__') AS dominant_provider_id

FROM persons p

LEFT JOIN customers c
    ON p.person_id = c.person_id

LEFT JOIN credit cr
    ON p.person_id = cr.person_id

LEFT JOIN bank_features b
    ON p.person_id = b.person_id

LEFT JOIN card_features ca
    ON p.person_id = ca.person_id

LEFT JOIN transaction_features t
    ON p.person_id = t.person_id
LEFT JOIN monthly_frequency_profiles mf
    ON p.person_id = mf.person_id
LEFT JOIN daily_frequency_profiles df
    ON p.person_id = df.person_id
LEFT JOIN annual_frequency_profiles yf
    ON p.person_id = yf.person_id

LEFT JOIN dominant_currency dc
    ON p.person_id = dc.person_id

LEFT JOIN dominant_type dt
    ON p.person_id = dt.person_id

LEFT JOIN international_features i
    ON p.person_id = i.person_id

LEFT JOIN international_preferences ip
    ON p.person_id = ip.person_id
""")

# ============================================================
# STEP I — EXPORT
# ============================================================

output_path = (
    OUTPUT_DIR / "customer_clustering_features.parquet"
).resolve().as_posix().replace("'", "''")

con.execute(f"""
COPY customer_clustering_features
TO '{output_path}'
(FORMAT PARQUET, COMPRESSION ZSTD)
""")

# ============================================================
# STEP J — VALIDATE OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 60)

summary = con.execute("""
SELECT
    COUNT(*) AS total_customers,
    COUNT(DISTINCT person_id) AS unique_persons,
    SUM(has_cross_currency_txn)
        AS international_customers,
    SUM(total_transactions)
        AS total_transactions,
    SUM(cross_currency_txn_count)
        AS international_transactions
FROM customer_clustering_features
""").fetchdf()

print(summary.to_string(index=False))

print("\nOutput:", output_path)

print(
    f"Execution time: "
    f"{(time.time() - start) / 60:.2f} minutes"
)

(OUTPUT_DIR / 'training_window.json').write_text(json.dumps({
    'training_mode': 'explicit_cutoff' if args.train_cutoff is not None else 'separate_training_file',
    'train_cutoff_exclusive': args.train_cutoff,
    'source_transactions': str((DATA_DIR / 'synthetic_transactions.csv').resolve()),
    'training_transaction_count': int(observed[0]),
    'history_start_timestamp': observed[2].isoformat(sep=' '),
    'history_end_timestamp': observed[3].isoformat(sep=' '),
    'start_date': str(observed[2].date()),
    'end_date': str(observed[3].date()),
    'observed_days': OBSERVED_DAYS,
    'complete_calendar_years': int(full_years),
    'daily_frequency_definition': 'all-calendar-day mean; active-day p95/burstiness retained separately',
    'monthly_frequency_definition': 'median calendar-month count normalized for observed days; zero months included; short partial months excluded',
    'annual_frequency_definition': 'median full calendar-year count when available, otherwise annualized N/observed_days * 365 estimate',
    'note': 'Full separate training CSV is used when cutoff is omitted. '
            'Annual frequency and credit expense are ANNUALIZED estimates if span < 365 days.'
}, indent=2))
con.close()
