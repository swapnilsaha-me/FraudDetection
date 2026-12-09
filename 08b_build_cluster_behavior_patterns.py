#!/usr/bin/env python3
"""Build transaction PATTERNS for each already-fitted customer-behavior cluster.

Source data is the SAME historical training CSV used for customer profiles.
An optional cutoff is applied only when the training source needs time filtering.
The existing one-cluster-per-customer assignment is NOT re-estimated. Patterns comprise a JOINT categorical tuple
(type, original currency, FX destination/purpose/provider) plus a learned
amount envelope. Daily/monthly/yearly cluster activity reference envelopes
are exported separately. No anomaly labels or customer feedback are used.

Output: cluster_transaction_patterns.parquet, cluster_period_limits.parquet,
customer_period_seed.parquet and pattern_catalog_metadata.json.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sqlpath(path: Path):
    return str(path.resolve()).replace("'", "''")


def table_expression(path: Path):
    if path.suffix.lower() == '.parquet':
        return f"read_parquet('{sqlpath(path)}')"
    if path.suffix.lower() == '.csv':
        return f"read_csv_auto('{sqlpath(path)}', header=true)"
    raise ValueError(f'Expected CSV/Parquet source: {path}')


def main():
    import duckdb
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history', type=Path, required=True)
    p.add_argument('--assignments', type=Path, default=Path('feature_clustering_results/hamerly_results/customer_cluster_assignments.csv'))
    p.add_argument('--profiles', type=Path, default=Path('feature_clustering_results/customer_clustering_features.parquet'))
    p.add_argument('--international', type=Path, help='Optional synthetic_international_transfers.csv for FX purpose/provider')
    p.add_argument('--train-cutoff', default=None,
                   help='OPTIONAL exclusive cutoff; must match 03 if supplied. '
                        'Omit when using a separate training CSV.')
    p.add_argument('--out-dir', type=Path, default=Path('feature_clustering_results/cluster_behavior'))
    p.add_argument('--min-support', type=int, default=20, help='Minimum observed transactions per joint pattern')
    p.add_argument('--min-customers', type=int, default=2, help='Distinct contributing customers for established pattern')
    p.add_argument('--amount-tail', type=float, default=0.005)
    p.add_argument('--period-upper-quantile', type=float, default=0.995)
    p.add_argument('--activity-hour-bin-width', type=int, default=4,
                   help='Hours per time-of-day bin for daily prefix reference (must divide 24)')
    p.add_argument('--min-activity-reference', type=int, default=30,
                   help='Minimum independent customer-period-bin observations for checking frequency')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--memory-limit', default='8GB')
    args = p.parse_args()
    if not (0 < args.amount_tail < .5 and .5 < args.period_upper_quantile < 1):
        p.error('Tail probability must be in (0,.5); period upper quantile in (.5,1)')
    if args.activity_hour_bin_width not in (1,2,3,4,6,8,12,24) or args.min_activity_reference<1:
        p.error('Hour bin width must divide 24; minimum activity reference must be positive')
    if args.min_support < 1 or args.min_customers < 1:
        p.error('Support thresholds must be positive')
    for file in (args.history, args.assignments, args.profiles):
        if not file.is_file():
            raise FileNotFoundError(file)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(args.out_dir / 'pattern_builder.duckdb'))
    con.execute(f'SET threads={args.threads}')
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    (args.out_dir / 'duckdb_temp').mkdir(exist_ok=True)
    con.execute(f"SET temp_directory='{sqlpath(args.out_dir/'duckdb_temp')}'")
    con.execute(f"CREATE OR REPLACE VIEW original_tx AS SELECT * FROM {table_expression(args.history)}")
    con.execute(f"CREATE OR REPLACE VIEW assigned AS SELECT CAST(person_id AS VARCHAR) person_id, CAST(cluster_id AS INTEGER) cluster_id FROM {table_expression(args.assignments)}")
    con.execute(f"CREATE OR REPLACE VIEW profiles AS SELECT * FROM {table_expression(args.profiles)}")
    duplicated = con.execute("SELECT COUNT(*)-COUNT(DISTINCT person_id) FROM assigned").fetchone()[0]
    if duplicated:
        raise ValueError(f'Customer-cluster assignments contain {duplicated} duplicate IDs')
    # The pattern catalog must be built on exactly the same training
    # transaction file/window as the fitted customer profiles, never on test.
    window_file = args.profiles.parent / 'training_window.json'
    if not window_file.is_file():
        raise FileNotFoundError(f'Missing training metadata {window_file}; rerun Script 03')
    window = json.loads(window_file.read_text())
    if window.get('source_transactions') is None:
        raise ValueError('Training metadata is from an older release. Rerun revised Script 03.')
    if Path(window['source_transactions']).resolve() != args.history.resolve():
        raise ValueError('Pattern builder --history differs from the training transactions used by Script 03')
    profile_cutoff = window.get('train_cutoff_exclusive')
    if profile_cutoff != args.train_cutoff:
        raise ValueError('Training cutoff mismatch: use identical --train-cutoff in Scripts 03 and 08b, or omit in both')
    if not window.get('history_end_timestamp'):
        raise ValueError('Training metadata lacks historical end timestamp; rerun Script 03')
    # When no explicit cutoff is provided, the last ACTUAL historical timestamp
    # anchors day/month/year seeding. This is not a second train/test split.
    from datetime import datetime, timezone
    if args.train_cutoff is not None:
        try:
            parsed = datetime.fromisoformat(args.train_cutoff.replace('Z', '+00:00'))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            cutoff_sql = parsed.isoformat(sep=' ')
        except ValueError as exc:
            p.error(f'Invalid --train-cutoff timestamp: {exc}')
        history_filter_sql = f"WHERE TRY_CAST(t.timestamp AS TIMESTAMP) < TIMESTAMP '{cutoff_sql}'"
        seed_anchor_sql = cutoff_sql
    else:
        history_filter_sql = ''  # FULL existing training file; no split or filtering
        seed_anchor_sql = window['history_end_timestamp']
    # Source profiles and pattern catalog use one identical history.
    if window['training_mode'] not in ('separate_training_file', 'explicit_cutoff'):
        raise ValueError('Unknown training mode in metadata; rerun Script 03')
    # If the source's transaction table lacks purpose/provider, use the
    # international transactions table keyed by transaction_id.
    source_cols = {r[0] for r in con.execute('DESCRIBE SELECT * FROM original_tx').fetchall()}
    int_cols = set()
    if args.international:
        if not args.international.is_file():
            raise FileNotFoundError(args.international)
        con.execute(f"CREATE OR REPLACE VIEW international AS SELECT * FROM {table_expression(args.international)}")
        int_cols = {r[0] for r in con.execute('DESCRIBE SELECT * FROM international').fetchall()}
    if not args.international and not {'transaction_purpose','payment_provider_id'}.issubset(source_cols) and not {'transaction_purpose','provider_id'}.issubset(source_cols):
        has_fx = con.execute("SELECT EXISTS(SELECT 1 FROM original_tx WHERE transaction_type='cross_currency_transfer')").fetchone()[0]
        if has_fx:
            raise ValueError('FX history requires --international <synthetic_international_transfers.csv> or purpose/provider columns in --history')
    if args.international and not {'transaction_purpose','provider_id','transaction_id'} <= int_cols:
        raise ValueError('International source requires transaction_id,transaction_purpose,provider_id')
    if args.international and {'transaction_purpose','provider_id','transaction_id'} <= int_cols:
        fx_join = 'LEFT JOIN international i ON CAST(i.transaction_id AS VARCHAR) = CAST(t.transaction_id AS VARCHAR)'
        purpose = "i.transaction_purpose"
        medium = 'i.provider_id'
    else:
        fx_join = ''
        purpose = 't.transaction_purpose' if 'transaction_purpose' in source_cols else 'NULL'
        medium = ('t.payment_provider_id' if 'payment_provider_id' in source_cols else
                  't.provider_id' if 'provider_id' in source_cols else 'NULL')
    # Retain original FX destination currency. Missing context is explicitly
    # __MISSING__, never silently assumed to be a normal transfer pattern.
    con.execute(f"""
    CREATE OR REPLACE VIEW historical_joined AS
    SELECT a.cluster_id, CAST(t.person_id AS VARCHAR) person_id,
           CAST(t.timestamp AS TIMESTAMP) event_timestamp,
           LOWER(TRIM(CAST(t.transaction_type AS VARCHAR))) AS transaction_type,
           UPPER(TRIM(CAST(t.original_currency AS VARCHAR))) AS original_currency,
           CASE WHEN t.transaction_type='cross_currency_transfer'
                THEN UPPER(COALESCE(NULLIF(TRIM(CAST(t.receiving_currency AS VARCHAR)),''),'__MISSING__'))
                ELSE '__NA__' END AS receiving_currency,
           CASE WHEN t.transaction_type='cross_currency_transfer'
                THEN LOWER(COALESCE(NULLIF(TRIM(CAST({purpose} AS VARCHAR)),''),'__MISSING__'))
                ELSE '__NA__' END AS transaction_purpose,
           CASE WHEN t.transaction_type='cross_currency_transfer'
                THEN LOWER(COALESCE(NULLIF(TRIM(CAST({medium} AS VARCHAR)),''),'__MISSING__'))
                ELSE '__NA__' END AS payment_medium,
           CAST(t.amount_usd AS DOUBLE) AS amount_usd
    FROM original_tx t
    INNER JOIN assigned a ON a.person_id=CAST(t.person_id AS VARCHAR)
    {fx_join}
    {history_filter_sql}
    """)
    # Scan the original very large CSV(s) and perform the joins ONCE, then
    # reuse a compressed columnar stage for the multiple group-by operations.
    stage_path = args.out_dir / '_joined_historical_stage.parquet'
    for generated in ('_joined_historical_stage.parquet',
                      'cluster_transaction_patterns.parquet',
                      'cluster_period_limits.parquet', 'customer_period_seed.parquet',
                      'cluster_aligned_activity_limits.parquet'):
        (args.out_dir / generated).unlink(missing_ok=True)
    con.execute(f"COPY (SELECT * FROM historical_joined) TO '{sqlpath(stage_path)}' "
                "(FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute(f"CREATE OR REPLACE VIEW historical_joined AS SELECT * FROM read_parquet('{sqlpath(stage_path)}')")
    # Fail if the cluster join silently dropped historical transactions or
    # duplicated them (for example due to duplicate FX transaction_id rows).
    catalog_history_count = con.execute('SELECT COUNT(*) FROM historical_joined').fetchone()[0]
    expected_history_count = int(window['training_transaction_count'])
    if catalog_history_count != expected_history_count:
        raise ValueError(f'Pattern catalog history has {catalog_history_count:,} rows but '
                         f'Script 03 fitted {expected_history_count:,} historical rows; '
                         'check customer assignments, transaction IDs and FX joins')
    bad = con.execute('''SELECT COUNT(*) FROM historical_joined WHERE amount_usd IS NULL
                   OR NOT isfinite(amount_usd) OR amount_usd<0
                   OR transaction_type IS NULL OR original_currency IS NULL''').fetchone()[0]
    if bad:
        raise ValueError(f'{bad} invalid historical transactions; correct data before building patterns')
    p_low, p_high = args.amount_tail, 1 - args.amount_tail
    con.execute(f"""
    COPY (
      SELECT cluster_id, transaction_type, original_currency,
             receiving_currency, transaction_purpose, payment_medium,
             COUNT(*) AS transaction_count, COUNT(DISTINCT person_id) AS customer_count,
             approx_quantile(amount_usd, {p_low}) AS amount_lower_usd,
             approx_quantile(amount_usd, {p_high}) AS amount_upper_usd,
             MIN(amount_usd) AS amount_observed_min_usd,
             MAX(amount_usd) AS amount_observed_max_usd
      FROM historical_joined
      GROUP BY ALL
    ) TO '{sqlpath(args.out_dir/'cluster_transaction_patterns.parquet')}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    upper = args.period_upper_quantile
    # The daily/monthly envelopes are computed across customer-period totals.
    # They measure ACTIVITY (not the average per transaction). Empty periods
    # aren't represented; therefore we use upper bounds only.
    limits = []
    for grain in ('day', 'month'):
        con.execute(f"""
        CREATE OR REPLACE TEMP TABLE period_{grain} AS
        SELECT cluster_id, person_id, DATE_TRUNC('{grain}',event_timestamp) period_key,
               COUNT(*) AS tx_count,
               COUNT(*) FILTER (WHERE transaction_type='cross_currency_transfer') AS fx_count,
               SUM(CASE WHEN transaction_type='card_purchase' THEN amount_usd ELSE 0 END) credit_expense
        FROM historical_joined GROUP BY 1,2,3
        """)
        frame = con.execute(f"""
        SELECT cluster_id, '{grain}' AS grain, COUNT(*) AS period_observations,
               approx_quantile(CAST(tx_count AS DOUBLE), {upper}) AS count_upper,
               approx_quantile(CAST(fx_count AS DOUBLE), {upper}) AS fx_count_upper,
               approx_quantile(CAST(credit_expense AS DOUBLE), {upper}) AS credit_expense_upper
        FROM period_{grain} GROUP BY 1
        """).fetchdf()
        limits.append(frame)
    # Full annual histories may be unavailable: use the annualized customer
    # profile estimates and label them as estimated, NOT actual calendar year.
    frame = con.execute(f"""
       SELECT a.cluster_id, 'year' AS grain, COUNT(*) AS period_observations,
              approx_quantile(CAST(p.usual_annual_txn_count AS DOUBLE), {upper}) AS count_upper,
              approx_quantile(CAST(p.cross_currency_monthly_frequency*12 AS DOUBLE), {upper}) AS fx_count_upper,
              approx_quantile(CAST(p.usual_annual_credit_expense_usd AS DOUBLE), {upper}) AS credit_expense_upper
       FROM profiles p JOIN assigned a ON CAST(p.person_id AS VARCHAR)=a.person_id
       GROUP BY 1
    """).fetchdf()
    limits.append(frame)
    import pandas as pd
    pd.concat(limits, ignore_index=True).to_parquet(args.out_dir / 'cluster_period_limits.parquet', index=False)
    # Seed ONLY the latest training day/month/year: prior history can matter
    # to incoming within-period counts but may not include future observations.
    # Use an explicitly selected cutoff or, by default, actual training end.
    con.execute(f"""
    COPY (
        SELECT person_id, 'day' AS grain, CAST(period_key AS VARCHAR) period_key,
               SUM(tx_count)::BIGINT AS tx_count, SUM(fx_count)::BIGINT AS fx_count,
               SUM(credit_expense) AS credit_expense
        FROM period_day WHERE period_key=DATE_TRUNC('day',TIMESTAMP '{seed_anchor_sql}')
        GROUP BY person_id,period_key
        UNION ALL
        SELECT person_id, 'month', CAST(period_key AS VARCHAR),
               SUM(tx_count)::BIGINT, SUM(fx_count)::BIGINT, SUM(credit_expense)
        FROM period_month WHERE period_key=DATE_TRUNC('month',TIMESTAMP '{seed_anchor_sql}')
        GROUP BY person_id,period_key
        UNION ALL
        SELECT person_id, 'year', CAST(DATE_TRUNC('year',event_timestamp) AS VARCHAR),
               COUNT(*)::BIGINT,
               COUNT(*) FILTER (WHERE transaction_type='cross_currency_transfer')::BIGINT,
               SUM(CASE WHEN transaction_type='card_purchase' THEN amount_usd ELSE 0 END)
        FROM historical_joined
        WHERE event_timestamp>=DATE_TRUNC('year',TIMESTAMP '{seed_anchor_sql}')
        GROUP BY 1,3
    ) TO '{sqlpath(args.out_dir/'customer_period_seed.parquet')}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    # ==============================================================
    # COMPARABLE, TIME-ALIGNED ACTIVITY REFERENCES (V4)
    # ==============================================================
    # Historical prefixes are grouped at the SAME day/hour bin, or
    # month/day-of-month phase, used by online inference. Transaction count,
    # FX count, and card expenditure keep separate upper distributions.
    # No evaluated/testing transactions or labels enter these catalogs.
    # A 4-hour bin, for example, compares accumulated activity by 00-03,
    # 04-07 etc. rather than a 09:00 partial day to a complete historical day.
    # Missing bins/low reference support mean "cannot evaluate frequency";
    # they never imply unusual activity.
    bin_hours = args.activity_hour_bin_width
    con.execute(f"""
      CREATE OR REPLACE TEMP TABLE hourly_activity AS
      SELECT cluster_id, person_id,
             CAST(DATE_TRUNC('day',event_timestamp) AS DATE) day_key,
             CAST(FLOOR(HOUR(event_timestamp)/{bin_hours}) AS INTEGER) phase,
             COUNT(*)::DOUBLE AS tx_count,
             COUNT(*) FILTER (WHERE transaction_type='cross_currency_transfer')::DOUBLE AS fx_count,
             SUM(CASE WHEN transaction_type='card_purchase' THEN amount_usd ELSE 0 END)::DOUBLE AS credit_expense
      FROM historical_joined GROUP BY ALL
    """)
    con.execute("""
      CREATE OR REPLACE TEMP TABLE daily_prefix AS
      SELECT cluster_id, person_id, day_key, phase,
             SUM(tx_count) OVER w AS tx_count,
             SUM(fx_count) OVER w AS fx_count,
             SUM(credit_expense) OVER w AS credit_expense
      FROM hourly_activity
      WINDOW w AS (PARTITION BY person_id,day_key ORDER BY phase
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
    """)
    con.execute("""
      CREATE OR REPLACE TEMP TABLE monthly_daily_activity AS
      SELECT cluster_id,person_id,
             CAST(DATE_TRUNC('month',day_key) AS DATE) month_key,
             DAY(day_key)::INTEGER AS phase,
             SUM(tx_count) AS tx_count,
             SUM(fx_count) AS fx_count,
             SUM(credit_expense) AS credit_expense
      FROM hourly_activity GROUP BY ALL
    """)
    con.execute("""
      CREATE OR REPLACE TEMP TABLE monthly_prefix AS
      SELECT cluster_id, person_id, month_key, phase,
             SUM(tx_count) OVER w AS tx_count,
             SUM(fx_count) OVER w AS fx_count,
             SUM(credit_expense) OVER w AS credit_expense
      FROM monthly_daily_activity
      WINDOW w AS (PARTITION BY person_id,month_key ORDER BY phase
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
    """)
    # Annual reference requires at least one COMPLETE calendar year in the
    # historical window. Never compare a 165-day annualization to real 365-day
    # test activity. Only full-year customer prefixes are represented.
    complete_years = int(window.get('complete_calendar_years',0))
    year_reference = ''
    if complete_years:
        con.execute(f"""
          CREATE OR REPLACE TEMP TABLE yearly_prefix AS
          WITH by_day AS (
            SELECT cluster_id,person_id,YEAR(day_key) AS period_year,
                   DAYOFYEAR(day_key)::INTEGER AS phase,
                   SUM(tx_count) AS tx_count,
                   SUM(fx_count) AS fx_count,
                   SUM(credit_expense) AS credit_expense
            FROM hourly_activity
            WHERE YEAR(day_key) IN (
                SELECT YEAR(yr) FROM (
                    SELECT MAKE_DATE(CAST(y AS INTEGER),1,1) yr
                    FROM range(YEAR(DATE '{window['start_date']}'),YEAR(DATE '{window['end_date']}')+1) t(y)
                    WHERE MAKE_DATE(CAST(y AS INTEGER),1,1) >= DATE '{window['start_date']}'
                      AND MAKE_DATE(CAST(y AS INTEGER),12,31) <= DATE '{window['end_date']}'
                ) complete_calendar_years)
            GROUP BY ALL
          )
          SELECT cluster_id,person_id,period_year,phase,
                 SUM(tx_count) OVER w AS tx_count,
                 SUM(fx_count) OVER w AS fx_count,
                 SUM(credit_expense) OVER w AS credit_expense
          FROM by_day
          WINDOW w AS (PARTITION BY person_id,period_year ORDER BY phase
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        """)
        year_reference = "UNION ALL SELECT cluster_id, 'year' grain, phase, COUNT(*) reference_observations, approx_quantile(tx_count, " + str(upper) + ") count_upper, approx_quantile(fx_count, " + str(upper) + ") fx_count_upper, approx_quantile(credit_expense, " + str(upper) + ") credit_expense_upper FROM yearly_prefix GROUP BY 1,2,3"
    aligned_sql = f"""
       SELECT cluster_id, 'day' AS grain, phase, COUNT(*) reference_observations,
              approx_quantile(tx_count, {upper}) count_upper,
              approx_quantile(fx_count, {upper}) fx_count_upper,
              approx_quantile(credit_expense, {upper}) credit_expense_upper
       FROM daily_prefix GROUP BY 1,2,3
       UNION ALL
       SELECT cluster_id, 'month' AS grain, phase, COUNT(*) reference_observations,
              approx_quantile(tx_count, {upper}) count_upper,
              approx_quantile(fx_count, {upper}) fx_count_upper,
              approx_quantile(credit_expense, {upper}) credit_expense_upper
       FROM monthly_prefix GROUP BY 1,2,3
       {year_reference}
    """
    con.execute(f"COPY ({aligned_sql}) TO '{sqlpath(args.out_dir/'cluster_aligned_activity_limits.parquet')}' "
                "(FORMAT PARQUET, COMPRESSION ZSTD)")
    # Duration of the input history must be known to the inference system;
    # incomplete years are deliberately unsupported for annual rejection.
    patterns = con.execute(f"SELECT COUNT(*) FROM read_parquet('{sqlpath(args.out_dir/'cluster_transaction_patterns.parquet')}')").fetchone()[0]
    metadata = {'method':'fixed_customer_cluster_joint_transaction_pattern_match_v4',
                'training_mode':window['training_mode'],
                'train_cutoff_exclusive':args.train_cutoff,
                'history_end_timestamp':window['history_end_timestamp'],
                'history_start_timestamp':window['history_start_timestamp'],
                'source_transactions':window['source_transactions'],
                'history':str(args.history.resolve()), 'assignments':str(args.assignments.resolve()),
                'assignments_sha256':sha256(args.assignments),
                'profiles_sha256':sha256(args.profiles),
                'min_support':args.min_support, 'min_customers':args.min_customers,
                'amount_tail':args.amount_tail, 'period_upper_quantile':upper,
                'aligned_hour_bin_width':bin_hours,
                'min_activity_reference':args.min_activity_reference,
                'complete_calendar_years':complete_years,
                'aligned_activity_catalog':'cluster_aligned_activity_limits.parquet',
                'joint_pattern_groups':patterns,
                'catalog_history_transactions':catalog_history_count,
                'pattern_dimensions':['transaction_type','original_currency','receiving_currency','transaction_purpose','payment_medium'],
                'caveat':'Reference quantiles are unsupervised and must be validated on a separate chronological development set.'}
    (args.out_dir / 'pattern_catalog_metadata.json').write_text(json.dumps(metadata, indent=2))
    con.close()
    # The raw SQL join stage is temporary; retain final compact catalogs only.
    stage_path.unlink(missing_ok=True)
    print(json.dumps(metadata, indent=2))

if __name__ == '__main__':
    main()
