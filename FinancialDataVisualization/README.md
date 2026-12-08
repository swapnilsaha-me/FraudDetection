# Synthetic Financial Dataset — Visualization Suite

**Entry point:** `DataVizualization.py`  
**Architecture:** 10 independent modules + `viz_common.py`  
**Output:** 73 numbered figures (F01–F73), corresponding summary CSVs, PNG/PDF plots, and interactive HTML Sankey diagrams.

## Install

```bash
cd FinancialDataVisualization
python -m pip install -r requirements.txt
```

## Run

Point `--data-dir` to the directory containing the 11 generated `synthetic_*.csv` files and optionally `tentative_daily_fx_rates.csv`.

```bash
python DataVizualization.py --data-dir /path/to/full_run --out /path/to/visualization_output
```

Run specific modules (for example, currency-wise, transaction-type-wise, and currency × type):

```bash
python DataVizualization.py --data-dir /path/to/full_run --modules 4 5 6
```

Modules:

1. Dataset overview (F01–F05)
2. Customer profiles (F06–F13)
3. Transaction patterns (F14–F23)
4. Currency analysis (F24–F33)
5. Transaction-type analysis (F34–F43)
6. Currency × transaction type (F44–F46)
7. Credit cards (F47–F53)
8. Bank accounts (F54–F61)
9. International transfers (F62–F67)
10. Credit relationships (F68–F73)

## Outputs

```
visualization_output/
  visualization.duckdb
  figure_index.csv
  run_summary.json
  module01/F01.png, F01.pdf, F01.csv, ...
  ...
  module04/F29.html   # interactive Sankey
  module09/F63.html   # interactive Sankey
```

**Important performance detail:** On the first transaction module, the program materializes `tx_daily`, `tx_person`, and a fixed-seed `tx_sample` in DuckDB. It then reuses them for subsequent figures. The first pass over 113 million transactions can take substantial time and disk space. Use a **new output directory when switching datasets**, because cached tables persist in the output database. Disk storage must accommodate these aggregates. Large joins in Modules 5/9/10 may take additional time.

**Memory:** DuckDB is configured with a 4 GB memory limit and four threads by default. Adjust `--threads` to match your machine. Use `--sample-size` to set the number of transaction sample rows for scatter/box plots. A few customer-level scatter plots use 30,000-row reservoir samples.

**Missing input files:** Figures depending on unavailable files are skipped, with an explanation in `figure_index.csv`. For example, the 1,000-person pilot ZIP contains only four of the eleven generated CSVs, so not all figures can run on that subset.

**Interpretation caveats:**
- `amount_usd` represents a **gross transaction amount**, not net spending or revenue. Salary, purchases, and card repayments must not be summed as net consumption.
- Bank-account balances and credit-card limits are in **local account/card currencies**; F60 restricts its scatter plot to USD-denominated accounts.
- Synthetic daily FX rates are **not actual historical market rates**.
- Cross-currency and cross-border are not equivalent concepts. F67 explicitly compares cross-currency transfer transactions with all other transactions.
- Credit scores are synthetic, not comparable to country-specific bureau ratings.
- The simulation contains no intentionally injected fraud labels.
- The synthetic dataset spans ~5.5 months; it cannot directly support complete 6-, 10-, or 12-month customer windows.
- Some figures are alternative views of the same aggregates, as requested. F01 is a **file inventory schematic**, not a formal ER diagram. F09 uses country medians rather than full box plots. F31 uses the **first available FX date** as an approximation for currency-pair USD values; for exact dated USD totals, join to transaction records by `transaction_id` and date.

## Programmatic use

```python
from viz_common import VizContext
from modules.module04_currencies import figure_f24, figure_f30
ctx = VizContext('/path/to/full_run', 'output')
ctx.prepare_tx()
figure_f24(ctx)
figure_f30(ctx)
ctx.finalize()
```

## Validation status

All 11 Python source files plus the shared helper and entry point have been syntax-compiled. The full suite has **not** been executed against the 113-million-row dataset in this environment; install DuckDB and run it against your complete output directory to validate actual SQL execution and chart outputs.
