"""Module 01: overview. Each figure is an independent function."""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def figure_f01(ctx):
    names = sorted(ctx.available.intersection(set(__import__('viz_common').FILES)))
    if not names:
        return
    from pathlib import Path
    import pandas as pd
    # Plot schema inventory; detailed foreign keys are documented in simulator.
    ctx.run(module='module01',figure='F01',title='Generated dataset file inventory',
            requires=['synthetic_persons'],
            sql="SELECT 'Persons' category, 1 value UNION ALL SELECT 'Customer profiles',1 UNION ALL SELECT 'Institutions',1 UNION ALL SELECT 'Institution customers',1 UNION ALL SELECT 'Bank accounts',1 UNION ALL SELECT 'Credit cards',1 UNION ALL SELECT 'Payment providers',1 UNION ALL SELECT 'Provider customers',1 UNION ALL SELECT 'Transactions',1 UNION ALL SELECT 'International transfers',1 UNION ALL SELECT 'Credit profiles',1",
            chart='schema',x='category',y='value')

def figure_f02(ctx):
    ctx.run(module='module01',figure='F02',title='Persons by passport country',requires=['synthetic_persons'],sql='SELECT passport_country category,COUNT(*) value FROM synthetic_persons GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f03(ctx):
    ctx.run(module='module01',figure='F03',title='Residence status',requires=['synthetic_persons'],sql='SELECT residence_status category,COUNT(*) value FROM synthetic_persons GROUP BY 1',chart='pie',x='category',y='value',hue=None)

def figure_f04(ctx):
    ctx.run(module='module01',figure='F04',title='Residence and cross-currency participation',requires=['synthetic_persons'],sql="SELECT residence_status || ' / FX=' || CAST(cross_currency_enabled AS VARCHAR) category,COUNT(*) value FROM synthetic_persons GROUP BY 1 ORDER BY 1",chart='bar',x='category',y='value',hue=None)

def figure_f05(ctx):
    """
    F05: Missing values in all customer profile attributes.
    """

    if not ctx.has("synthetic_customer_profiles"):
        print("F05 skipped: synthetic_customer_profiles.csv not found.")
        return

    # Get all column names
    columns = ctx.query(
        "DESCRIBE synthetic_customer_profiles"
    )["column_name"].tolist()

    # Calculate missing values for every column
    queries = []

    for col in columns:
        safe_col = col.replace('"', '""')

        queries.append(
            f"""
            SELECT
                '{col}' AS category,
                COUNT(*) FILTER (
                    WHERE "{safe_col}" IS NULL
                ) AS value
            FROM synthetic_customer_profiles
            """
        )

    sql = " UNION ALL ".join(queries)

    # Generate figure using existing visualization framework
    ctx.run(
        module="module01",
        figure="F05",
        title="Missing Values in Customer Profiles",
        requires=["synthetic_customer_profiles"],
        sql=sql,
        chart="barh",
        x="category",
        y="value",
        xlabel="Number of Missing Values",
        ylabel="Customer Profile Attributes"
    )
def run(ctx):
    figure_f01(ctx)
    figure_f02(ctx)
    figure_f03(ctx)
    figure_f04(ctx)
    figure_f05(ctx)
