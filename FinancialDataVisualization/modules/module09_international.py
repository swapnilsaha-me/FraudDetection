"""Module 09: international. Each figure is an independent function."""

def figure_f62(ctx):
    ctx.run(module='module09',figure='F62',title='International transfers by source country',requires=['synthetic_international_transfers'],sql='SELECT source_country category,COUNT(*) value FROM synthetic_international_transfers GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f63(ctx):
    ctx.run(module='module09',figure='F63',title='International country transaction corridors',
        requires=['synthetic_international_transfers'],
        sql="SELECT source_country AS source,destination_country AS target,COUNT(*) AS value FROM synthetic_international_transfers GROUP BY 1,2 ORDER BY 3 DESC LIMIT 40",
        chart='sankey',x='source',hue='target',y='value')

def figure_f64(ctx):
    ctx.run(module='module09',figure='F64',title='International currency pair frequency',requires=['synthetic_international_transfers'],sql='SELECT source_currency category,destination_currency segment,COUNT(*) value FROM synthetic_international_transfers GROUP BY 1,2',chart='heatmap',x='category',y='value',hue='segment')

def figure_f65(ctx):
    ctx.run(module='module09',figure='F65',title='International transfer purposes',requires=['synthetic_international_transfers'],sql='SELECT transaction_purpose category,COUNT(*) value FROM synthetic_international_transfers GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f66(ctx):
    ctx.run(module='module09',figure='F66',title='International transfer amounts by purpose (source units not comparable)',requires=['synthetic_international_transfers'],sql="SELECT transaction_purpose category,source_amount value FROM synthetic_international_transfers WHERE source_currency='USD' USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)",chart='box',x='category',y='value',hue=None,notes='USD source-currency transfers only; no mixed-unit comparisons.')

def figure_f67(ctx):
    ctx.run(module='module09',figure='F67',title='Cross-currency versus other transaction counts',requires=['synthetic_transactions'],sql="SELECT CASE WHEN kind='cross_currency_transfer' THEN 'Cross-currency' ELSE 'Other' END category,SUM(n) value FROM tx_daily GROUP BY 1",chart='bar',x='category',y='value',hue=None)

def run(ctx):
    ctx.prepare_tx()
    figure_f62(ctx)
    figure_f63(ctx)
    figure_f64(ctx)
    figure_f65(ctx)
    figure_f66(ctx)
    figure_f67(ctx)
