"""Module 04: currencies. Each figure is an independent function."""

def figure_f24(ctx):
    ctx.run(module='module04',figure='F24',title='Transaction count by original currency',requires=['synthetic_transactions'],sql='SELECT currency category,SUM(n) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f25(ctx):
    ctx.run(module='module04',figure='F25',title='Gross USD-equivalent transaction value by currency',requires=['synthetic_transactions'],sql='SELECT currency category,SUM(usd) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f26(ctx):
    ctx.run(module='module04',figure='F26',title='Average transaction value in USD by currency',requires=['synthetic_transactions'],sql='SELECT currency category,SUM(usd)/NULLIF(SUM(n),0) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f27(ctx):
    ctx.run(module='module04',figure='F27',title='Transaction type composition by currency',requires=['synthetic_transactions'],sql='SELECT currency category,kind segment,SUM(n) value FROM tx_daily GROUP BY 1,2',chart='stack',x='category',y='value',hue='segment')

def figure_f28(ctx):
    ctx.run(module='module04',figure='F28',title='Monthly transactions by currency',requires=['synthetic_transactions'],sql="SELECT strftime(day,'%Y-%m') category,currency segment,SUM(n) value FROM tx_daily GROUP BY 1,2 ORDER BY 1",chart='line',x='category',y='value',hue='segment')

def figure_f29(ctx):
    ctx.run(module='module04',figure='F29',title='Currency-to-currency transaction flows',
        requires=['synthetic_international_transfers'],
        sql="SELECT source_currency AS source,destination_currency AS target,COUNT(*) AS value FROM synthetic_international_transfers GROUP BY 1,2 ORDER BY 3 DESC",
        chart='sankey',x='source',hue='target',y='value')

def figure_f30(ctx):
    ctx.run(module='module04',figure='F30',title='Currency pair frequency heatmap',requires=['synthetic_international_transfers'],sql='SELECT source_currency category,destination_currency segment,COUNT(*) value FROM synthetic_international_transfers GROUP BY 1,2',chart='heatmap',x='category',y='value',hue='segment')

def figure_f31(ctx):
    ctx.run(module='module04',figure='F31',title='Currency pair USD-equivalent value heatmap',requires=['synthetic_international_transfers', 'tentative_daily_fx_rates'],sql="SELECT t.source_currency category,t.destination_currency segment,SUM(t.source_amount*COALESCE(f.usd_per_unit,CASE WHEN t.source_currency='USD' THEN 1 END)) value FROM synthetic_international_transfers t LEFT JOIN tentative_daily_fx_rates f ON f.currency_code=t.source_currency AND f.date=(SELECT MIN(date) FROM tentative_daily_fx_rates) GROUP BY 1,2",chart='heatmap',x='category',y='value',hue='segment',logy=True)

def figure_f32(ctx):
    ctx.run(module='module04',figure='F32',title='Synthetic exchange rate trends',requires=['tentative_daily_fx_rates'],sql="SELECT date category,currency_code segment,usd_per_unit value FROM tentative_daily_fx_rates WHERE currency_code IN ('EUR','GBP','INR','SGD') ORDER BY 1",chart='line',x='category',y='value',hue='segment')

def figure_f33(ctx):
    ctx.run(module='module04',figure='F33',title='Cross-currency purpose by source currency',requires=['synthetic_international_transfers'],sql='SELECT source_currency category,transaction_purpose segment,COUNT(*) value FROM synthetic_international_transfers GROUP BY 1,2',chart='stack',x='category',y='value',hue='segment')

def run(ctx):
    ctx.prepare_tx()
    figure_f24(ctx)
    figure_f25(ctx)
    figure_f26(ctx)
    figure_f27(ctx)
    figure_f28(ctx)
    figure_f29(ctx)
    figure_f30(ctx)
    figure_f31(ctx)
    figure_f32(ctx)
    figure_f33(ctx)
