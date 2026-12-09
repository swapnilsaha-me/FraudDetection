"""Module 06: currency_type. Each figure is an independent function."""

def figure_f44(ctx):
    ctx.run(module='module06',figure='F44',title='Currency × transaction type counts',requires=['synthetic_transactions'],sql='SELECT currency category,kind segment,SUM(n) value FROM tx_daily GROUP BY 1,2',chart='heatmap',x='category',y='value',hue='segment',logy=True)

def figure_f45(ctx):
    ctx.run(module='module06',figure='F45',title='Currency × transaction type gross USD value',requires=['synthetic_transactions'],sql='SELECT currency category,kind segment,SUM(usd) value FROM tx_daily GROUP BY 1,2',chart='heatmap',x='category',y='value',hue='segment',logy=True)

def figure_f46(ctx):
    ctx.run(module='module06',figure='F46',title='Currency × transaction type average USD value',requires=['synthetic_transactions'],sql='SELECT currency category,kind segment,SUM(usd)/NULLIF(SUM(n),0) value FROM tx_daily GROUP BY 1,2',chart='heatmap',x='category',y='value',hue='segment')

def run(ctx):
    ctx.prepare_tx()
    figure_f44(ctx)
    figure_f45(ctx)
    figure_f46(ctx)
