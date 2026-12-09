"""Module 03: transactions. Each figure is an independent function."""

def figure_f14(ctx):
    ctx.run(module='module03',figure='F14',title='Daily transaction count',requires=['synthetic_transactions'],sql='SELECT day category,SUM(n) value FROM tx_daily GROUP BY 1 ORDER BY 1',chart='line',x='category',y='value',hue=None)

def figure_f15(ctx):
    ctx.run(module='module03',figure='F15',title='Monthly transaction count',requires=['synthetic_transactions'],sql="SELECT strftime(day,'%Y-%m') category,SUM(n) value FROM tx_daily GROUP BY 1 ORDER BY 1",chart='bar',x='category',y='value',hue=None)

def figure_f16(ctx):
    ctx.run(module='module03',figure='F16',title='Transactions per person',requires=['synthetic_transactions'],sql='SELECT FLOOR(n/10)*10 category,COUNT(*) value FROM tx_person GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=50)

def figure_f17(ctx):
    ctx.run(module='module03',figure='F17',title='Transaction count by country',requires=['synthetic_transactions'],sql='SELECT country category,SUM(n) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f18(ctx):
    ctx.run(module='module03',figure='F18',title='Transaction count by type',requires=['synthetic_transactions'],sql='SELECT kind category,SUM(n) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f19(ctx):
    ctx.run(module='module03',figure='F19',title='Transaction amount distribution (sample, USD)',requires=['synthetic_transactions'],sql='SELECT amount_usd category FROM tx_sample WHERE amount_usd>0',chart='hist',x='category',y=None,hue=None,bins=60)

def figure_f20(ctx):
    ctx.run(module='module03',figure='F20',title='Log10 transaction amount distribution (sample)',requires=['synthetic_transactions'],sql='SELECT LOG10(amount_usd) category FROM tx_sample WHERE amount_usd>0',chart='hist',x='category',y=None,hue=None,bins=60)

def figure_f21(ctx):
    ctx.run(module='module03',figure='F21',title='Median transaction amount by type (sample)',requires=['synthetic_transactions'],sql='SELECT kind category,MEDIAN(amount_usd) value FROM tx_sample GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f22(ctx):
    ctx.run(module='module03',figure='F22',title='Monthly gross transaction value (USD)',requires=['synthetic_transactions'],sql="SELECT strftime(day,'%Y-%m') category,SUM(usd) value FROM tx_daily GROUP BY 1 ORDER BY 1",chart='line',x='category',y='value',hue=None)

def figure_f23(ctx):
    ctx.run(module='module03',figure='F23',title='Transaction count versus total USD per person (sample)',requires=['synthetic_transactions'],sql='SELECT n category,usd value FROM tx_person USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)',chart='scatter',x='category',y='value',hue=None)

def run(ctx):
    ctx.prepare_tx()
    figure_f14(ctx)
    figure_f15(ctx)
    figure_f16(ctx)
    figure_f17(ctx)
    figure_f18(ctx)
    figure_f19(ctx)
    figure_f20(ctx)
    figure_f21(ctx)
    figure_f22(ctx)
    figure_f23(ctx)
