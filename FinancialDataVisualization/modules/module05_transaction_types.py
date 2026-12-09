"""Module 05: transaction_types. Each figure is an independent function."""

def figure_f34(ctx):
    ctx.run(module='module05',figure='F34',title='Transaction count by type',requires=['synthetic_transactions'],sql='SELECT kind category,SUM(n) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f35(ctx):
    ctx.run(module='module05',figure='F35',title='Gross transaction value by type (USD)',requires=['synthetic_transactions'],sql='SELECT kind category,SUM(usd) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f36(ctx):
    ctx.run(module='module05',figure='F36',title='Mean transaction amount by type (USD)',requires=['synthetic_transactions'],sql='SELECT kind category,SUM(usd)/NULLIF(SUM(n),0) value FROM tx_daily GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f37(ctx):
    ctx.run(module='module05',figure='F37',title='Transaction type composition by country',requires=['synthetic_transactions'],sql='SELECT country category,kind segment,SUM(n) value FROM tx_daily GROUP BY 1,2',chart='stack',x='category',y='value',hue='segment')

def figure_f38(ctx):
    ctx.run(module='module05',figure='F38',title='Transaction type composition by currency',requires=['synthetic_transactions'],sql='SELECT currency category,kind segment,SUM(n) value FROM tx_daily GROUP BY 1,2',chart='stack',x='category',y='value',hue='segment')

def figure_f39(ctx):
    ctx.run(module='module05',figure='F39',title='Daily transaction counts by type',requires=['synthetic_transactions'],sql='SELECT day category,kind segment,SUM(n) value FROM tx_daily GROUP BY 1,2 ORDER BY 1',chart='line',x='category',y='value',hue='segment')

def figure_f40(ctx):
    ctx.run(module='module05',figure='F40',title='Monthly USD value by transaction type',requires=['synthetic_transactions'],sql="SELECT strftime(day,'%Y-%m') category,kind segment,SUM(usd) value FROM tx_daily GROUP BY 1,2 ORDER BY 1",chart='line',x='category',y='value',hue='segment')

def figure_f41(ctx):
    ctx.run(module='module05',figure='F41',title='Transaction amount by type (sample)',requires=['synthetic_transactions'],sql='SELECT kind category,amount_usd value FROM tx_sample WHERE amount_usd>0',chart='box',x='category',y='value',hue=None)

def figure_f42(ctx):
    ctx.run(module='module05',figure='F42',title='Median income by transaction type (sample)',requires=['synthetic_transactions', 'synthetic_customer_profiles'],sql='SELECT s.kind category,MEDIAN(p.monthly_income_usd_reference) value FROM tx_sample s JOIN synthetic_customer_profiles p ON s.person_id=p.person_id GROUP BY 1',chart='barh',x='category',y='value',hue=None)

def figure_f43(ctx):
    ctx.run(module='module05',figure='F43',title='Transaction type by residence status (sample)',requires=['synthetic_transactions', 'synthetic_persons'],sql='SELECT p.residence_status category,s.kind segment,COUNT(*) value FROM tx_sample s JOIN synthetic_persons p ON s.person_id=p.person_id GROUP BY 1,2',chart='stack',x='category',y='value',hue='segment')

def run(ctx):
    ctx.prepare_tx()
    figure_f34(ctx)
    figure_f35(ctx)
    figure_f36(ctx)
    figure_f37(ctx)
    figure_f38(ctx)
    figure_f39(ctx)
    figure_f40(ctx)
    figure_f41(ctx)
    figure_f42(ctx)
    figure_f43(ctx)
