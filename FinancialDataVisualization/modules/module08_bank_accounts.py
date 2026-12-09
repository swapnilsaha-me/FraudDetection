"""Module 08: bank_accounts. Each figure is an independent function."""

def figure_f54(ctx):
    ctx.run(module='module08',figure='F54',title='Bank accounts per person',requires=['synthetic_bank_accounts'],sql='SELECT n category,COUNT(*) value FROM (SELECT person_id,COUNT(*) n FROM synthetic_bank_accounts GROUP BY 1) GROUP BY 1 ORDER BY 1',chart='bar',x='category',y='value',hue=None)

def figure_f55(ctx):
    ctx.run(module='module08',figure='F55',title='Internal vs external bank transfer counts',requires=['synthetic_transactions'],sql="SELECT kind category,SUM(n) value FROM tx_daily WHERE kind IN ('internal_bank_transfer','external_bank_transfer') GROUP BY 1",chart='bar',x='category',y='value',hue=None)

def figure_f56(ctx):
    ctx.run(module='module08',figure='F56',title='Internal vs external bank transfer USD values',requires=['synthetic_transactions'],sql="SELECT kind category,SUM(usd) value FROM tx_daily WHERE kind IN ('internal_bank_transfer','external_bank_transfer') GROUP BY 1",chart='bar',x='category',y='value',hue=None)

def figure_f57(ctx):
    ctx.run(module='module08',figure='F57',title='Bank transfer USD values by currency',requires=['synthetic_transactions'],sql="SELECT currency category,SUM(usd) value FROM tx_daily WHERE kind IN ('internal_bank_transfer','external_bank_transfer') GROUP BY 1 ORDER BY 2 DESC",chart='barh',x='category',y='value',hue=None)

def figure_f58(ctx):
    ctx.run(module='module08',figure='F58',title='Bank transfer count by country',requires=['synthetic_transactions'],sql="SELECT country category,SUM(n) value FROM tx_daily WHERE kind IN ('internal_bank_transfer','external_bank_transfer') GROUP BY 1 ORDER BY 2 DESC",chart='barh',x='category',y='value',hue=None)

def figure_f59(ctx):
    ctx.run(module='module08',figure='F59',title='Monthly bank transfer count',requires=['synthetic_transactions'],sql="SELECT strftime(day,'%Y-%m') category,kind segment,SUM(n) value FROM tx_daily WHERE kind IN ('internal_bank_transfer','external_bank_transfer') GROUP BY 1,2 ORDER BY 1",chart='line',x='category',y='value',hue='segment')

def figure_f60(ctx):
    ctx.run(module='module08',figure='F60',title='Opening versus closing account balance (same currency)',requires=['synthetic_bank_accounts'],sql="SELECT opening_balance category,closing_balance value FROM synthetic_bank_accounts WHERE currency='USD' USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)",chart='scatter',x='category',y='value',hue=None,notes='USD-denominated accounts only; balances are stored in account currency.')

def figure_f61(ctx):
    ctx.run(module='module08',figure='F61',title='Distinct institutions per person',requires=['synthetic_institution_customers'],sql='SELECT n category,COUNT(*) value FROM (SELECT person_id,COUNT(DISTINCT institution_id) n FROM synthetic_institution_customers GROUP BY 1) GROUP BY 1 ORDER BY 1',chart='bar',x='category',y='value',hue=None)

def run(ctx):
    ctx.prepare_tx()
    figure_f54(ctx)
    figure_f55(ctx)
    figure_f56(ctx)
    figure_f57(ctx)
    figure_f58(ctx)
    figure_f59(ctx)
    figure_f60(ctx)
    figure_f61(ctx)
