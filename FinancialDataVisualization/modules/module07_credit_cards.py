"""Module 07: credit_cards. Each figure is an independent function."""

def figure_f47(ctx):
    ctx.run(module='module07',figure='F47',title='Card purchase count by currency',requires=['synthetic_transactions'],sql="SELECT currency category,SUM(n) value FROM tx_daily WHERE kind='card_purchase' GROUP BY 1 ORDER BY 2 DESC",chart='barh',x='category',y='value',hue=None)

def figure_f48(ctx):
    ctx.run(module='module07',figure='F48',title='Card purchase USD value by currency',requires=['synthetic_transactions'],sql="SELECT currency category,SUM(usd) value FROM tx_daily WHERE kind='card_purchase' GROUP BY 1 ORDER BY 2 DESC",chart='barh',x='category',y='value',hue=None)

def figure_f49(ctx):
    ctx.run(module='module07',figure='F49',title='Card purchases per person',requires=['synthetic_transactions'],sql='SELECT FLOOR(purchases/10)*10 category,COUNT(*) value FROM tx_person GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=50)

def figure_f50(ctx):
    ctx.run(module='module07',figure='F50',title='Monthly card purchase counts',requires=['synthetic_transactions'],sql="SELECT strftime(day,'%Y-%m') category,SUM(n) value FROM tx_daily WHERE kind='card_purchase' GROUP BY 1 ORDER BY 1",chart='line',x='category',y='value',hue=None)

def figure_f51(ctx):
    ctx.run(module='module07',figure='F51',title='Card purchases versus repayments by month',requires=['synthetic_transactions'],sql="SELECT strftime(day,'%Y-%m') category,kind segment,SUM(usd) value FROM tx_daily WHERE kind IN ('card_purchase','credit_card_payment') GROUP BY 1,2 ORDER BY 1",chart='stack',x='category',y='value',hue='segment')

def figure_f52(ctx):
    ctx.run(module='module07',figure='F52',title='Credit utilization distribution',requires=['synthetic_credit_profiles'],sql='SELECT FLOOR(credit_utilization_ratio*40)/40 category,COUNT(*) value FROM synthetic_credit_profiles GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=40)

def figure_f53(ctx):
    ctx.run(module='module07',figure='F53',title='Credit limit versus outstanding (sample)',requires=['synthetic_credit_cards'],sql='SELECT credit_limit_local category,closing_outstanding value FROM synthetic_credit_cards USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)',chart='scatter',x='category',y='value',hue=None)

def run(ctx):
    ctx.prepare_tx()
    figure_f47(ctx)
    figure_f48(ctx)
    figure_f49(ctx)
    figure_f50(ctx)
    figure_f51(ctx)
    figure_f52(ctx)
    figure_f53(ctx)
