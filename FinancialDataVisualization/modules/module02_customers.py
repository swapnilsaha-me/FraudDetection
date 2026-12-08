"""Module 02: customers. Each figure is an independent function."""

def figure_f06(ctx):
    ctx.run(module='module02',figure='F06',title='Customer age distribution',requires=['synthetic_persons'],sql='SELECT age category,COUNT(*) value FROM synthetic_persons GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=45)

def figure_f07(ctx):
    ctx.run(module='module02',figure='F07',title='Occupation categories',requires=['synthetic_persons'],sql='SELECT occupation_category category,COUNT(*) value FROM synthetic_persons GROUP BY 1 ORDER BY 2 DESC',chart='bar',x='category',y='value',hue=None)

def figure_f08(ctx):
    ctx.run(module='module02',figure='F08',title='Monthly income distribution (USD)',requires=['synthetic_persons'],sql='SELECT FLOOR(monthly_income_usd_reference/500)*500 category,COUNT(*) value FROM synthetic_persons GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=50)

def figure_f09(ctx):
    ctx.run(module='module02',figure='F09',title='Median monthly income by residence country',requires=['synthetic_persons'],sql='SELECT residence_country category,MEDIAN(monthly_income_usd_reference) value FROM synthetic_persons GROUP BY 1 ORDER BY 2 DESC',chart='barh',x='category',y='value',hue=None)

def figure_f10(ctx):
    ctx.run(module='module02',figure='F10',title='Simulated credit score distribution',requires=['synthetic_customer_profiles'],sql='SELECT FLOOR(credit_score_simulated/20)*20 category,COUNT(*) value FROM synthetic_customer_profiles GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=28)

def figure_f11(ctx):
    ctx.run(module='module02',figure='F11',title='Income versus credit score (sample)',requires=['synthetic_customer_profiles'],sql='SELECT monthly_income_usd_reference category,credit_score_simulated value FROM synthetic_customer_profiles USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)',chart='scatter',x='category',y='value',hue=None)

def figure_f12(ctx):
    ctx.run(module='module02',figure='F12',title='Spending propensity distribution',requires=['synthetic_customer_profiles'],sql='SELECT FLOOR(spending_propensity*30)/30 category,COUNT(*) value FROM synthetic_customer_profiles GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=30)

def figure_f13(ctx):
    ctx.run(module='module02',figure='F13',title='Credit utilization distribution',requires=['synthetic_credit_profiles'],sql='SELECT FLOOR(credit_utilization_ratio*40)/40 category,COUNT(*) value FROM synthetic_credit_profiles GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=40)

def run(ctx):
    figure_f06(ctx)
    figure_f07(ctx)
    figure_f08(ctx)
    figure_f09(ctx)
    figure_f10(ctx)
    figure_f11(ctx)
    figure_f12(ctx)
    figure_f13(ctx)
