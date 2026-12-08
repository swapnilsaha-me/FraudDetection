"""Module 10: relationships. Each figure is an independent function."""

def figure_f68(ctx):
    ctx.run(module='module10',figure='F68',title='Credit cards per person',requires=['synthetic_credit_cards'],sql='SELECT n category,COUNT(*) value FROM (SELECT person_id,COUNT(*) n FROM synthetic_credit_cards GROUP BY 1) GROUP BY 1 ORDER BY 1',chart='bar',x='category',y='value',hue=None)

def figure_f69(ctx):
    ctx.run(module='module10',figure='F69',title='Total credit limit USD distribution',requires=['synthetic_credit_profiles'],sql='SELECT FLOOR(total_credit_limit_usd/1000)*1000 category,COUNT(*) value FROM synthetic_credit_profiles GROUP BY 1 ORDER BY 1',chart='hist',x='category',y='value',hue=None,bins=50)

def figure_f70(ctx):
    ctx.run(module='module10',figure='F70',title='Credit utilization versus score (sample)',requires=['synthetic_credit_profiles'],sql='SELECT credit_score_simulated category,credit_utilization_ratio value FROM synthetic_credit_profiles USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)',chart='scatter',x='category',y='value',hue=None)

def figure_f71(ctx):
    ctx.run(module='module10',figure='F71',title='Income versus total credit limit (USD)',requires=['synthetic_credit_profiles', 'synthetic_customer_profiles'],sql='SELECT c.monthly_income_usd_reference category,r.total_credit_limit_usd value FROM synthetic_credit_profiles r JOIN synthetic_customer_profiles c ON r.person_id=c.person_id USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)',chart='scatter',x='category',y='value',hue=None)

def figure_f72(ctx):
    ctx.run(module='module10',figure='F72',title='Average credit score by card count',requires=['synthetic_credit_profiles'],sql='SELECT total_credit_cards category,AVG(credit_score_simulated) value FROM synthetic_credit_profiles GROUP BY 1 ORDER BY 1',chart='bar',x='category',y='value',hue=None)

def figure_f73(ctx):
    ctx.run(module='module10',figure='F73',title='Income versus credit utilization (sample)',requires=['synthetic_credit_profiles', 'synthetic_customer_profiles'],sql='SELECT c.monthly_income_usd_reference category,r.credit_utilization_ratio value FROM synthetic_credit_profiles r JOIN synthetic_customer_profiles c ON r.person_id=c.person_id USING SAMPLE reservoir(30000 ROWS) REPEATABLE (42)',chart='scatter',x='category',y='value',hue=None)

def run(ctx):
    figure_f68(ctx)
    figure_f69(ctx)
    figure_f70(ctx)
    figure_f71(ctx)
    figure_f72(ctx)
    figure_f73(ctx)
