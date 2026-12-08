"""Shared, memory-conscious visualization utilities. Requires duckdb, pandas, matplotlib, numpy."""
from __future__ import annotations
import json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FILES = ['synthetic_persons','synthetic_customer_profiles','synthetic_financial_institutions',
         'synthetic_institution_customers','synthetic_bank_accounts','synthetic_credit_cards',
         'synthetic_payment_providers','synthetic_provider_customers','synthetic_transactions',
         'synthetic_international_transfers','synthetic_credit_profiles']

class VizContext:
    def __init__(self, data_dir, output_dir, threads=4, sample_size=50000, cache=True):
        try:
            import duckdb
        except ImportError as exc:
            raise SystemExit('Install dependencies first: pip install -r requirements.txt') from exc
        self.data_dir=Path(data_dir).expanduser().resolve()
        self.out=Path(output_dir).expanduser().resolve()
        self.out.mkdir(parents=True,exist_ok=True)
        self.sample_size=int(sample_size)
        self.cache=cache
        self.db=duckdb.connect(str(self.out/'visualization.duckdb'))
        self.db.execute(f'SET threads={int(threads)}')
        self.db.execute("SET memory_limit='4GB'")
        self.available=set()
        for stem in FILES:
            csv=self.data_dir/(stem+'.csv')
            parquet=self.out/'cache'/(stem+'.parquet')
            if parquet.exists() and cache:
                path=parquet
                self.db.execute(f"CREATE VIEW {stem} AS SELECT * FROM read_parquet('{str(path).replace(chr(39), chr(39)*2)}')")
            elif csv.exists():
                self.db.execute(f"CREATE VIEW {stem} AS SELECT * FROM read_csv_auto('{str(csv).replace(chr(39), chr(39)*2)}', header=true, sample_size=20000)")
            else:
                continue
            self.available.add(stem)
        fx=self.data_dir/'tentative_daily_fx_rates.csv'
        if fx.exists():
            self.db.execute(f"CREATE VIEW tentative_daily_fx_rates AS SELECT * FROM read_csv_auto('{str(fx).replace(chr(39), chr(39)*2)}', header=true)")
            self.available.add('tentative_daily_fx_rates')
        self.results=[]

    def prepare_tx(self):
        """Materialize reusable aggregates once; later charts query small tables."""
        if 'synthetic_transactions' not in self.available:return
        if getattr(self,'_tx_prepared',False):return
        print('Preparing transaction summaries (first run may take several minutes)...')
        self.db.execute("""CREATE TABLE IF NOT EXISTS tx_daily AS
            SELECT CAST(timestamp AS DATE) AS day, original_currency AS currency,
                   transaction_type AS kind, source_country AS country,
                   COUNT(*) AS n, SUM(amount_usd) AS usd,
                   AVG(amount_usd) AS avg_usd
            FROM synthetic_transactions GROUP BY 1,2,3,4""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS tx_person AS
            SELECT person_id, COUNT(*) AS n, SUM(amount_usd) AS usd,
                   SUM(CASE WHEN transaction_type='card_purchase' THEN 1 ELSE 0 END) AS purchases,
                   SUM(CASE WHEN transaction_type='card_purchase' THEN amount_usd ELSE 0 END) AS purchase_usd,
                   SUM(CASE WHEN transaction_type='credit_card_payment' THEN amount_usd ELSE 0 END) AS payment_usd
            FROM synthetic_transactions GROUP BY 1""")
        self.db.execute(f"""CREATE TABLE IF NOT EXISTS tx_sample AS
            SELECT person_id, amount_usd, original_currency AS currency,
                   transaction_type AS kind, source_country AS country
            FROM synthetic_transactions USING SAMPLE reservoir({self.sample_size} ROWS) REPEATABLE (42)""")
        self._tx_prepared=True

    def has(self,*names):return all(n in self.available for n in names)
    def query(self,sql):return self.db.execute(sql).df()
    def run(self,module,figure,title,requires,sql=None,chart='bar',x=None,y=None,hue=None,logy=False,
            xlabel=None,ylabel=None,normalize=False,top=None,notes='',**kw):
        if not self.has(*requires):
            missing=sorted(set(requires)-self.available)
            warnings.warn(f'{figure} skipped: missing {missing}')
            self.results.append(dict(figure=figure,module=module,status='skipped',detail=str(missing)))
            return
        try:
            df=self.query(sql) if sql else pd.DataFrame()
            if df.empty:
                raise ValueError('Query returned no rows')
            if top:df=df.head(top)
            if normalize and y:
                total=df.groupby(x)[y].transform('sum').replace(0,np.nan)
                df[y]=100*df[y]/total
            folder=self.out/module
            folder.mkdir(parents=True,exist_ok=True)
            df.to_csv(folder/f'{figure}.csv',index=False)
            self._plot(df,folder/figure,title,chart,x,y,hue,logy,xlabel,ylabel,notes,**kw)
            self.results.append(dict(figure=figure,module=module,status='ok',rows=len(df),detail=title))
            print(f'  {figure}: {title}')
        except Exception as exc:
            warnings.warn(f'{figure} failed: {exc}')
            self.results.append(dict(figure=figure,module=module,status='error',detail=str(exc)))

    def _plot(self,df,path,title,chart,x,y,hue,logy,xlabel,ylabel,notes,**kw):
        fig,ax=plt.subplots(figsize=(11,6.3))
        if chart=='bar':
            ax.bar(df[x].astype(str),df[y].astype(float))
            ax.tick_params(axis='x',rotation=40)
        elif chart=='schema':
            ax.axis('off')
            from matplotlib.patches import FancyBboxPatch
            names=list(df[x].astype(str))
            for i,name in enumerate(names):
                col=i%3;row=i//3
                px=.02+col*.33;py=.85-row*.19
                ax.add_patch(FancyBboxPatch((px,py),.29,.11,boxstyle='round,pad=.012',transform=ax.transAxes,facecolor='#eaf2f8',edgecolor='#517da5'))
                ax.text(px+.145,py+.055,name,ha='center',va='center',fontsize=9,transform=ax.transAxes)
        elif chart=='sankey':
            import plotly.graph_objects as go
            nodes=list(dict.fromkeys(df[x].astype(str).tolist()+df[hue].astype(str).tolist()))
            idx={n:i for i,n in enumerate(nodes)}
            chartfig=go.Figure(go.Sankey(node=dict(label=nodes),link=dict(source=df[x].astype(str).map(idx),target=df[hue].astype(str).map(idx),value=df[y])))
            chartfig.update_layout(title=title,font_size=11)
            chartfig.write_html(str(path)+'.html',include_plotlyjs='cdn')
            try:
                chartfig.write_image(str(path)+'.png',scale=2)
                chartfig.write_image(str(path)+'.pdf')
            except Exception:
                warnings.warn(f'{path.name}: interactive HTML created; install kaleido for PNG/PDF Sankey exports')
            plt.close(fig)
            return
        elif chart=='barh':
            ax.barh(df[x].astype(str),df[y].astype(float));ax.invert_yaxis()
        elif chart=='line':
            if hue:
                for k,g in df.groupby(hue,dropna=False):
                    ax.plot(g[x].astype(str),g[y],label=str(k),linewidth=1.4)
                ax.legend(fontsize=7,ncol=3)
            else:ax.plot(df[x].astype(str),df[y],linewidth=1.8)
            ticks=np.linspace(0,len(df[x].unique())-1,min(9,len(df[x].unique())),dtype=int)
            if not hue:
                ax.set_xticks(ticks);ax.set_xticklabels(df[x].astype(str).iloc[ticks],rotation=35)
            else:ax.tick_params(axis='x',rotation=35)
        elif chart=='stack':
            tab=df.pivot_table(index=x,columns=hue,values=y,aggfunc='sum',fill_value=0)
            tab.plot(kind='bar',stacked=True,ax=ax,width=.8)
            ax.tick_params(axis='x',rotation=40);ax.legend(fontsize=7,ncol=3)
        elif chart=='heatmap':
            tab=df.pivot_table(index=x,columns=hue,values=y,aggfunc='sum',fill_value=0)
            im=ax.imshow(np.log1p(tab.to_numpy(dtype=float)) if logy else tab.to_numpy(dtype=float),aspect='auto')
            ax.set_xticks(range(len(tab.columns)),[str(v) for v in tab.columns],rotation=60,ha='right',fontsize=8)
            ax.set_yticks(range(len(tab.index)),[str(v) for v in tab.index],fontsize=8)
            fig.colorbar(im,ax=ax,label=('log(1 + value)' if logy else (ylabel or y)))
        elif chart=='scatter':
            ax.scatter(df[x],df[y],alpha=.22,s=8,rasterized=True)
        elif chart=='hist':
            vals=pd.to_numeric(df[x],errors='coerce').dropna()
            weights=pd.to_numeric(df[y],errors='coerce').fillna(0) if y else None
            ax.hist(vals,bins=kw.get('bins',40),weights=weights)
        elif chart=='box':
            groups=[pd.to_numeric(g[y],errors='coerce').dropna().to_numpy() for _,g in df.groupby(x)]
            labels=[str(k) for k,_ in df.groupby(x)]
            ax.boxplot(groups,tick_labels=labels,showfliers=False)
            ax.tick_params(axis='x',rotation=40)
        elif chart=='pie':
            ax.pie(df[y],labels=df[x].astype(str),autopct='%1.1f%%')
        else:raise ValueError(f'Unsupported chart: {chart}')
        ax.set_title(title,fontsize=14,fontweight='bold',pad=15)
        ax.set_xlabel(xlabel or (x if chart!='pie' else ''))
        ax.set_ylabel(ylabel or (y or 'Count'))
        if logy and chart not in ('heatmap','pie'):
            ax.set_yscale('symlog')
        if chart not in ('pie','heatmap'):ax.grid(axis='y',alpha=.2)
        if notes:fig.text(.01,.01,notes,fontsize=8,color='dimgray')
        fig.tight_layout(rect=(0,.025,1,1))
        fig.savefig(str(path)+'.png',dpi=300,bbox_inches='tight')
        fig.savefig(str(path)+'.pdf',bbox_inches='tight')
        plt.close(fig)

    def scatter_sample(self,table,columns,limit=None,where='TRUE'):
        """Deterministic approximate sample using hash on first column; avoids ORDER BY random() on huge files."""
        limit=limit or self.sample_size
        return f'SELECT {columns} FROM {table} WHERE {where} USING SAMPLE reservoir({int(limit)} ROWS) REPEATABLE (42)'

    def finalize(self):
        pd.DataFrame(self.results).to_csv(self.out/'figure_index.csv',index=False)
        summary={s:sum(r['status']==s for r in self.results) for s in ('ok','skipped','error')}
        (self.out/'run_summary.json').write_text(json.dumps(summary,indent=2))
        print('Run summary:',summary)
        self.db.close()
