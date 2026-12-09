#!/usr/bin/env python3
"""READ-ONLY what-if ablation of period-based vetoes in an existing prediction CSV.

This does not recompute any cluster, retrain, inspect labels or change the
original predictions. It is valid ONLY for the v2 fixed-cluster matcher, whose
period checks happen after categorical-support and amount checks, and whose
reason column records the first failure. It produces EXPLORATORY outputs.
For an independent implementation check, rerun Script 09 using
--activity-policy report-only on the same fixed reference catalog.
The result is exploratory, not a retraining or unbiased performance estimate.
"""
import argparse
from pathlib import Path
import pandas as pd

ACTIVITY_REASONS = (
    {f'{g}_ACTIVITY_OUTSIDE_CLUSTER_PATTERN' for g in ('DAY', 'MONTH', 'YEAR')}
    | {f'{g}_{m}_ALIGNED_ACTIVITY_EXCEEDED'
       for g in ('DAY', 'MONTH', 'YEAR')
       for m in ('TX_COUNT', 'FX_COUNT', 'CREDIT_EXPENSE')}
)

def ablate(df: pd.DataFrame):
    need = {'transaction_id','match_status','predicted_anomaly','reason',
            'pattern_found','amount_usd','pattern_amount_lower_usd',
            'pattern_amount_upper_usd'}
    if not need.issubset(df.columns):
        raise ValueError(f'Prediction CSV missing {sorted(need-set(df.columns))}')
    if df.transaction_id.isna().any() or df.transaction_id.astype(str).duplicated().any():
        raise ValueError('Transaction IDs must be unique and nonmissing')
    df=df.copy()
    df['baseline_predicted_anomaly']=df.predicted_anomaly
    df['baseline_reason']=df.reason
    df['baseline_match_status']=df.match_status
    mask=df.reason.isin(ACTIVITY_REASONS)
    if mask.any():
        base=pd.to_numeric(df.loc[mask, 'predicted_anomaly'], errors='coerce')
        if not base.eq(1).all() or not df.loc[mask,'match_status'].eq('FLAGGED').all():
            raise ValueError('Activity-failure rows must have been flagged in baseline')
        if not df.loc[mask,'pattern_found'].astype(str).str.lower().isin(['true','1']).all():
            raise ValueError('Activity failure without a matched pattern: unexpected v2 format')
        amount=pd.to_numeric(df.loc[mask,'amount_usd'],errors='raise')
        lower=pd.to_numeric(df.loc[mask,'pattern_amount_lower_usd'],errors='raise')
        upper=pd.to_numeric(df.loc[mask,'pattern_amount_upper_usd'],errors='raise')
        if not ((lower <= amount) & (amount <= upper)).all():
            raise ValueError('Activity-failure rows failed amount boundaries; unsafe to relabel')
        df.loc[mask,'predicted_anomaly']=0
        df.loc[mask,'match_status']='NOT_FLAGGED'
        df.loc[mask,'reason']='ESTABLISHED_CLUSTER_PATTERN_MATCH'
    df['activity_veto_ablation']=mask
    return df

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.predictions.resolve()==args.out.resolve():
        ap.error('Output must be a different file from baseline predictions')
    df=pd.read_csv(args.predictions,dtype={'transaction_id':str,'person_id':str})
    result=ablate(df)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.out,index=False)
    print('Experimental activity-veto ablation only (NOT a validated detector).')
    print(f'Rows: {len(result):,}')
    print(f'Activity-only flags changed to not-flagged: {int(result.activity_veto_ablation.sum()):,}')
    print(f'Unscorable unchanged: {int(result.predicted_anomaly.isna().sum()):,}')
    print(f'Output: {args.out}')

if __name__=='__main__':
    main()
