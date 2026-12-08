#!/usr/bin/env python3
"""Read-only frequency diagnostic: isolate 9 independent activity measures.

Never trains, reassigns clusters, consults labels for inference, or edits flags.
Counters can be interpreted as true frequency checks ONLY if the incoming
file is a complete chronological transaction stream and the output says so.
The original v3 prediction CSV has only combined activity booleans; you must
rerun v4 inference to obtain per-metric breakdowns.
"""
import argparse
import json
from pathlib import Path
import pandas as pd

GRAINS=('day','month','year')
METRICS=('tx_count','fx_count','credit_expense')


def analyze(pred, truth=None, label_col='injected_scenario_label'):
    if 'transaction_id' not in pred or pred.transaction_id.astype(str).duplicated().any():
        raise ValueError('Predictions must contain unique transaction_id')
    needed=[f'{g}_{m}_aligned_exceeded' for g in GRAINS for m in METRICS]
    if not set(needed).issubset(pred.columns):
        raise ValueError('Use Version 4 Script 09 to generate per-metric columns')
    df=pred.copy()
    df['outcome']=df.match_status
    if truth is not None:
        if 'transaction_id' not in truth or label_col not in truth:
            raise ValueError(f'Ground-truth file needs transaction_id and {label_col}')
        if truth.transaction_id.astype(str).duplicated().any():
            raise ValueError('Duplicate ground-truth transaction IDs')
        truth=truth[['transaction_id', label_col]].copy()
        truth.transaction_id=truth.transaction_id.astype(str)
        df.transaction_id=df.transaction_id.astype(str)
        if set(df.transaction_id)!=set(truth.transaction_id):
            raise ValueError('Ground truth/prediction transaction ID mismatch')
        df=df.merge(truth,on='transaction_id',validate='one_to_one')
        df['outcome']='UNSCORABLE'
        known=df.predicted_anomaly.notna()
        actual=pd.to_numeric(df.loc[known,label_col],errors='raise').astype(int)
        predicted=pd.to_numeric(df.loc[known,'predicted_anomaly'],errors='raise').astype(int)
        df.loc[known,'outcome']=['TP' if (a==1 and y==1) else
                                 'TN' if (a==0 and y==0) else
                                 'FP' if y==1 else 'FN'
                                 for a,y in zip(actual,predicted)]
    metrics=[]
    for grain in GRAINS:
        support_col=f'{grain}_aligned_reference_status'
        if support_col not in df:
            raise ValueError(f'Missing {support_col}')
        for metric in METRICS:
            col=f'{grain}_{metric}_aligned_exceeded'
            # Preserve NAs for cases where no trustworthy comparison exists.
            signal=df[col].astype('string').str.lower().eq('true').fillna(False)
            comparable=df[col].notna()
            for outcome, subset in df.groupby('outcome',dropna=False):
                relevant=signal.loc[subset.index]
                metrics.append(dict(grain=grain,metric=metric,outcome=outcome,
                                    total=int(len(subset)),
                                    compared=int(comparable.loc[subset.index].sum()),
                                    exceeded=int(relevant.sum()),
                                    exceeded_fraction_of_total=float(relevant.mean())))
    coverage=[]
    for grain in GRAINS:
        col=f'{grain}_aligned_reference_status'
        for status,n in df[col].value_counts(dropna=False).items():
            coverage.append(dict(grain=grain, reference_status=str(status), transactions=int(n)))
    return pd.DataFrame(metrics),pd.DataFrame(coverage),df.reason.value_counts(dropna=False).to_dict()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,required=True)
    ap.add_argument('--ground-truth',type=Path)
    ap.add_argument('--label-column',default='injected_scenario_label',
                    help='Select evaluation-only column, e.g. is_anomaly or is_fraud')
    ap.add_argument('--out-dir',type=Path,default=Path('feature_clustering_results/cluster_behavior/frequency_diagnostics'))
    args=ap.parse_args()
    pred=pd.read_csv(args.predictions,dtype={'transaction_id':str,'person_id':str})
    truth=pd.read_csv(args.ground_truth,dtype={'transaction_id':str}) if args.ground_truth else None
    metric,reference,reasons=analyze(pred,truth,args.label_column)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    metric.to_csv(args.out_dir/'frequency_metric_by_outcome.csv',index=False)
    reference.to_csv(args.out_dir/'frequency_reference_coverage.csv',index=False)
    (args.out_dir/'classification_reasons.json').write_text(json.dumps({str(k):int(v) for k,v in reasons.items()},indent=2))
    print('=== METRIC-SPECIFIC FREQUENCY CHECKS (overlaps are possible) ===')
    print(metric.to_string(index=False))
    print('\n=== REFERENCE COVERAGE ===')
    print(reference.to_string(index=False))
    if not pred.get('activity_stream_complete',pd.Series([False]*len(pred))).astype(str).str.lower().eq('true').all():
        print('\nWARNING: This input is not certified as a complete stream. '
              'Aligned frequency checks are unavailable/diagnostic only.')
    print(f'\nSaved: {args.out_dir}')

if __name__=='__main__':
    main()
