#!/usr/bin/env python3
"""Evaluate previously written predictions against separate behavioral labels.

This script NEVER fits a model, selects K, changes the pattern catalog or
changes any predictions. Previously inspected holdout results are exploratory.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def evaluate(pred: pd.DataFrame, truth: pd.DataFrame, label_col='injected_scenario_label'):
    if not {'transaction_id','predicted_anomaly'}.issubset(pred):
        raise ValueError('Predictions require transaction_id,predicted_anomaly')
    if not {'transaction_id',label_col}.issubset(truth):
        raise ValueError(f'Truth needs transaction_id,{label_col}')
    if pred.transaction_id.duplicated().any() or truth.transaction_id.duplicated().any():
        raise ValueError('Duplicate transaction_id in predictions or truth')
    pred=pred.copy();truth=truth.copy()
    pred.transaction_id=pred.transaction_id.astype(str)
    truth.transaction_id=truth.transaction_id.astype(str)
    if set(pred.transaction_id)!=set(truth.transaction_id):
        raise ValueError('Predictions and labels have different transaction IDs; no partial evaluation')
    aligned=pred.merge(truth[['transaction_id',label_col]],on='transaction_id',validate='one_to_one')
    scorable=aligned.predicted_anomaly.notna()
    if not scorable.any():
        raise ValueError('No scored transactions')
    actual=pd.to_numeric(aligned.loc[scorable,label_col],errors='raise').astype(int)
    predicted=pd.to_numeric(aligned.loc[scorable,'predicted_anomaly'],errors='raise').astype(int)
    if not actual.isin((0,1)).all() or not predicted.isin((0,1)).all():
        raise ValueError('Binary labels required (0=reference ordinary, 1=injected unusual)')
    tp=int(((predicted==1)&(actual==1)).sum())
    tn=int(((predicted==0)&(actual==0)).sum())
    fp=int(((predicted==1)&(actual==0)).sum())
    fn=int(((predicted==0)&(actual==1)).sum())
    safe=lambda n,d: float(n/d) if d else None
    p=safe(tp,tp+fp);r=safe(tp,tp+fn);spec=safe(tn,tn+fp)
    return {
      'label_column':label_col,
      'label_interpretation':('SYNTHETIC_FRAUD_LABEL_NOT_VERIFIED_BANK_FRAUD'
                              if label_col=='is_fraud' else
                              'SYNTHETIC_ANOMALY_LABEL_NOT_VERIFIED_FRAUD'
                              if label_col=='is_anomaly' else
                              'SYNTHETIC_INJECTED_BEHAVIORAL_SCENARIO_NOT_BANK_FRAUD'),
      'total_transactions':int(len(aligned)),
      'evaluated_transactions':int(scorable.sum()),
      'unscorable_transactions':int((~scorable).sum()),
      'coverage_fraction':float(scorable.mean()),
      'TP':tp, 'TN':tn, 'FP':fp, 'FN':fn,
      'accuracy_on_scorable':safe(tp+tn,tp+tn+fp+fn),
      'precision':p, 'recall':r, 'specificity':spec,
      'f1':safe(2*p*r,p+r) if p is not None and r is not None else None,
      'balanced_accuracy':(r+spec)/2 if r is not None and spec is not None else None,
      'warning':'Metrics on a previously inspected holdout are exploratory; a new untouched holdout is required for the final claim.'
    }


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,required=True)
    ap.add_argument('--ground-truth',type=Path,required=True)
    ap.add_argument('--label-column',default='injected_scenario_label')
    ap.add_argument('--out',type=Path,default=Path('feature_clustering_results/cluster_behavior/evaluation_summary.json'))
    args=ap.parse_args()
    result=evaluate(pd.read_csv(args.predictions,dtype={'transaction_id':str}),
                    pd.read_csv(args.ground_truth,dtype={'transaction_id':str}),args.label_column)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
