"""Unit-level regression checks for fixed-cluster anomaly scoring V4.

No external input files needed; does not test the 118M-row DuckDB pipeline.
Run: python -m unittest discover -s tests -v
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = load('fraud_v4_scoring_test', '09_transaction_profile_anomaly_dynamic_k.py')
diagnostic = load('fraud_v4_freq_diag_test', '09c_frequency_metric_diagnostics.py')
evalmod = load('fraud_v4_eval_test', '09_evaluate_pattern_flags.py')
wrapper = load('fraud_v4_skip_test', '09_score_100k_skip_unknown.py')
ablation = load('fraud_v4_ablation_test', '09b_activity_ablation_from_predictions.py')


def pattern(tx_type='card_purchase'):
    return {'cluster_id': 1, 'transaction_type': tx_type,
            'original_currency': 'USD',
            'receiving_currency': 'INR' if tx_type == 'cross_currency_transfer' else '__NA__',
            'transaction_purpose': 'tuition' if tx_type == 'cross_currency_transfer' else '__NA__',
            'payment_medium': 'p1' if tx_type == 'cross_currency_transfer' else '__NA__',
            'transaction_count': 100, 'customer_count': 5,
            'amount_lower_usd': 1, 'amount_upper_usd': 500}


def transactions(n=3, tx_type='card_purchase', amount=40):
    result = []
    for i in range(n):
        entry = {'transaction_id': f'T{i}', 'person_id': 'CUSTOMER',
                 'timestamp': f'2024-04-01 09:0{i}:00',
                 'transaction_type': tx_type, 'original_currency': 'USD',
                 'amount_usd': amount}
        if tx_type == 'cross_currency_transfer':
            entry.update(receiving_currency='INR', transaction_purpose='tuition',
                         payment_medium='p1')
        result.append(entry)
    return pd.DataFrame(result)


def references(tx_upper=2, fx_upper=100, expense_upper=100,
               n_ref=50, complete_years=0):
    rows = []
    for grain, phase in [('day', 2), ('month', 1), ('year', 92)]:
        rows.append({'cluster_id': 1, 'grain': grain, 'phase': phase,
                     'reference_observations': n_ref,
                     'count_upper': tx_upper, 'fx_count_upper': fx_upper,
                     'credit_expense_upper': expense_upper})
    return pd.DataFrame(rows)


class AlignedFrequencyTest(unittest.TestCase):
    def setUp(self):
        self.assign = pd.DataFrame({'person_id': ['CUSTOMER'], 'cluster_id': [1]})
        self.patterns = pd.DataFrame([pattern(), pattern('cross_currency_transfer')])
        self.limits = pd.DataFrame([{'cluster_id': 1, 'grain': g,
                                     'count_upper': 100, 'fx_count_upper': 100,
                                     'credit_expense_upper': 100000}
                                    for g in scorer.GRAINS])
        self.meta = {'train_cutoff_exclusive': '2024-01-01',
                     'method': 'fixed_customer_cluster_joint_transaction_pattern_match_v4',
                     'min_support': 20, 'min_customers': 2,
                     'aligned_hour_bin_width': 4, 'min_activity_reference': 30,
                     'complete_calendar_years': 0}

    def score(self, tx=None, *, policy='report-only', complete=False,
              aligned=None, seed=None, meta=None):
        return scorer.score_transactions(
            tx if tx is not None else transactions(), self.assign,
            self.patterns, self.limits, meta or self.meta, seed,
            aligned_limits=aligned, activity_policy=policy,
            complete_stream=complete)

    def test_default_report_only_no_veto(self):
        out = self.score()
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 0, 0])
        self.assertTrue(out.day_tx_count_aligned_exceeded.isna().all())
        self.assertEqual(set(out.day_aligned_reference_status), {'UNVERIFIED_STREAM'})

    def test_aligned_requires_complete_stream(self):
        with self.assertRaisesRegex(ValueError, 'complete-stream'):
            self.score(policy='aligned', aligned=references())
        with self.assertRaisesRegex(ValueError, 'complete-stream'):
            self.score(policy='strict')

    def test_aligned_tx_burst(self):
        out = self.score(policy='aligned', complete=True, aligned=references())
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 0, 1])
        self.assertEqual(out.iloc[2].reason, 'DAY_TX_COUNT_ALIGNED_ACTIVITY_EXCEEDED')
        self.assertEqual(out.day_tx_count_aligned_exceeded.tolist(), [False, False, True])
        self.assertEqual(out.year_aligned_reference_status.tolist(),
                         ['NO_COMPLETE_TRAINING_YEAR'] * 3)

    def test_diagnostic_report_only_certified_stream(self):
        out = self.score(complete=True, aligned=references())
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 0, 0])
        self.assertTrue(bool(out.iloc[2].day_tx_count_aligned_exceeded))
        metrics, coverage, _ = diagnostic.analyze(out)
        self.assertIn('CHECKED', set(coverage.reference_status))
        self.assertTrue(len(metrics) > 0)

    def test_fx_count_independent(self):
        out = self.score(transactions(2, 'cross_currency_transfer', 40),
                         policy='aligned', complete=True,
                         aligned=references(tx_upper=100, fx_upper=1, expense_upper=10000))
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 1])
        self.assertEqual(out.iloc[1].reason, 'DAY_FX_COUNT_ALIGNED_ACTIVITY_EXCEEDED')

    def test_credit_expenditure_independent(self):
        out = self.score(transactions(2, 'card_purchase', 60),
                         policy='aligned', complete=True,
                         aligned=references(tx_upper=100, fx_upper=100, expense_upper=100))
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 1])
        self.assertEqual(out.iloc[1].reason, 'DAY_CREDIT_EXPENSE_ALIGNED_ACTIVITY_EXCEEDED')

    def test_low_reference_support_never_vetoes(self):
        out = self.score(policy='aligned', complete=True, aligned=references(n_ref=2))
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 0, 0])
        self.assertEqual(set(out.day_aligned_reference_status), {'INSUFFICIENT_REFERENCE'})
        self.assertTrue(out.day_tx_count_aligned_exceeded.isna().all())

    def test_no_reference_never_vetoes(self):
        out = self.score(policy='aligned', complete=True,
                         aligned=references().iloc[0:0])
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 0, 0])
        self.assertEqual(set(out.day_aligned_reference_status), {'NO_REFERENCE'})

    def test_legacy_strict_is_separate(self):
        limits = self.limits.copy()
        limits.loc[limits.grain.eq('day'), 'count_upper'] = 1
        out = scorer.score_transactions(transactions(2), self.assign,
                                        self.patterns, limits, self.meta,
                                        activity_policy='strict', complete_stream=True)
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 1])
        self.assertEqual(out.iloc[1].reason, 'DAY_ACTIVITY_OUTSIDE_CLUSTER_PATTERN')

    def test_missing_fx_context_is_unscorable(self):
        tx = transactions(1, 'cross_currency_transfer').drop(columns='transaction_purpose')
        out = self.score(tx)
        self.assertEqual(out.iloc[0].match_status, 'UNSCORABLE')
        self.assertTrue(pd.isna(out.iloc[0].predicted_anomaly))

    def test_no_synthetic_truth_used_for_scoring(self):
        tx = transactions(2).assign(is_anomaly=[1, 0], is_fraud=[1, 0])
        out = self.score(tx)
        self.assertEqual(out.predicted_anomaly.tolist(), [0, 0])
        self.assertNotIn('is_anomaly', out.columns)

    def test_history_timestamp_leakage(self):
        meta = dict(self.meta, train_cutoff_exclusive=None,
                    history_end_timestamp='2024-05-01')
        with self.assertRaisesRegex(ValueError, 'training history'):
            self.score(meta=meta)

    def test_diagnostic_with_custom_truth_column(self):
        pred = self.score()
        truth = pd.DataFrame({'transaction_id': pred.transaction_id,
                              'is_anomaly': [0, 1, 1]})
        metrics, coverage, reasons = diagnostic.analyze(pred, truth, 'is_anomaly')
        self.assertGreater(len(metrics), 0)
        self.assertIn('UNVERIFIED_STREAM', set(coverage.reference_status))
        evaluation = evalmod.evaluate(pred, truth, 'is_anomaly')
        self.assertEqual(evaluation['evaluated_transactions'], 3)
        self.assertEqual(evaluation['label_column'], 'is_anomaly')

    def test_ablation_recognizes_v4_aligned_reason(self):
        out = self.score(policy='aligned', complete=True, aligned=references())
        updated = ablation.ablate(out)
        self.assertEqual(updated.predicted_anomaly.tolist(), [0, 0, 0])
        self.assertEqual(updated.baseline_predicted_anomaly.tolist(), [0, 0, 1])
        self.assertTrue(bool(updated.iloc[2].activity_veto_ablation))

    def test_wrapper_without_any_known_customers_has_v4_columns(self):
        base = pd.DataFrame({'transaction_id': ['X'], 'person_id': ['UNKNOWN']})
        out = wrapper.assemble_output(base, pd.DataFrame(), pd.Series([False]))
        self.assertIn('year_credit_expense_aligned_exceeded', out)
        self.assertEqual(out.loc[0, 'reason'], 'UNKNOWN_CUSTOMER_NO_CLUSTER')

    def test_wrapper_preserves_version4_fields(self):
        base = pd.DataFrame({'transaction_id': ['A', 'B'],
                             'person_id': ['CUSTOMER', 'UNKNOWN']})
        scored = self.score(transactions(1)).copy()
        scored.loc[0, 'transaction_id'] = 'A'
        result = wrapper.assemble_output(base, scored, pd.Series([True, False]))
        self.assertIn('day_tx_count_aligned_exceeded', result)
        self.assertEqual(result.loc[1, 'reason'], 'UNKNOWN_CUSTOMER_NO_CLUSTER')
        self.assertEqual(result.predicted_anomaly.isna().sum(), 1)


if __name__ == '__main__':
    unittest.main()
