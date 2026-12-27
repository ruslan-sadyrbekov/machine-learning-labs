import json
import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from run import BASE, FEATURES, NUMERIC, prepare_data, split_data, build_pipeline, evaluate


class HeartDatasetChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(BASE / 'data' / 'heart_attack_prediction_dataset.csv')

    def test_features_and_split(self):
        X, y = prepare_data(self.df)
        self.assertEqual(len(X), 8763)
        self.assertEqual(list(X.columns), FEATURES)
        self.assertEqual(y.value_counts().to_dict(), {0: 5624, 1: 3139})
        self.assertNotIn('Patient ID', X)
        self.assertNotIn('Country', X)
        self.assertNotIn('Blood Pressure', X)
        a, b, y_train, y_test = split_data(self.df)
        self.assertEqual((len(a), len(b)), (7010, 1753))
        self.assertFalse(set(a.index) & set(b.index))
        self.assertLess(abs(y_train.mean() - y_test.mean()), 0.01)

    def test_train_only_preprocessing_and_invalid_bp(self):
        X_train, X_test, y_train, _ = split_data(self.df)
        model = build_pipeline(LogisticRegression(max_iter=1000))
        model.fit(X_train, y_train)
        preprocessing = model.named_steps['preprocessing']
        numeric = preprocessing.named_transformers_['numeric']
        self.assertAlmostEqual(numeric.named_steps['scale'].mean_[NUMERIC.index('Income')], X_train['Income'].mean())
        self.assertNotAlmostEqual(numeric.named_steps['scale'].mean_[NUMERIC.index('Income')], self.df['Income'].mean())
        row = X_test.iloc[:1].copy()
        row['Age'] = np.nan
        row['Continent'] = 'Unknown'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            self.assertTrue(np.isfinite(preprocessing.transform(row)).all())
        df = self.df.copy()
        df.loc[0, 'Blood Pressure'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'Blood Pressure'):
            prepare_data(df)

    def test_model_metrics_and_convergence(self):
        report, _, _, _, y_test, y_pred, y_prob = evaluate(self.df)
        saved = json.loads((BASE / 'outputs' / 'metrics.json').read_text('utf-8'))
        self.assertEqual(report['holdout_rows'], len(y_test))
        self.assertTrue(report['converged_within_iteration_limit'])
        self.assertTrue(np.isfinite(y_prob).all() and ((0 <= y_prob) & (y_prob <= 1)).all())
        self.assertTrue(set(y_pred) <= {0, 1})
        self.assertEqual(report['baseline']['roc_auc'], 0.5)
        for model in ['baseline', 'logistic_regression']:
            for metric in ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']:
                self.assertAlmostEqual(report[model][metric], saved[model][metric], delta=1e-8)
            self.assertEqual(report[model]['confusion_matrix'], saved[model]['confusion_matrix'])
        for file in ['confusion_matrix.png', 'roc_pr_curves.png', 'coefficients.png', 'correlation_heatmap.png']:
            self.assertTrue((BASE / 'outputs' / file).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))


if __name__ == '__main__':
    unittest.main()
