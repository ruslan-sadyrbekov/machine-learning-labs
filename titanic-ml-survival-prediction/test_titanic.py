import json
import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from run import BASE, FEATURES, NUMERIC, load_datasets, split_data, build_pipeline


class TitanicChecks(unittest.TestCase):
    def setUp(self):
        self.df, self.kaggle_test = load_datasets()

    def test_dataset_and_split(self):
        self.assertEqual((len(self.df), len(self.kaggle_test)), (891, 418))
        self.assertFalse(set(self.df.PassengerId) & set(self.kaggle_test.PassengerId))
        self.assertNotIn('Survived', self.kaggle_test)
        X_train, X_test, y_train, y_test = split_data(self.df)
        self.assertEqual((len(X_train), len(X_test)), (668, 223))
        self.assertFalse(set(X_train.index) & set(X_test.index))
        self.assertEqual(set(X_train.index) | set(X_test.index), set(self.df.index))
        self.assertEqual(list(X_train.columns), FEATURES)
        self.assertLess(abs(y_train.mean() - y_test.mean()), 0.01)
        pd.testing.assert_frame_equal(X_train, split_data(self.df)[0])

    def test_preprocessing_fitted_on_training_rows(self):
        X_train, X_test, y_train, _ = split_data(self.df)
        pipeline = build_pipeline(RandomForestClassifier(n_estimators=5, random_state=0))
        pipeline.fit(X_train, y_train)
        preprocessor = pipeline.named_steps['preprocessing']
        mean_age = preprocessor.named_transformers_['numeric'].statistics_[NUMERIC.index('Age')]
        self.assertAlmostEqual(mean_age, X_train['Age'].mean())
        self.assertNotAlmostEqual(mean_age, self.df['Age'].mean())
        row = X_test.iloc[:1].copy()
        row['Age'] = np.nan
        row['Fare'] = np.nan
        row['Embarked'] = 'unknown_port'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            transformed = preprocessor.transform(row)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertIn('category__Sex_female', preprocessor.get_feature_names_out())

    def test_holdout_report_and_submission(self):
        report = json.loads((BASE / 'outputs' / 'metrics.json').read_text('utf-8'))
        predictions = pd.read_csv(BASE / 'outputs' / 'holdout_predictions.csv')
        _, _, _, y_test = split_data(self.df)
        self.assertEqual(predictions['PassengerId'].tolist(), self.df.loc[y_test.index, 'PassengerId'].tolist())
        self.assertEqual(predictions['Survived'].tolist(), y_test.tolist())
        for name, values in report['models'].items():
            self.assertAlmostEqual(accuracy_score(predictions['Survived'], predictions[name]), values['accuracy'])
            self.assertEqual(confusion_matrix(predictions['Survived'], predictions[name], labels=[0, 1]).tolist(),
                             values['confusion_matrix'])
            self.assertEqual(len(values['cv_accuracy_folds']), 5)
        candidates = ['random_forest', 'gradient_boosting', 'xgboost']
        selected = max(candidates, key=lambda name: report['models'][name]['cv_accuracy_mean'])
        self.assertEqual(report['selected_by_training_cv'], selected)
        submission = pd.read_csv(BASE / 'outputs' / 'submission.csv')
        self.assertEqual(list(submission.columns), ['PassengerId', 'Survived'])
        self.assertEqual(submission['PassengerId'].tolist(), self.kaggle_test['PassengerId'].tolist())
        self.assertTrue(submission['Survived'].isin([0, 1]).all())
        self.assertEqual(len(submission), 418)
        self.assertFalse(report['kaggle_test_labels_available'])
        for name in candidates:
            image = BASE / 'outputs' / f'feature_importance_{name}.png'
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))


if __name__ == '__main__':
    unittest.main()
