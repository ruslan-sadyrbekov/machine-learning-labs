import json
import unittest

import joblib
import numpy as np
import pandas as pd
from app import app
from run import (
    BASE,
    FEATURES,
    TARGET,
    clean_data,
    evaluate,
    regression_metrics,
    split_data,
)
from sklearn.ensemble import RandomForestRegressor


class HousePriceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(BASE / 'Houses.csv', index_col=0)

    def test_cleaning_and_group_split(self):
        df, report = clean_data(self.raw)
        self.assertEqual(report['raw_rows'], len(self.raw))
        self.assertEqual(report['invalid_rows'], 1)
        self.assertEqual(report['duplicate_rows'], 4)
        self.assertEqual(report['usable_rows'], 120)
        train, test = split_data(df)
        self.assertFalse(set(train['address_group']) & set(test['address_group']))
        self.assertFalse(set(train.index) & set(test.index))
        self.assertEqual(set(train.index) | set(test.index), set(df.index))
        self.assertNotIn('Address', FEATURES)
        self.assertNotIn('Price in KGS', FEATURES)
        self.assertTrue(np.isfinite(df[FEATURES + [TARGET]].to_numpy()).all())

    def test_normalized_addresses_stay_together(self):
        source = self.raw.iloc[:2].copy()
        source['Address'] = ['Main Street 7', '  MAIN   street 7 ']
        source[TARGET] = [40000, 50000]
        clean, counts = clean_data(source)
        self.assertEqual(len(clean), 2)
        self.assertEqual(counts['address_groups'], 1)
        with self.assertRaisesRegex(ValueError, 'distinct addresses'):
            evaluate(source)

    def test_saved_regressor_and_metrics(self):
        df, _ = clean_data(self.raw)
        train, test = split_data(df)
        model = joblib.load(BASE / 'outputs' / 'house_price_model.joblib')
        self.assertIsInstance(model, RandomForestRegressor)
        self.assertEqual(list(model.feature_names_in_), FEATURES)
        predictions = pd.read_csv(BASE / 'outputs' / 'holdout_predictions.csv')
        self.assertEqual(predictions['source_row_index'].tolist(), test.index.tolist())
        self.assertEqual(predictions['actual_usd'].tolist(), test[TARGET].tolist())
        self.assertTrue(np.allclose(predictions['random_forest_usd'], model.predict(test[FEATURES])))
        self.assertTrue((predictions['baseline_usd'] == train[TARGET].median()).all())
        report = json.loads((BASE / 'outputs' / 'metrics.json').read_text('utf-8'))
        for name in ['baseline', 'random_forest']:
            result = regression_metrics(predictions['actual_usd'], predictions[f'{name}_usd'])
            for metric, value in result.items():
                self.assertAlmostEqual(value, report[name][metric])
        self.assertEqual(report['address_group_overlap'], 0)
        ratio = report['random_forest']['mae_usd'] / report['baseline']['mae_usd']
        self.assertAlmostEqual(report['mae_reduction_pct'], 100 * (1 - ratio))
        self.assertFalse((BASE / 'model.pkl').exists())

    def test_flask_form(self):
        client = app.test_client()
        page = client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'Apartment Price Predictor', page.data)
        self.assertNotIn(b'https://www.house.kg', page.data)
        valid = {'Number_of_rooms': '2', 'Area_in_m2': '60', 'Floor': '3'}
        response = client.post('/', data=valid)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Estimated apartment price: $', response.data)
        for field, value in [('Number_of_rooms', '0'), ('Number_of_rooms', '1.5'),
                             ('Area_in_m2', 'nan'), ('Area_in_m2', ''), ('Floor', '-1')]:
            with self.subTest(field=field, value=value):
                response = client.post('/', data={**valid, field: value})
                self.assertEqual(response.status_code, 400)
        response = client.post('/', data={**valid, 'Number_of_rooms': '15'})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'outside the training range', response.data)


if __name__ == '__main__':
    unittest.main()
