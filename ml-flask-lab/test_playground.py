import base64
import json
import re
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error
from run import BASE, IRIS_FEATURES, HOUSE_FEATURES, load_datasets, train_classification, train_regression
from app import app


class PlaygroundChecks(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_data_and_saved_models(self):
        datasets, counts = load_datasets()
        self.assertEqual(counts['Classification']['raw_rows'], 150)
        self.assertEqual(counts['Regression'], {'raw_rows': 125, 'duplicate_rows': 5})
        for name, df in datasets.items():
            self.assertEqual(len(df), counts[name]['raw_rows'] - counts[name]['duplicate_rows'])
            self.assertFalse(df.duplicated().any())
        self.assertNotIn('Id', datasets['Classification'])
        report = json.loads((BASE / 'outputs' / 'metrics.json').read_text('utf-8'))
        for problem, train, columns in [('Classification', train_classification, IRIS_FEATURES),
                                        ('Regression', train_regression, HOUSE_FEATURES)]:
            _, scores, result = train(datasets[problem])
            saved = pd.read_csv(BASE / 'outputs' / f'{problem.lower()}_holdout.csv')
            pd.testing.assert_frame_equal(result, saved, check_exact=False)
            self.assertEqual(scores, {key: report[problem][key] for key in scores})
            model = joblib.load(BASE / 'outputs' / f'{problem.lower()}_model.joblib')
            X = datasets[problem].loc[saved['cleaned_row_index'], columns]
            predictions = model.predict(X)
            training = datasets[problem].drop(index=saved['cleaned_row_index'])
            self.assertEqual(len(training), scores['training_rows'])
            if problem == 'Classification':
                self.assertTrue(np.allclose(model.named_steps['scaler'].mean_, training[columns].mean()))
                self.assertAlmostEqual(accuracy_score(saved['actual'], predictions), scores['accuracy'])
            else:
                self.assertAlmostEqual(mean_absolute_error(saved['actual_usd'], predictions), scores['mae_usd'])

    def assert_plot(self, response):
        self.assertEqual(response.status_code, 200)
        data = re.search(rb'data:image/png;base64,([A-Za-z0-9+/=]+)', response.data)
        self.assertIsNotNone(data)
        self.assertTrue(base64.b64decode(data.group(1)).startswith(b'\x89PNG\r\n\x1a\n'))
        self.assertIn(b'name="x_column"', response.data)
        self.assertIn(b'name="y_column"', response.data)

    def test_selection_and_independent_axes(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.post('/choose', data={'problem': 'unknown'}).status_code, 400)
        a, b = app.test_client(), app.test_client()
        self.assertIn(b'Classification', a.post('/choose', data={'problem': 'Classification'}).data)
        self.assertIn(b'Regression', b.post('/choose', data={'problem': 'Regression'}).data)
        # A second client selecting another problem must not change the first client's axes.
        self.assert_plot(a.post('/axes', data={'problem': 'Classification', 'x_column': 'PetalLengthCm', 'y_column': 'SepalLengthCm'}))
        self.assert_plot(b.post('/axes', data={'problem': 'Regression', 'x_column': 'area', 'y_column': 'price_usd'}))
        self.assert_plot(a.post('/axes', data={'problem': 'Classification', 'x_column': 'SepalWidthCm', 'y_column': 'PetalWidthCm'}))
        for bad in [{'problem': 'Classification', 'x_column': 'Id', 'y_column': 'SepalWidthCm'},
                    {'problem': 'Regression', 'x_column': 'area', 'y_column': 'area'},
                    {'problem': 'unknown', 'x_column': 'area', 'y_column': 'price_usd'}]:
            self.assertEqual(a.post('/axes', data=bad).status_code, 400)

    def test_predictions_and_validation(self):
        valid = {'problem': 'Classification', 'SepalLengthCm': '5.1', 'SepalWidthCm': '3.5',
                 'PetalLengthCm': '1.4', 'PetalWidthCm': '0.2'}
        response = self.client.post('/predict', data=valid)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Predicted species: Iris-setosa', response.data)
        response = self.client.post('/predict', data={'problem': 'Regression', 'area': '60'})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Estimated example price: $', response.data)
        for value in ['', 'nan', 'inf', '-2']:
            self.assertEqual(self.client.post('/predict', data={**valid, 'PetalWidthCm': value}).status_code, 400)
            self.assertEqual(self.client.post('/predict', data={'problem': 'Regression', 'area': value}).status_code, 400)
        self.assertEqual(self.client.post('/predict', data={'problem': 'unknown'}).status_code, 400)
        response = self.client.post('/predict', data={'problem': 'Regression', 'area': '250'})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'outside the training data range', response.data)


if __name__ == '__main__':
    unittest.main()
