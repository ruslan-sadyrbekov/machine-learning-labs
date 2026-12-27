"""Train the two small models for the Machine Learning Playground."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, mean_absolute_error,
                             root_mean_squared_error, r2_score)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
IRIS_FEATURES = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
HOUSE_FEATURES = ['area']


def load_datasets(base=BASE):
    iris_raw = pd.read_csv(base / 'data' / 'iris.csv')
    house_raw = pd.read_csv(base / 'data' / 'house_bishkek.csv')
    # Id is a row identifier. Remove duplicate measurement/label and area/price pairs.
    iris = iris_raw[IRIS_FEATURES + ['Species']].drop_duplicates().reset_index(drop=True)
    house = house_raw[HOUSE_FEATURES + ['price_usd']].drop_duplicates().reset_index(drop=True)
    if iris.empty or house.empty or iris.isna().any().any() or house.isna().any().any():
        raise ValueError('Expected complete local teaching data.')
    if (not np.isfinite(iris[IRIS_FEATURES].to_numpy(dtype=float)).all()
            or not np.isfinite(house.to_numpy(dtype=float)).all()
            or (iris[IRIS_FEATURES] <= 0).any().any() or (house <= 0).any().any()):
        raise ValueError('Expected positive finite numeric values.')
    if set(iris['Species']) != {'Iris-setosa', 'Iris-versicolor', 'Iris-virginica'}:
        raise ValueError('Unexpected Iris classes.')
    if (iris.groupby(IRIS_FEATURES)['Species'].nunique() > 1).any():
        raise ValueError('Identical Iris measurements have conflicting labels.')
    return {'Classification': iris, 'Regression': house}, {
        'Classification': {'raw_rows': len(iris_raw), 'duplicate_rows': len(iris_raw) - len(iris)},
        'Regression': {'raw_rows': len(house_raw), 'duplicate_rows': len(house_raw) - len(house)}
    }


def training_ranges(X_train):
    return {col: [float(X_train[col].min()), float(X_train[col].max())] for col in X_train.columns}


def train_classification(df):
    X = df[IRIS_FEATURES]
    y = df['Species']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model = Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=1000))])
    baseline = DummyClassifier(strategy='most_frequent')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    model.fit(X_train, y_train)
    baseline.fit(X_train, y_train)
    predictions = model.predict(X_test)
    base_pred = baseline.predict(X_test)
    labels = model.classes_.tolist()
    report = {'training_rows': len(X_train), 'holdout_rows': len(X_test),
              'features': IRIS_FEATURES, 'training_ranges': training_ranges(X_train), 'classes': labels,
              'training_cv_accuracy': float(cv_scores.mean()),
              'accuracy': float(accuracy_score(y_test, predictions)),
              'macro_f1': float(f1_score(y_test, predictions, average='macro')),
              'baseline_accuracy': float(accuracy_score(y_test, base_pred)),
              'baseline_macro_f1': float(f1_score(y_test, base_pred, average='macro', zero_division=0)),
              'confusion_matrix': confusion_matrix(y_test, predictions, labels=labels).tolist()}
    result = pd.DataFrame({'cleaned_row_index': y_test.index, 'actual': y_test.to_numpy(),
                           'prediction': predictions, 'baseline': base_pred})
    return model, report, result


def train_regression(df):
    X = df[HOUSE_FEATURES]
    y = df['price_usd']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model = LinearRegression()
    baseline = DummyRegressor(strategy='median')
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = -cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_absolute_error')
    model.fit(X_train, y_train)
    baseline.fit(X_train, y_train)
    predictions = model.predict(X_test)
    base_pred = baseline.predict(X_test)
    report = {'training_rows': len(X_train), 'holdout_rows': len(X_test),
              'features': HOUSE_FEATURES, 'training_ranges': training_ranges(X_train),
              'training_cv_mae_usd': float(cv_scores.mean()),
              'mae_usd': float(mean_absolute_error(y_test, predictions)),
              'rmse_usd': float(root_mean_squared_error(y_test, predictions)),
              'r2': float(r2_score(y_test, predictions)),
              'baseline_mae_usd': float(mean_absolute_error(y_test, base_pred)),
              'baseline_rmse_usd': float(root_mean_squared_error(y_test, base_pred))}
    result = pd.DataFrame({'cleaned_row_index': y_test.index, 'actual_usd': y_test.to_numpy(),
                           'prediction_usd': predictions, 'baseline_usd': base_pred})
    return model, report, result


def main():
    datasets, report = load_datasets()
    out = BASE / 'outputs'
    out.mkdir(exist_ok=True)
    for problem, train in [('Classification', train_classification), ('Regression', train_regression)]:
        model, results, predictions = train(datasets[problem])
        report[problem].update(results)
        name = problem.lower()
        joblib.dump(model, out / f'{name}_model.joblib', compress=3)
        predictions.to_csv(out / f'{name}_holdout.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
