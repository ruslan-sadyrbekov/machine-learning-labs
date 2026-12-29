"""Estimate apartment listing prices with a regression model."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score

BASE = Path(__file__).resolve().parent
FEATURES = ['Number of rooms', 'Area (in m2)', 'Floor']
TARGET = 'Price in USD'


def clean_data(df):
    # Keep the original three predictors and the USD target. Address is for splitting only.
    # The source CSV index repeats on scraped pages. Keep a unique row position for auditing.
    data = df[FEATURES + ['Address', TARGET]].copy().reset_index(drop=True)
    data[FEATURES + [TARGET]] = data[FEATURES + [TARGET]].apply(pd.to_numeric, errors='coerce')
    data['address_group'] = data['Address'].astype('string').str.casefold().str.split().str.join(' ')
    complete = np.isfinite(data[FEATURES + [TARGET]].to_numpy(dtype=float)).all(axis=1)
    valid = (complete & (data['Number of rooms'] > 0) & (data['Number of rooms'] % 1 == 0)
             & (data['Area (in m2)'] > 0) & (data['Floor'] >= 0) & (data['Floor'] % 1 == 0)
             & (data[TARGET] > 0) & data['address_group'].fillna('').ne(''))
    data = data.loc[valid].copy()
    invalid_rows = len(df) - len(data)
    # Ignore the source row index and exchange-rate duplicate target when deduplicating listings.
    data = data.drop_duplicates(subset=FEATURES + ['address_group', TARGET])
    duplicate_rows = len(df) - invalid_rows - len(data)
    summary = {'raw_rows': len(df), 'invalid_rows': invalid_rows, 'duplicate_rows': duplicate_rows,
               'usable_rows': len(data), 'address_groups': int(data['address_group'].nunique())}
    return data[FEATURES + [TARGET, 'address_group']], summary


def split_data(data):
    # Keep listings with the same normalized address on one side of the holdout.
    groups = data['address_group']
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    train, test = next(splitter.split(data, groups=groups))
    return data.iloc[train].copy(), data.iloc[test].copy()


def regression_metrics(y_test, predictions):
    return {'mae_usd': float(mean_absolute_error(y_test, predictions)),
            'rmse_usd': float(root_mean_squared_error(y_test, predictions)),
            'r2': float(r2_score(y_test, predictions))}


def evaluate(df):
    data, summary = clean_data(df)
    if summary['address_groups'] < 7:
        raise ValueError('Need at least seven distinct addresses for the holdout and five training folds.')
    train, test = split_data(data)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    groups = train['address_group']
    model = RandomForestRegressor(random_state=0, n_estimators=100, n_jobs=1)
    baseline = DummyRegressor(strategy='median')
    cv = GroupKFold(n_splits=5)
    report = dict(summary)
    report.update({'training_rows': len(train), 'holdout_rows': len(test),
                   'training_address_groups': int(groups.nunique()),
                   'holdout_address_groups': int(test['address_group'].nunique()),
                   'address_group_overlap': len(set(groups) & set(test['address_group'])),
                   'training_ranges': {col: [float(X_train[col].min()), float(X_train[col].max())]
                                       for col in FEATURES}})
    result = pd.DataFrame({'source_row_index': test.index, 'actual_usd': y_test.to_numpy()})
    for name, estimator in [('baseline', baseline), ('random_forest', model)]:
        scores = -cross_val_score(estimator, X_train, y_train, groups=groups, cv=cv,
                                  scoring='neg_mean_absolute_error')
        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        report[name] = regression_metrics(y_test, predictions)
        report[name]['training_cv_mae_usd'] = float(scores.mean())
        report[name]['training_cv_mae_std_usd'] = float(scores.std())
        result[f'{name}_usd'] = predictions
    median_mae = report['baseline']['mae_usd']
    difference = median_mae - report['random_forest']['mae_usd']
    report['mae_reduction_pct'] = 100 * difference / median_mae if median_mae else None
    return report, model, result


def main(evaluate_only=None):
    df = pd.read_csv(evaluate_only or BASE / 'Houses.csv')
    report, model, predictions = evaluate(df)
    if evaluate_only:
        # A separate dataset should never replace the model used by the demo.
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    out = BASE / 'outputs'
    out.mkdir(exist_ok=True)
    predictions.to_csv(out / 'holdout_predictions.csv', index=False)
    # Save only the regressor fitted on this training split.
    joblib.dump(model, out / 'house_price_model.joblib', compress=3)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(6, 5))
    actual = predictions['actual_usd']
    predicted = predictions['random_forest_usd']
    lower, upper = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.scatter(actual, predicted, alpha=0.6, color='#397f99')
    ax.plot([lower, upper], [lower, upper], '--', color='gray')
    ax.set(title='Held-out historical listing prices', xlabel='Actual USD', ylabel='Estimated USD')
    fig.tight_layout()
    fig.savefig(out / 'actual_vs_predicted.png', dpi=140)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-only', type=Path, metavar='CSV',
                        help='Print aggregate metrics without saving any model or predictions.')
    main(parser.parse_args().evaluate_only)
