"""Educational classification of the recorded heart dataset label."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, roc_auc_score,
                             average_precision_score, RocCurveDisplay, PrecisionRecallDisplay,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
TARGET = 'Heart Attack Risk'
NUMERIC_SOURCE = ['Age', 'Cholesterol', 'Heart Rate', 'Diabetes', 'Family History', 'Smoking',
                  'Obesity', 'Alcohol Consumption', 'Exercise Hours Per Week', 'Previous Heart Problems',
                  'Medication Use', 'Stress Level', 'Sedentary Hours Per Day', 'Income', 'BMI',
                  'Triglycerides', 'Physical Activity Days Per Week', 'Sleep Hours Per Day']
NUMERIC = NUMERIC_SOURCE + ['Sex', 'Diet', 'Systolic_BP', 'Diastolic_BP']
CATEGORICAL = ['Hemisphere', 'Continent']
FEATURES = NUMERIC + CATEGORICAL


def prepare_data(df):
    if df['Patient ID'].isna().any() or not df['Patient ID'].is_unique:
        raise ValueError('Expected one unique patient ID per row.')
    y = pd.to_numeric(df[TARGET], errors='raise')
    if set(y) != {0, 1}:
        raise ValueError('Expected a complete binary target with both classes.')

    # Keep the original features and split blood pressure into two numeric fields.
    X = df[NUMERIC_SOURCE + ['Sex', 'Diet', 'Blood Pressure'] + CATEGORICAL].copy()
    X[NUMERIC_SOURCE] = X[NUMERIC_SOURCE].apply(pd.to_numeric, errors='raise')
    if np.isinf(X[NUMERIC_SOURCE].to_numpy(dtype=float)).any():
        raise ValueError('Numeric features must be finite or missing.')
    X['Sex'] = X['Sex'].map({'Female': 1, 'Male': 0})
    X['Diet'] = X['Diet'].map({'Healthy': 0, 'Average': 1, 'Unhealthy': 2})
    bp = X['Blood Pressure'].astype('string').str.extract(r'^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$')
    if (X['Blood Pressure'].notna() & bp.isna().any(axis=1)).any():
        raise ValueError('Blood Pressure must have a numeric systolic/diastolic format.')
    X[['Systolic_BP', 'Diastolic_BP']] = bp.astype(float)
    return X[FEATURES], y.astype(int)


def split_data(df):
    X, y = prepare_data(df)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def build_pipeline(model):
    # Fit scaling, imputation and category encoding only on training rows.
    numeric = Pipeline([('fill', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    category = Pipeline([('fill', SimpleImputer(strategy='most_frequent')),
                         ('encode', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))])
    preprocessor = ColumnTransformer([('numeric', numeric, NUMERIC),
                                      ('category', category, CATEGORICAL)])
    return Pipeline([('preprocessing', preprocessor), ('model', model)])


def classification_metrics(y_test, y_pred, y_prob):
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'average_precision': float(average_precision_score(y_test, y_prob)),
        'confusion_matrix': confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    }


def evaluate(df):
    X_train, X_test, y_train, y_test = split_data(df)
    model = build_pipeline(LogisticRegression(solver='lbfgs', class_weight='balanced',
                                              max_iter=1000, random_state=42))
    baseline = build_pipeline(DummyClassifier(strategy='most_frequent'))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    model.fit(X_train, y_train)
    baseline.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    iterations = int(model.named_steps['model'].n_iter_[0])
    report = {
        'dataset_rows': len(df), 'training_rows': len(X_train), 'holdout_rows': len(X_test),
        'positive_training_rows': int(y_train.sum()), 'positive_holdout_rows': int(y_test.sum()),
        'holdout_prevalence': float(y_test.mean()), 'cv_roc_auc_mean': float(cv_scores.mean()),
        'cv_roc_auc_std': float(cv_scores.std()), 'threshold': 0.5, 'iterations': iterations,
        'max_iter': 1000, 'converged_within_iteration_limit': iterations < 1000,
        'baseline': classification_metrics(y_test, baseline.predict(X_test), baseline.predict_proba(X_test)[:, 1]),
        'logistic_regression': classification_metrics(y_test, y_pred, y_prob)
    }
    return report, model, X_train, y_train, y_test, y_pred, y_prob


def save_plots(model, X_train, y_train, y_test, y_pred, y_prob, out):
    # A descriptive training-only correlation plot, without patient identifiers.
    correlation = X_train[NUMERIC].assign(**{TARGET: y_train}).corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(correlation, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(correlation)), correlation.columns, fontsize=8)
    ax.set_title('Numeric feature correlations in training data')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / 'correlation_heatmap.png', dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=[0, 1], ax=ax, colorbar=False)
    ax.set_title('Holdout label confusion matrix')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[0], name='Logistic regression')
    axes[0].plot([0, 1], [0, 1], '--', color='gray', label='Chance')
    axes[0].legend()
    PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=axes[1], name='Logistic regression')
    axes[1].axhline(y_test.mean(), linestyle='--', color='gray', label='Positive prevalence')
    axes[1].legend()
    fig.suptitle('Held-out dataset label performance')
    fig.tight_layout()
    fig.savefig(out / 'roc_pr_curves.png', dpi=140)
    plt.close(fig)

    names = [name.split('__', 1)[-1] for name in model.named_steps['preprocessing'].get_feature_names_out()]
    coefficients = pd.Series(model.named_steps['model'].coef_[0], index=names)
    coefficients.to_csv(out / 'coefficients.csv', header=['coefficient'])
    top = coefficients.reindex(coefficients.abs().nlargest(12).index).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#b95656' if value < 0 else '#397f99' for value in top]
    top.plot.barh(ax=ax, color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set(title='Largest absolute model coefficients', xlabel='Fitted log-odds coefficient')
    fig.tight_layout()
    fig.savefig(out / 'coefficients.png', dpi=140)
    plt.close(fig)


def main():
    df = pd.read_csv(BASE / 'data' / 'heart_attack_prediction_dataset.csv')
    report, model, X_train, y_train, y_test, y_pred, y_prob = evaluate(df)
    out = BASE / 'outputs'
    out.mkdir(exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    save_plots(model, X_train, y_train, y_test, y_pred, y_prob, out)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
