"""Compare three Titanic survival classifiers with train-only preprocessing."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent
RANDOM_STATE = 0
NUMERIC = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
CATEGORICAL = ['Sex', 'Embarked']
FEATURES = NUMERIC + CATEGORICAL


def load_datasets(base=BASE):
    df = pd.read_csv(base / 'datasets' / 'train.csv')
    kaggle_test = pd.read_csv(base / 'datasets' / 'test.csv')
    required = set(FEATURES + ['PassengerId'])
    if not required <= set(df.columns) or not required <= set(kaggle_test.columns):
        raise ValueError('Missing required Titanic columns.')
    if 'Survived' not in df or set(df['Survived']) != {0, 1} or 'Survived' in kaggle_test:
        raise ValueError('Expected binary training labels and unlabelled Kaggle test data.')
    for table in (df, kaggle_test):
        if table['PassengerId'].isna().any() or not table['PassengerId'].is_unique:
            raise ValueError('Passenger IDs must be unique and present.')
    if set(df['PassengerId']) & set(kaggle_test['PassengerId']):
        raise ValueError('Training and Kaggle test passenger IDs overlap.')
    return df, kaggle_test


def split_data(df):
    X = df[FEATURES].copy()
    y = df['Survived']
    return train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)


def build_pipeline(model):
    # Fit the missing-value replacements and categorical encoding inside each split.
    categorical_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(categories=[['male', 'female'], ['C', 'Q', 'S']],
                                 drop='if_binary', handle_unknown='ignore', sparse_output=False))
    ])
    preprocessing = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='mean'), NUMERIC),
        ('category', categorical_pipeline, CATEGORICAL)
    ])
    return Pipeline([('preprocessing', preprocessing), ('model', model)])


def get_models():
    # Use the configured estimators, including the original random state and tree counts.
    return {
        'baseline': DummyClassifier(strategy='most_frequent'),
        'random_forest': RandomForestClassifier(random_state=RANDOM_STATE, criterion='gini',
                                                n_estimators=100, n_jobs=1),
        'gradient_boosting': GradientBoostingClassifier(random_state=RANDOM_STATE, n_estimators=100,
                                                        max_depth=4),
        'xgboost': XGBClassifier(random_state=RANDOM_STATE, n_estimators=100, eval_metric='logloss', n_jobs=2)
    }


def evaluate(df):
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = get_models()
    pipelines = {}
    metrics = {}

    # Compare candidates on training folds before looking at the holdout scores.
    for name, model in models.items():
        pipeline = build_pipeline(model)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy')
        pipelines[name] = pipeline
        metrics[name] = {'cv_accuracy_mean': float(scores.mean()), 'cv_accuracy_std': float(scores.std()),
                         'cv_accuracy_folds': scores.tolist()}
    candidates = ['random_forest', 'gradient_boosting', 'xgboost']
    selected = max(candidates, key=lambda name: metrics[name]['cv_accuracy_mean'])

    predictions = pd.DataFrame({'PassengerId': df.loc[y_test.index, 'PassengerId'], 'Survived': y_test})
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        # The manual correct / total calculation from the original notebook.
        correct = int((y_pred == y_test.to_numpy()).sum())
        metrics[name].update({
            'correct': correct,
            'accuracy': correct / len(y_test),
            'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, zero_division=0)),
            'f1': float(f1_score(y_test, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_test, probabilities)),
            'confusion_matrix': confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
        })
        assert np.isclose(metrics[name]['accuracy'], accuracy_score(y_test, y_pred))
        predictions[name] = y_pred

    report = {'labelled_rows': len(df), 'training_rows': len(X_train), 'holdout_rows': len(X_test),
              'random_state': RANDOM_STATE, 'cv_folds': 5, 'selected_by_training_cv': selected,
              'features': FEATURES, 'models': metrics}
    return report, pipelines, predictions


def plot_importance(pipeline, name, filename):
    names = pipeline.named_steps['preprocessing'].get_feature_names_out()
    importances = pipeline.named_steps['model'].feature_importances_
    order = np.argsort(importances)
    names = [name.split('__', 1)[-1] for name in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([names[i] for i in order], importances[order], color='#397f99')
    ax.set(title=f'Feature importance: {name} (training partition)', xlabel='Model feature importance')
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)


def main():
    df, kaggle_test = load_datasets()
    report, pipelines, predictions = evaluate(df)
    selected = report['selected_by_training_cv']
    out = BASE / 'outputs'
    out.mkdir(exist_ok=True)
    predictions.to_csv(out / 'holdout_predictions.csv', index=False)
    for name in ['random_forest', 'gradient_boosting', 'xgboost']:
        plot_importance(pipelines[name], name, out / f'feature_importance_{name}.png')

    # Refit the CV-selected model on all labelled rows for the unlabelled Kaggle file.
    final_model = clone(pipelines[selected]).fit(df[FEATURES], df['Survived'])
    submission = pd.DataFrame({'PassengerId': kaggle_test['PassengerId'],
                               'Survived': final_model.predict(kaggle_test[FEATURES]).astype(int)})
    submission.to_csv(out / 'submission.csv', index=False)
    report['kaggle_prediction_rows'] = len(submission)
    report['kaggle_test_labels_available'] = False
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f"Training: {report['training_rows']}; labelled holdout: {report['holdout_rows']}")
    for name, values in report['models'].items():
        print(f"{name}: CV {values['cv_accuracy_mean']:.2%}, holdout {values['accuracy']:.2%}, F1 {values['f1']:.3f}")
    print('Selected by training CV:', selected)
    print('Kaggle predictions:', len(submission), '(unlabelled, local file only)')


if __name__ == '__main__':
    main()
