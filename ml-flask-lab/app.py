import base64
import json
import math
from io import BytesIO

from flask import Flask, render_template, request
from matplotlib.figure import Figure
import joblib
import pandas as pd
from run import BASE, IRIS_FEATURES, HOUSE_FEATURES, load_datasets

app = Flask(__name__)
PROBLEMS = ['Regression', 'Classification']
try:
    DATASETS, _ = load_datasets()
except FileNotFoundError:
    DATASETS = {}
PREDICTORS = {'Regression': HOUSE_FEATURES, 'Classification': IRIS_FEATURES}
AXES = {'Regression': HOUSE_FEATURES + ['price_usd'], 'Classification': IRIS_FEATURES}

# Only load the two newly trained local models from run.py.
MODELS = {}
for problem in PROBLEMS:
    path = BASE / 'outputs' / f'{problem.lower()}_model.joblib'
    if path.is_file():
        MODELS[problem] = joblib.load(path)
metrics_path = BASE / 'outputs' / 'metrics.json'
METRICS = json.loads(metrics_path.read_text(encoding='utf-8')) if metrics_path.is_file() else {}


def show_problem(problem, x_column=None, y_column=None, plot=None, prediction=None, error=None, warning=None):
    df = DATASETS[problem]
    x_column = x_column or AXES[problem][0]
    y_column = y_column or AXES[problem][1]
    return render_template(problem.lower() + '.html', problem=problem,
                           df=df.head().to_html(index=False), info=df.describe().round(2).to_html(),
                           x_columns=AXES[problem], x_column=x_column, y_column=y_column,
                           plot=plot, prediction=prediction, error=error, warning=warning,
                           metrics=METRICS.get(problem))


@app.before_request
def check_demo_data():
    if request.endpoint in {'index', 'choose', 'axes', 'predict'} and not DATASETS:
        return render_template('missing.html'), 503


@app.route('/')
def index():
    return render_template('index.html', problems=PROBLEMS)


@app.route('/choose', methods=['POST'])
def choose():
    problem = request.form.get('problem')
    if problem not in PROBLEMS:
        return render_template('index.html', problems=PROBLEMS, error='Choose a valid problem.'), 400
    return show_problem(problem, AXES[problem][0], AXES[problem][1])


@app.route('/axes', methods=['POST'])
def axes():
    problem = request.form.get('problem')
    if problem not in PROBLEMS:
        return render_template('index.html', problems=PROBLEMS, error='Choose a valid problem.'), 400
    x_column = request.form.get('x_column')
    y_column = request.form.get('y_column')
    if x_column not in AXES[problem] or y_column not in AXES[problem] or x_column == y_column:
        return show_problem(problem, error='Choose two different numeric axes.'), 400
    df = DATASETS[problem]
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    if problem == 'Classification':
        for species, group in df.groupby('Species'):
            ax.scatter(group[x_column], group[y_column], label=species, s=22)
        ax.legend(fontsize=8)
    else:
        ax.scatter(df[x_column], df[y_column], s=18, alpha=0.6)
    ax.set(xlabel=x_column, ylabel=y_column, title=problem + ' data exploration')
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png')
    plot = base64.b64encode(buf.getvalue()).decode('ascii')
    return show_problem(problem, x_column, y_column, plot=plot)


@app.route('/predict', methods=['POST'])
def predict():
    problem = request.form.get('problem')
    if problem not in PROBLEMS:
        return render_template('index.html', problems=PROBLEMS, error='Choose a valid problem.'), 400
    columns = PREDICTORS[problem]
    values = [request.form.get(col, type=float) for col in columns]
    if any(value is None or not math.isfinite(value) or value <= 0 for value in values):
        return show_problem(problem, error='Enter finite positive numeric values for all inputs.'), 400
    if problem not in MODELS or problem not in METRICS:
        return show_problem(problem, error='Run python run.py to train the local models first.'), 503
    X = pd.DataFrame([values], columns=columns)
    warning = None
    for col, value in zip(columns, values):
        low, high = METRICS[problem]['training_ranges'][col]
        if not low <= value <= high:
            warning = 'At least one input is outside the training data range.'
    result = MODELS[problem].predict(X)[0]
    if problem == 'Classification':
        prediction = f'Predicted species: {result}'
    else:
        if not math.isfinite(result) or result <= 0:
            return show_problem(problem, error='The model cannot produce a positive price for this input.'), 400
        prediction = f'Estimated example price: ${result:,.0f}'
    return show_problem(problem, prediction=prediction, warning=warning)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
