import json
import math

import joblib
import pandas as pd
from flask import Flask, render_template, request
from run import BASE, FEATURES

# Load only the new local regressor created by run.py.
model_path = BASE / 'outputs' / 'house_price_model.joblib'
metrics_path = BASE / 'outputs' / 'metrics.json'
model = joblib.load(model_path) if model_path.is_file() else None
training_ranges = json.loads(metrics_path.read_text(encoding='utf-8'))['training_ranges'] if metrics_path.is_file() else {}

app = Flask(__name__, template_folder='templates', static_folder='static')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/', methods=['POST'])
def predict_func():
    number_of_rooms = request.form.get('Number_of_rooms', type=float)
    area_in_m2 = request.form.get('Area_in_m2', type=float)
    floor = request.form.get('Floor', type=float)
    values = [number_of_rooms, area_in_m2, floor]
    if (any(value is None or not math.isfinite(value) for value in values)
            or number_of_rooms <= 0 or number_of_rooms % 1 != 0
            or area_in_m2 <= 0 or floor < 0 or floor % 1 != 0):
        return render_template('index.html', error='Enter positive whole rooms, positive area and a non-negative whole floor.'), 400
    if model is None or not training_ranges:
        return render_template('index.html', error='Run python run.py to train the local model first.'), 503

    X = pd.DataFrame([values], columns=FEATURES)
    prediction = float(model.predict(X)[0])
    if not math.isfinite(prediction) or prediction <= 0:
        return render_template('index.html', error='The model could not produce a valid estimate.'), 500
    warning = None
    for name, value in zip(FEATURES, values):
        low, high = training_ranges[name]
        if not low <= value <= high:
            warning = 'At least one input is outside the training range; the estimate is less reliable.'
    return render_template('index.html', prediction=f'Estimated apartment price: ${prediction:,.0f}',
                           warning=warning, values=values)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
