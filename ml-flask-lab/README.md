# Flask model playground

Compare a flower classifier and an apartment regression in one Flask interface.

The input script uses the Iris sample built into scikit-learn and generates fictional area and price pairs. I remove duplicates before the split. The tests compare the saved models to their holdout predictions and check both forms.

## Run

Use Python 3.13 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python make_demo.py
python run.py
python -m unittest -v
python app.py
~~~

Run the generator once. At http://127.0.0.1:5000 choose a task and two axes to plot, then try the prediction form. Use only locally trained model files.

## What happens before training?

I use the Flask test client to check each stage locally. With no example CSVs, the start page returns 503 and shows the setup steps. After generating the data, the form can display the sample. A valid input such as 65 square metres returns 503 until a model is available. A negative area returns 400. After training and restarting the app, the same valid input returns 200 with a prediction.

Run **python -m unittest -v test_availability** after generating the examples to check missing data and missing models. Use the full test suite after training. The app reads datasets and models at startup, so restart it after running either script.
