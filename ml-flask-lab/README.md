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
