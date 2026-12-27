# Binary classification and a baseline

Check how logistic regression performs against a constant baseline.

Use a local copy of the Heart Attack Risk Prediction dataset with 8,763 rows. Place heart_attack_prediction_dataset.csv under data/. The loader checks unique IDs and numeric blood pressure values. It excludes patient IDs from the features.

## Run

Use Python 3.13 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
~~~

I measured a holdout ROC AUC of 0.4965 against 0.5000 for the baseline. This experiment provides no useful discrimination on this split. It is an exercise in evaluation only. No individual records are included.
