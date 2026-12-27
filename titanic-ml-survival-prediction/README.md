# Titanic survival prediction

Compare three classifiers with a majority baseline on a held-out set.

Download the original train.csv and test.csv from [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data) and put both in datasets/. Keep the labels only in train.csv. I fit preprocessing within the training pipeline and choose the model by five-fold cross-validation.

## Run

Use Python 3.11 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
~~~

Gradient boosting scored 84.30% on 223 held-out labelled rows. The majority baseline scored 61.43%. The 418 competition predictions have no local labels. The holdout result is separate from any Kaggle leaderboard score.
