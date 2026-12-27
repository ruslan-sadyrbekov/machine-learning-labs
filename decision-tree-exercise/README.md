# Decision tree from scratch

Build a binary tree using entropy and information gain.

The small synthetic table has 14 examples. The tree fits all 14 but gets only 5 right in leave-one-out evaluation. A constant no prediction gets 8 right. The code also writes predictions and a graph description so the split decisions can be inspected.

## Run

Use Python 3.13 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
~~~
