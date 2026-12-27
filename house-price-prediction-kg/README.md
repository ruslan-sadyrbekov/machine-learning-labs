# Apartment price regression

Predict listing prices using floor, room count and area, with the split grouped by address.

I keep each address entirely in training or entirely in testing. The demo generator makes 120 fictional listings plus duplicates and an incomplete row. The program writes model and holdout files under outputs/.

## Run

Use Python 3.13 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python make_demo.py
python run.py
python -m unittest -v
python app.py
~~~

Open http://127.0.0.1:5000 and try two rooms, 60 square metres and floor three. The demo uses simulated prices. Run the generator once. It refuses to overwrite an existing file.
