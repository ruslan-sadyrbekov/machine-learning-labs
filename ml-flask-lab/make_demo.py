"""Prepare the built-in sklearn flower example and fictional apartment prices."""
from pathlib import Path
import csv
import random
from sklearn.datasets import load_iris

folder = Path(__file__).with_name("data")
folder.mkdir(exist_ok=True)
if any((folder / f).exists() for f in ("iris.csv", "house_bishkek.csv")):
    raise SystemExit("Data already exists. Run this in a fresh copy.")
iris = load_iris()
with (folder / "iris.csv").open("x", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm", "Species"])
    for x, y in zip(iris.data, iris.target):
        w.writerow([*x, "Iris-" + iris.target_names[y]])
rng = random.Random(7)
flats = [(area, 850 * area + rng.randint(-8500, 8500)) for area in range(28, 148)]
with (folder / "house_bishkek.csv").open("x", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["area", "price_usd"])
    w.writerows(flats + flats[:5])
print("Example inputs ready. All property prices are simulated.")
