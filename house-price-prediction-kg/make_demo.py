"""Create example listings with repeated addresses, duplicates and a missing value."""
from pathlib import Path
import csv
import random

output = Path(__file__).with_name("Houses.csv")
rng = random.Random(37)
rows = []
for i in range(120):
    rooms = rng.randint(1, 4)
    area = rooms * 20 + rng.randint(8, 24)
    floor = rng.randint(0, 10)
    address = f"Demo block {i // 3}"
    price = area * 930 + rooms * 800 + rng.randint(-6000, 6000)
    rows.append([rooms, area, floor, address, price])
rows.extend(rows[:4])
rows.append([2, None, 1, "Incomplete example", 54000])
with output.open("x", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Index", "Number of rooms", "Area (in m2)", "Floor", "Address", "Price in USD"])
    for i, row in enumerate(rows):
        writer.writerow([i, *row])
print("Wrote simulated data to", output.name)
