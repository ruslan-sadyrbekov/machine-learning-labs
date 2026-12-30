"""Compare apartment prices by held-out address."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits


def estates(path):
    area = "Area (in m2)"
    x = ["Number of rooms", area, "Floor"]
    y = "Price in USD"
    f = pd.read_csv(path, index_col=0).reset_index(drop=True)
    f[x + [y]] = f[x + [y]].apply(pd.to_numeric, errors="coerce")
    f["group"] = f.Address.astype("string").str.casefold().str.split().str.join(" ")
    f = f.loc[
        np.isfinite(f[x + [y]]).all(axis=1)
        & (f[x[0]] > 0)
        & (f[x[0]] % 1 == 0)
        & (f[area] > 0)
        & (f.Floor >= 0)
        & (f.Floor % 1 == 0)
        & (f[y] > 0)
        & f.group.fillna("").ne("")
    ].drop_duplicates(x + ["group", y])
    assert len(f) == 475 and f.group.nunique() == 254, (
        "Use the historical data, not the public demo."
    )

    def score(a, b, tag):
        assert not set(a.group).intersection(b.group)
        rf = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1).fit(
            a[x], a[y]
        )
        predictions = [
            a[y].median(),
            b[area] * (a[y] / a[area]).median(),
            rf.predict(b[x]),
        ]
        return [tag, len(a), len(b), a.group.nunique(), b.group.nunique()] + [
            round((b[y] - p).abs().mean(), 4) for p in predictions
        ]

    for seed in range(31):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        i, j = next(splitter.split(f, groups=f.group))
        train, test = f.iloc[i], f.iloc[j]
        yield score(train, test, "seed_" + str(seed))
        if seed == 0:
            for n, (a, b) in enumerate(
                GroupKFold(n_splits=5).split(train, groups=train.group), 1
            ):
                yield score(train.iloc[a], train.iloc[b], "cv_" + str(n))


def write(path, header, rows):
    values = list(rows)
    with path.open("x", encoding="utf8", newline="") as file:
        w = csv.writer(file)
        w.writerow(header.split())
        w.writerows(values)
    print(path.name, len(values), "aggregate rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--houses", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        write(
            args.out / "apartments.csv",
            "split train test train_groups test_groups median_mae_usd area_mae_usd forest_mae_usd",
            estates(args.houses),
        )


if __name__ == "__main__":
    main()
