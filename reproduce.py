import argparse
from pathlib import Path

import pandas as pd

from evaluation import daily, load, stats
from factor import baseline

SPLITS = {
    "train": ("2017-01-01", "2020-12-31"),
    "validation": ("2021-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2026-08-31"),
}


def reproduce(path, out):
    data = load(path, SPLITS["validation"][1])
    score = baseline(data)
    result = []
    for split in ("train", "validation"):
        d = daily(score, data, *SPLITS[split])
        result.append(dict(split=split, **stats(d)))
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(result).to_csv(out / "baseline.csv", index=False)
    print(pd.DataFrame(result).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prices")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    reproduce(args.prices, args.out)
