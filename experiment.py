"""Select on earlier years, then compare on matched stocks and dates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import daily, load, stats
from factor import GRID, baseline, modified
from reproduce import SPLITS


def signature():
    h = hashlib.sha256()
    for file in ("factor.py", "evaluation.py", "reproduce.py", "experiment.py"):
        h.update(Path(__file__).with_name(file).read_text(encoding="utf8").encode())
    return h.hexdigest()


def tune(path, out):
    data = load(path, SPLITS["validation"][1])
    scores = {"baseline": baseline(data)}
    for param in GRID:
        scores[param] = modified(data, param)
    mask = np.logical_and.reduce(
        [np.isfinite(score.to_numpy()) for score in scores.values()]
    )
    rows = []
    for key, score in scores.items():
        for split in ("train", "validation"):
            rows.append(
                dict(
                    candidate=key,
                    split=split,
                    **stats(daily(score, data, *SPLITS[split], common=mask)),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "selection.csv", index=False)

    def objective(key):
        ic = table.loc[table.candidate == key, "rank_ic"]
        if not np.isfinite(ic).all():
            raise ValueError("Insufficient data for both selection periods")
        return float(ic.min())

    best = max(GRID, key=objective)
    lock = {
        "parameter": best,
        "criterion": "max within modified grid of min(train, validation) mean RankIC",
        "beats_baseline_in_selection": objective(best) > objective("baseline"),
        "source_sha256": signature(),
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf8")
    print(lock)


def hac(delta, lag=5):
    x = delta.dropna().to_numpy()
    n = len(x)
    if n <= lag:
        raise ValueError("Insufficient paired observations")
    u = x - x.mean()
    v = u @ u + 2 * sum(
        (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) for k in range(1, lag + 1)
    )
    se = np.sqrt(max(v, 0)) / n
    return dict(
        days=n, delta=x.mean(), se=se, lo=x.mean() - 1.96 * se, hi=x.mean() + 1.96 * se
    )


def compare(path, out):
    lock = json.loads((out / "lock.json").read_text(encoding="utf8"))
    if lock["source_sha256"] != signature() or lock["parameter"] not in GRID:
        raise ValueError("Selection and code mismatch")
    data = load(path, SPLITS["test"][1])
    scores = {"baseline": baseline(data), "modified": modified(data, lock["parameter"])}
    common = np.isfinite(scores["baseline"]) & np.isfinite(scores["modified"])
    full, years, series = [], [], {}
    for key, score in scores.items():
        d = daily(score, data, *SPLITS["test"], common=common)
        series[key] = d
        full.append(dict(model=key, **stats(d)))
        for year, block in d.groupby(d.index.year):
            years.append(dict(year=year, model=key, **stats(block)))
    diff = series["modified"] - series["baseline"]
    paired = [
        dict(metric=col, **hac(diff[col] * scale))
        for col, scale in [("rank_ic", 1), ("net", 10000), ("spread", 10000)]
    ]
    for key, rows in [("test", full), ("years", years), ("paired", paired)]:
        pd.DataFrame(rows).to_csv(out / (key + ".csv"), index=False)
    print(pd.DataFrame(full).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "compare"])
    parser.add_argument("prices")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (tune if args.stage == "tune" else compare)(args.prices, args.out)
