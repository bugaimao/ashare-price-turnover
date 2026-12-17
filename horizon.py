"""Exploratory fixed-horizon diagnostic. Select stocks before looking at quotes."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation import load
from experiment import signature
from factor import baseline, modified
from reproduce import SPLITS


def pick(score, eligible):
    values = score.where(eligible)
    count = values.count(axis=1)
    k = (count // 10).where(count >= 10, 0)
    return values.rank(axis=1, ascending=False, method="first").le(k, axis=0)


def cohort(data, scores, start, end):
    # The last 21 trading dates cannot complete the horizon within this split.
    op = data["open"].loc[start:end]
    dates = op.index[:-21]
    eligible = data["member"].loc[dates].copy()
    for s in scores.values():
        eligible &= np.isfinite(s.loc[dates])
    masks = {key: pick(score.loc[dates], eligible) for key, score in scores.items()}
    ret = (op.shift(-21) / op.shift(-1) - 1).loc[dates]
    rows = []
    for key, mask in masks.items():
        held = ret.where(mask)
        gross = held.mean(axis=1)
        n = mask.to_numpy().sum()
        rows.append(
            dict(
                model=key,
                signal_days=int(mask.any(axis=1).sum()),
                valid_days=int(gross.count()),
                picks=int(n),
                coverage=held.count().sum() / n if n else np.nan,
                gross_bp=gross.mean() * 1e4,
                net_bp=gross.mean() * 1e4 - 50,
                excess_bp=(gross - ret.where(eligible).mean(axis=1)).mean() * 1e4,
            )
        )
    return pd.DataFrame(rows)


def main(prices, out):
    lock = json.loads((out / "lock.json").read_text(encoding="utf8"))
    if lock["source_sha256"] != signature():
        raise ValueError("Code mismatch")
    data = load(prices, SPLITS["test"][1])
    result = cohort(
        data,
        {"baseline": baseline(data), "modified": modified(data, lock["parameter"])},
        *SPLITS["test"],
    )
    result.to_csv(out / "horizon20.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prices")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.prices, args.out)
