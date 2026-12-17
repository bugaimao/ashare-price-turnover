"""Join adjusted daily quotes, daily turnover and prior month-end constituents."""

from pathlib import Path
import argparse
import pandas as pd


def prepare(bars, basic, members):
    x = bars.loc[bars["amount"] > 0, ["date", "code", "open", "close"]].copy()
    x["date"] = pd.to_datetime(x.date)
    x["month"] = x.date.dt.to_period("M")
    weights = members[["snapshot", "code"]].copy()
    weights["snapshot"] = pd.to_datetime(weights.snapshot)
    weights["month"] = weights.snapshot.dt.to_period("M") + 1
    if not weights.groupby("month").snapshot.nunique().eq(1).all():
        raise ValueError("Supply exactly one month-end snapshot per month")
    if not set(x.month).issubset(weights.month.unique()):
        raise ValueError("Missing prior month membership")
    weights["member"] = True
    x = x.loc[x.code.isin(weights.code)]
    x = x.merge(
        weights[["month", "code", "member"]],
        on=["month", "code"],
        how="left",
        validate="m:1",
    )
    x["member"] = x["member"].eq(True)
    t = basic[["date", "code", "turnover"]].copy()
    t["date"] = pd.to_datetime(t.date)
    x = x.merge(t, on=["date", "code"], how="left", validate="1:1")
    return x.drop(columns="month").sort_values(["date", "code"]).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination")
    args = parser.parse_args()
    frames = [
        pd.read_parquet(args.folder / (name + ".parquet"))
        for name in ("bars", "basic", "members")
    ]
    prepare(*frames).to_parquet(args.destination, index=False)
