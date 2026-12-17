"""Wide matrices indexed by trading date with one column per security."""

import numpy as np
import pandas as pd


def load(path, end):
    x = pd.read_parquet(
        path,
        columns=["date", "code", "open", "close", "turnover", "member"],
        filters=[("date", "<=", pd.Timestamp(end))],
    )
    if x.duplicated(["date", "code"]).any() or x[["date", "code"]].isna().any().any():
        raise ValueError("date and code must be unique and non-null")
    if not pd.api.types.is_bool_dtype(x.member) or x.member.isna().any():
        raise ValueError("member must be boolean without missing values")
    x = x.sort_values(["date", "code"]).set_index(["date", "code"])
    data = {key: x[key].unstack() for key in x}
    data["member"] = data["member"].eq(True)
    for key in ["open", "close", "turnover"]:
        val = data[key]
        data[key] = val.where(
            np.isfinite(val) & (val.ge(0) if key == "turnover" else val.gt(0))
        )
    data["prev"] = data["close"].ffill().shift()
    return data


def daily(score, prices, start, end, common=None):
    """Forward return from t+1 open to t+2 open. No labels crossing the split."""
    op = prices["open"].loc[:end]
    label = op.shift(-2) / op.shift(-1) - 1
    ok = prices["member"] & np.isfinite(score) & np.isfinite(label)
    if common is not None:
        ok &= common
    ok = ok.loc[start:end]
    s = score.loc[start:end].where(ok)
    y = label.loc[start:end].where(ok)
    n = s.count(axis=1)
    rank = s.rank(axis=1)
    ic = rank.corrwith(y.rank(axis=1), axis=1).where(n >= 10)
    group = np.floor((rank - 1).mul(10).div(n.replace(0, np.nan), axis=0)).where(
        n >= 10, axis=0
    )
    long = group.eq(9)
    gross = y.where(long).mean(axis=1)
    spread = gross - y.where(group.eq(0)).mean(axis=1)
    change = pd.Series(np.nan, index=n.index)
    previous = None
    for date, row in zip(n.index, long.to_numpy()):
        if row.any():
            if previous is not None:
                change.at[date] = 1 - (row & previous).sum() / min(
                    row.sum(), previous.sum()
                )
            previous = row
    fee = (0.005 * change.fillna(0.5)).where(gross.notna())
    return pd.DataFrame(
        dict(
            n=n,
            rank_ic=ic,
            gross=gross,
            spread=spread,
            turnover=change,
            net=gross - fee,
            excess=gross - y.mean(axis=1),
        )
    )


def stats(d):
    return dict(
        ic_days=d.rank_ic.count(),
        mean_n=d.loc[d.rank_ic.notna(), "n"].mean(),
        rank_ic=d.rank_ic.mean(),
        long_days=d.gross.count(),
        turnover=d.turnover.mean(),
        gross_bp=d.gross.mean() * 1e4,
        net_bp=d.net.mean() * 1e4,
        spread_bp=d.spread.mean() * 1e4,
        excess_bp=d.excess.mean() * 1e4,
    )
