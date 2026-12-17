"""Recalculate statistics from the original daily deciles. No source data distributed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def audit(folder):
    d = pd.read_csv(folder / "主口径" / "逐日.csv", index_col="信号日")
    ref = pd.read_csv(folder / "全部口径.csv")
    ref = ref[(ref.期间 == "全期") & (ref.口径 == "行业与市值 · 限价过滤")].squeeze()
    assert d.index.is_unique and d.index.is_monotonic_increasing
    cost = d.换手.fillna(0) * 0.005
    cost.iloc[0] = 0.0025
    cost = cost.where(d.G10.notna())
    spread = d.G10 - d.G1
    excess = d.G10 - d.等权基准
    net = d.G10 - cost
    for left, right in [
        (cost, d.成本),
        (spread, d.多空),
        (excess, d.超额),
        (net, d.费后多头),
    ]:
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-12, equal_nan=True)
    nav = 1 + d.G10.fillna(0).cumsum()
    measures = {
        "信号日数": len(d),
        "日均样本": d.样本数.mean(),
        "平均换手": d.换手.mean(),
        "多头最大回撤": (nav / nav.cummax() - 1).min(),
    }
    for col in ["IC", "RankIC"]:
        measures[col] = d[col].mean()
        measures[col + "IR"] = d[col].mean() / d[col].std()
    for key, values in [
        ("多头", d.G10),
        ("多空", spread),
        ("超额", excess),
        ("费后", net),
    ]:
        measures[key + "年化"] = 252 * values.mean()
        measures[key + "夏普"] = np.sqrt(252) * values.mean() / values.std()
    g = d[[f"G{i}" for i in range(1, 11)]].mean()
    measures.update(g.to_dict())
    measures["十组单调性"] = g.rank().corr(pd.Series(range(10), index=g.index))
    result = pd.DataFrame({"recomputed": measures})
    result["reference"] = ref[result.index].astype(float)
    result["abs_diff"] = (result.recomputed - result.reference).abs()
    np.testing.assert_allclose(result.recomputed, result.reference, rtol=0, atol=1e-10)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(audit(args.folder).to_csv(index_label="metric"))
