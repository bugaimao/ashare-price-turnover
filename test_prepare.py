import pandas as pd
import pytest
from prepare import prepare


def test_membership_lag():
    bars = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-02-01"],
            "code": ["A", "A"],
            "open": [10, 12],
            "close": [11, 13],
            "amount": [100, 100],
        }
    )
    basic = bars.assign(turnover=3)
    snapshots = pd.DataFrame(
        {"snapshot": ["2023-12-29", "2024-01-31"], "code": ["B", "A"]}
    )
    out = prepare(bars, basic, snapshots)
    assert list(out.member) == [False, True]
    with pytest.raises(ValueError):
        prepare(bars, basic, snapshots.iloc[1:])
