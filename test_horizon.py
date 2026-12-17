import numpy as np
from horizon import cohort
from test_factor import fixture


def test_preselection_and_cost():
    data = fixture()
    s = data["close"]
    start, end = s.index[20], s.index[41]
    first = cohort(data, {"score": s}, start, end).iloc[0]
    assert first.picks == 1 and first.coverage == 1
    y = data["open"].iloc[41, -1:] / data["open"].iloc[21, -1:] - 1
    np.testing.assert_allclose(first.net_bp, 1e4 * y.mean() - 50)
    data["open"].iloc[41, -1] = np.nan
    after = cohort(data, {"score": s}, start, end).iloc[0]
    assert after.picks == first.picks and after.coverage < 1
