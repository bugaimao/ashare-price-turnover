"""量价齐飞 · higher scores rank first."""

import numpy as np


def correlation(price, turnover, window):
    corr = price.rolling(window).corr(turnover)
    variable = price.rolling(window).std().gt(0) & turnover.rolling(window).std().gt(0)
    return corr.where(variable & np.isfinite(corr)).clip(-1, 1)


def baseline(data):
    return -correlation(data["close"], data["turnover"], 20)
