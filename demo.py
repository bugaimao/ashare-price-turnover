"""Small deterministic input for testing the command line. No real quotes."""

import argparse
import numpy as np
import pandas as pd


def example():
    rng = np.random.default_rng(735)
    dates = pd.bdate_range("2015-01-01", "2026-08-31")
    codes = [f"S{k:03d}" for k in range(48)]
    size = (len(dates), len(codes))
    # An upward drift ensures enough simultaneous breakouts in the event example.
    gap = rng.normal(0.0004, 0.006, size)
    day = rng.normal(0.0018, 0.009, size)
    close = 20 * np.exp(np.cumsum(gap + day, axis=0))
    return pd.DataFrame(
        dict(
            date=dates.repeat(len(codes)),
            code=np.tile(codes, len(dates)),
            open=(close * np.exp(-day)).ravel(),
            close=close.ravel(),
            turnover=rng.lognormal(0, 0.8, size).ravel(),
            member=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination")
    args = parser.parse_args()
    example().to_parquet(args.destination, index=False)
