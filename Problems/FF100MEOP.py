"""PS model for 100 size / operating-profitability portfolios, 1971-07 to 2026-03."""
from pathlib import Path

import numpy as np
import pandas as pd


F = "FF100MEOP"
dim, width, interval_start = 100, 1, 0
STATS_PATH = Path(__file__).resolve().parent / "ff_benchmark_data" / F / f"{F}_stats.pkl"
stats = pd.read_pickle(STATS_PATH)
_sample = stats["data"]
_dates = pd.period_range("1971-07", "2026-03", freq="M")
if (_sample.shape != (len(_dates), dim) or not _sample.index.to_period("M").equals(_dates)
        or not _sample.columns.is_unique or not np.isfinite(_sample.to_numpy()).all()
        or any(not axis.equals(_sample.columns) for axis in
               (stats["mean"].index, stats["covariance"].index, stats["covariance"].columns))):
    raise ValueError(f"Expected 657 complete months for the 100 ME/OP portfolios in {STATS_PATH}")

a = stats["mean"].to_numpy(dtype=float)
V = stats["covariance"].to_numpy(dtype=float)
if not (np.allclose(a, _sample.mean(), rtol=0, atol=1e-14)
        and np.allclose(V, _sample.cov(), rtol=0, atol=1e-14)):
    raise ValueError(f"Inconsistent FF100MEOP statistics in {STATS_PATH}")


def scaled_functions(multiplier):
    """Use the same variance objective and gradient as FF25, FF32 and FF48."""
    def Val(x):
        return np.array([-np.dot(a, x), multiplier * np.dot(x, np.dot(V, x))])

    def Gra(x):
        return np.vstack((-a, 2 * multiplier * np.dot(V, x)))

    return Val, Gra


def Ifindomain(x):
    return bool(np.isfinite(x).all() and np.min(x) >= -1e-12 and abs(np.sum(x) - 1) <= 1e-12)


imb = 1
Val, Gra = scaled_functions(imb)
