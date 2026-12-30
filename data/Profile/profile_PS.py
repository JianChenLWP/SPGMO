"""Plot portfolio performance profiles from the matrices exported by paper_runs.

python -B data/Profile/profile_PS.py --data-dir data --no-show

Each problem/start is one row. Failed runs never contribute at finite
ratios, but all rows count toward the denominator, even if nobody succeeded.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


DATA = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DATA), str(DATA.parent / "test")]
from profile_style import PS_STYLES as STYLES, draw_profile, save_profile
from paper_runs import GROUPS
from paper_output import PROFILE_FIELDS

METRICS = {"Iter_PS": "Iterations", "Time_PS": "Wall-clock time",
           "Feval_PS": "Function evaluations"}


def performance_ratios(cost, success):
    """Cost relative to the fastest successful method in each row."""
    cost, success = np.asarray(cost, float), np.asarray(success)
    if cost.ndim != 2 or not cost.size or cost.shape != success.shape:
        raise ValueError("Cost and Success_PS must be nonempty matrices of the same shape")
    if not np.isin(success, (0, 1)).all():
        raise ValueError("Success_PS must contain only 0 and 1")
    ok = success == 1
    if not np.isfinite(cost[ok]).all() or np.any(cost[ok] < 0):
        raise ValueError("Successful runs must have finite, nonnegative costs")

    best = np.where(ok, cost, np.inf).min(axis=1, keepdims=True)
    ratios = np.full(cost.shape, np.inf)
    np.divide(cost, best, out=ratios, where=ok & (best > 0))
    # Already stationary at k=0: zero-cost ties win, positive/zero stays inf.
    ratios[ok & (cost == 0)] = 1.0
    return ratios


def profile_steps(ratios):
    """Exact right-continuous empirical CDF at every finite breakpoint."""
    finite = np.unique(ratios[np.isfinite(ratios)])
    end = max(2.0, 1.05 * finite[-1]) if finite.size else 2.0
    tau = np.unique(np.r_[1., finite, end])
    counts = [np.searchsorted(np.sort(col), tau, side="right") for col in ratios.T]
    return tau, np.column_stack(counts) / len(ratios)


def _check_results(path, matrices):
    """Old FF100 and new FF100MEOP exports have identical matrix dimensions."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    available = {r["problem"] for r in rows}
    problems = [p for p in GROUPS["ps"][2] if p in available]
    if not problems or available != set(problems):
        raise ValueError(f"{path}: empty or unknown PS problems {sorted(available - set(problems))}")
    n, cols = matrices["Success_PS"].shape
    by_key = {(r["problem"], int(r["start"]), r["method"]): r for r in rows}
    if len(rows) != n * cols or len(by_key) != len(rows) or n % len(problems):
        raise ValueError(f"{path}: inconsistent PS results size or duplicate rows")
    try:
        ordered = [by_key[p, i, m] for p in problems for i in range(1, n // len(problems) + 1)
                   for m, _, _ in STYLES]
        for r in ordered:
            if "status" in r and float(r["converged"]) != int(r["status"] == "converged"):
                raise ValueError(f"{path}: inconsistent PS convergence flag")
        for name, matrix in matrices.items():
            field = PROFILE_FIELDS[name.removesuffix("_PS")]
            expected = [float(r[field]) if r[field] else np.nan for r in ordered]
            if not np.array_equal(matrix.ravel(), expected, equal_nan=True):
                raise ValueError(f"{name} disagrees with {path}; check the experiment batch")
    except KeyError as exc:
        raise ValueError(f"{path}: missing result or field {exc}") from exc


def load_profiles(folder):
    matrices = {name: np.loadtxt(folder / name, ndmin=2) for name in ("Success_PS", *METRICS)}
    success = matrices["Success_PS"]
    if success.shape[1] != len(STYLES):
        raise ValueError("Expected the four portfolio method columns in Success_PS")
    if any(v.shape != success.shape for v in matrices.values()):
        raise ValueError("PS performance matrices must match Success_PS")
    results = folder / "Results_PS.csv"
    if results.exists():
        _check_results(results, matrices)
    return {name: profile_steps(performance_ratios(matrices[name], success))
            for name in METRICS}


def draw(title, tau, rho):
    return draw_profile("ps", title, tau, rho, [name for name, _, _ in STYLES])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    folder = args.data_dir / "Profile"
    profiles = load_profiles(folder)
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = []
    try:
        for name, (tau, rho) in profiles.items():
            fig = draw(METRICS[name], tau, rho)
            figures.append(fig)
            path = folder / (name + ".png")
            save_profile(fig, path)
            print(f"Saved {path}")
        if not args.no_show:
            plt.show()
    finally:
        for fig in figures:
            plt.close(fig)


if __name__ == "__main__":
    main()
