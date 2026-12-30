"""QP performance profiles from the six-column paper_runs export.

python -B data/Profile/profile_QP.py --data-dir data --no-show

Time_QP2000 contains elapsed seconds. The known-curvature QP methods normally
use no function evaluations. Plot Feval only if a successful run used one.
"""
import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .profile_PS import performance_ratios, profile_steps
else:
    from profile_PS import performance_ratios, profile_steps

DATA = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DATA), str(DATA.parent / "test")]
from profile_style import draw_profile, save_profile
from paper_output import LAYOUT, PROFILE_FIELDS
from paper_runs import GROUPS

SUFFIX, _, LABELS = LAYOUT["qp"][2:]
PROBLEMS, METHODS = GROUPS["qp"][2:]
SUCCESS = "Success" + SUFFIX
FEVAL = "Feval" + SUFFIX
METRICS = {"Iter" + SUFFIX: "Iterations", "Time" + SUFFIX: "Wall-clock time",
           FEVAL: "Function evaluations"}


def _check_results(path, matrices):
    """Cross-check row identities, convergence and costs against the per-start log."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    n, cols = matrices[SUCCESS].shape
    try:
        by_key = {(r["problem"], int(r["start"]), r["method"]): r for r in rows}
        present = {p for p, _, _ in by_key}
        problems = [p for p in PROBLEMS if p in present]
        if (not problems or present != set(problems) or n % len(problems)
                or len(rows) != n * cols or len(by_key) != len(rows)):
            raise ValueError(f"{path}: inconsistent QP problems, size or duplicate rows")
        ordered = [by_key[p, i, m] for p in problems for i in range(1, n // len(problems) + 1)
                   for m in METHODS]
        for r in ordered:
            if "status" in r and float(r["converged"]) != int(r["status"] == "converged"):
                raise ValueError(f"{path}: inconsistent QP convergence flag")
        for name, matrix in matrices.items():
            field = PROFILE_FIELDS[name.removesuffix(SUFFIX)]
            expected = [float(r[field]) if r[field] else np.nan for r in ordered]
            if not np.array_equal(matrix.ravel(), expected, equal_nan=True):
                raise ValueError(f"{name} disagrees with {path}; check the experiment batch")
        # Some archives retain the per-start counters but no Feval matrix.
        if FEVAL not in matrices and "nfev" in ordered[0]:
            counts = [float(r["nfev"]) if r["nfev"] else np.nan for r in ordered]
            matrices[FEVAL] = np.asarray(counts).reshape(n, cols)
    except KeyError as exc:
        raise ValueError(f"{path}: missing result or field {exc}") from exc


def load_profiles(folder):
    folder = Path(folder)
    matrices = {name: np.loadtxt(folder / name, ndmin=2)
                for name in (SUCCESS, *METRICS) if name != FEVAL or (folder / name).is_file()}
    success = matrices[SUCCESS]
    if (not success.size or success.shape[1] != len(METHODS)
            or not np.isin(success, (0, 1)).all()):
        raise ValueError(f"{SUCCESS} must have six columns of zero/one flags")
    if any(v.shape != success.shape for v in matrices.values()):
        raise ValueError(f"QP performance matrices must match {SUCCESS}")
    results = folder / f"Results{SUFFIX}.csv"
    if results.exists():
        _check_results(results, matrices)

    profiles = {}
    for name in METRICS:
        if name in matrices:
            cost = matrices[name]
            ratios = performance_ratios(cost, success)
            if name != FEVAL or np.any(cost[success == 1] > 0):
                profiles[name] = profile_steps(ratios)
    return profiles


def draw(title, tau, rho):
    return draw_profile("qp", title, tau, rho, LABELS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    folder = args.data_dir.resolve() / "Profile"
    profiles = load_profiles(folder)
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = []
    try:
        with TemporaryDirectory(dir=folder) as temp:
            for name, (tau, rho) in profiles.items():
                fig = draw(METRICS[name], tau, rho)
                figures.append(fig)
                save_profile(fig, Path(temp) / (name + ".png"))
            for image in Path(temp).iterdir():
                path = folder / image.name
                image.replace(path)
                print(f"Saved {path}")
        if not args.no_show:
            plt.show()
    finally:
        for fig in figures:
            plt.close(fig)


if __name__ == "__main__":
    main()
