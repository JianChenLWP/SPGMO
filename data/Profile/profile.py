"""Ordinary performance profiles for the four methods.

python -B data/Profile/profile.py --data-dir data --no-show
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
sys.path[:0] = [str(DATA), str(DATA / "Metric"), str(DATA.parent / "test")]
from front_values import check_ordinary_status
from profile_style import draw_profile, ordinary_styles, save_profile
from paper_output import PROFILE_FIELDS, ordinary_layout
from paper_runs import GROUPS

METRICS = {"Iter2000": "Iterations", "Time2000": "Wall-clock time",
           "Feval2000": "Function evaluations"}
def _check_results(path, matrices):
    """Match the exact exported cells, even when two batches have the same size."""
    problems = GROUPS["ordinary"][2]
    n, cols = matrices["Success2000"].shape
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    methods, labels = ordinary_layout(r["method"] for r in rows)
    by_key = {(r["problem"], int(r["start"]), r["method"]): r for r in rows}
    present = {p for p, _, _ in by_key}
    selected = [p for p in problems if p in present]
    if (not selected or len(rows) != n * cols or len(by_key) != len(rows)
            or n % len(selected) or len(methods) != cols):
        raise ValueError(f"{path}: inconsistent ordinary results size or duplicate rows")
    try:
        ordered = [by_key[p, i, m] for p in selected for i in range(1, n // len(selected) + 1)
                   for m in methods]
        for r in ordered:
            if "status" in r:
                check_ordinary_status(r)
        for name, matrix in matrices.items():
            field = PROFILE_FIELDS[name.removesuffix("2000")]
            expected = [float(r[field]) if r[field] else np.nan for r in ordered]
            if not np.array_equal(matrix.ravel(), expected, equal_nan=True):
                raise ValueError(f"{name} disagrees with {path}; check the experiment batch")
    except KeyError as exc:
        raise ValueError(f"{path}: missing result or field {exc}") from exc
    return labels


def load_profiles(folder, *, with_labels=False):
    matrices = {name: np.loadtxt(folder / name, ndmin=2)
                for name in ("Success2000", *METRICS)}
    success = matrices["Success2000"]
    if success.shape[1] != 4 or not np.isin(success, (0, 1)).all():
        raise ValueError("Success2000 must have four columns of zero/one flags")
    if any(v.shape != success.shape for v in matrices.values()):
        raise ValueError("Ordinary performance matrices must match Success2000")
    results = folder / "Results2000.csv"
    labels = _check_results(results, matrices)
    profiles = {name: profile_steps(performance_ratios(matrices[name], success)) for name in METRICS}
    return (profiles, labels) if with_labels else profiles


def draw(title, tau, rho, labels):
    return draw_profile("ordinary", title, tau, rho, labels)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    folder = args.data_dir / "Profile"
    profiles, labels = load_profiles(folder, with_labels=True)
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with TemporaryDirectory(dir=folder) as temp:
        for name, (tau, rho) in profiles.items():
            fig = draw(METRICS[name], tau, rho, labels)
            save_profile(fig, Path(temp) / (name + ".png"))
            if args.no_show:
                plt.close(fig)
        for file in Path(temp).iterdir():
            path = folder / file.name
            file.replace(path)
            print(f"Saved {path}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
