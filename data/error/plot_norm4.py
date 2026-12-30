"""Four-method error plots for the M-MAN_1 and portfolio experiments.

python -B data/error/plot_norm4.py --no-show
python -B data/error/plot_norm4.py --problems FF48d FF100MEOPd --start 3 --no-show
python -B data/error/plot_norm4.py --redraw --no-show
"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .definition4_curves import (DATA, GROUPS, PLOT_START, SEED, STYLES,
                                     draw_residuals, initial_point, load_series, local_module)
else:
    from definition4_curves import (DATA, GROUPS, PLOT_START, SEED, STYLES,
                                    draw_residuals, initial_point, load_series, local_module)
if __package__:
    from .residual import residual_squared
else:
    from residual import residual_squared
import numpy as np


PROBLEMS = {name: "ordinary" for name in ("MMAN1_100", "MMAN1_500")}
PROBLEMS.update({"FF48d": "ps", "FF100MEOPd": "ps"})
LABELS = {
    "ordinary": {"PGMO": r"PGMO$_{\rm ls}$", "SPGMO": r"SPGMO$_{\rm ls}$",
                 "MPG-Explicit": r"PGMO$_{\rm ex}$", "SPGMO-Explicit": r"SPGMO$_{\rm ex}$"},
    "ps": {m: m + r"$_{\rm bt}$" for m in GROUPS["ps"][3]},
}
STYLE_KEY = {"MPG-Explicit": "APGMO", "SPGMO-Explicit": "ASPGMO"}


def check_archive(folder, name, method, start, x0, run, budget, tol):
    """Match the first-hit run to the selected row of the formal comparison."""
    saved = np.loadtxt(folder / f"starts_{name}.txt", ndmin=2)
    if start > len(saved) or not np.array_equal(saved[start-1], x0):
        raise ValueError(f"{name}: start mismatch in {folder}")
    with (folder / "results.csv").open(newline="", encoding="utf-8-sig") as file:
        row, = (r for r in csv.DictReader(file) if r["problem"] == name
                and r["method"] == method and int(r["start"]) == start)
    end = np.loadtxt(folder / "endpoints" / f"{method}_{name}.txt",
                     skiprows=start-1, max_rows=1)
    if (int(row["max_iter"]) != budget or float(row["tol"]) != tol
            or int(row["seed"]) != SEED or int(row["bb_seed"]) != SEED + start
            or row["status"] != run.status or int(row["iterations"]) != len(run.steps)
            or not np.array_equal(end, run.trajectory[-1])):
        raise ValueError(f"{name}/{method}: trajectory does not reproduce {folder} at start {start}")


def compute(name, budget, start=PLOT_START, archive=None):
    group = PROBLEMS[name]
    tol, limit, _, methods = GROUPS[group]
    if not 1 <= budget <= limit:
        raise ValueError(f"{name}: maximum iterations must be between 1 and {limit}")
    func = local_module("Problems", name)
    x0 = initial_point(func, start)
    portfolio = group == "ps"
    if portfolio:
        x0 /= x0.sum()
    series, trajectories = {}, {}
    threshold = Fraction.from_float(tol)**2
    for label, module in methods.items():
        solver = local_module("methods", module)
        np.random.seed(SEED + start)
        # Match paper_runs. Turning on solver-side residual recording also
        # changes some direction tolerances, so evaluate the accepted points later.
        run = solver.MGD(func, x0.copy(), tol, budget, return_info=True, record_residuals=False)
        path = run.trajectory
        if (run.status not in {"converged", "max_iter"} or len(path) != len(run.steps) + 1
                or not np.array_equal(path[0], x0) or not np.isfinite(path).all()):
            raise RuntimeError(f"{name}/{label}: {run.status} {run.message}")
        if portfolio and (path.min() < -1e-12 or np.max(np.abs(path.sum(axis=1)-1)) > 1e-12):
            raise ValueError(f"{name}/{label}: infeasible portfolio")
        if archive is not None:
            check_archive(Path(archive) / group, name, label, start, x0, run, budget, tol)
        # The independent solver computes the exact squared residual for
        # the original binary64 point and gradient. Never use a scaled step.
        q = [residual_squared(x, func.Gra(x), portfolio) for x in path]
        hit = next((k for k, value in enumerate(q) if value <= threshold), None)
        if (hit != run.first_hit or (hit is not None) != (run.status == "converged")
                or len(run.steps) != (budget if hit is None else hit)):
            raise ValueError(f"{name}/{label}: first-hit mismatch at {hit}")
        series[label] = np.sqrt([float(value) for value in q])
        trajectories[label] = path
        print(f"{name} {label}  k={len(run.steps)}  first_hit={hit}  R={series[label][-1]:.7g}",
              flush=True)
    return series, trajectories


def save(base, series, trajectories, start, budget, tol):
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "k", "residual"])
        for label, values in series.items():
            writer.writerows((label, k, v) for k, v in enumerate(values))
    with base.with_name(base.name + "_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "seed", "start", "tol", "max_iter", "status",
                         "first_hit", "last_k", "R_last"])
        for label, values in series.items():
            last = len(values) - 1
            hit = values[-1] <= tol
            writer.writerow([label, SEED, start, tol, budget, "converged" if hit else "max_iter",
                             last if hit else "", last, values[-1]])
    np.savez_compressed(base.with_suffix(".npz"), seed=SEED, start=start, tol=tol,
                        max_iter=budget, **{m + "_x": x for m, x in trajectories.items()})


def render(name, dest, *, start=PLOT_START, cap=None, archive=None, redraw=False, close=True,
           zoom=True):
    group = PROBLEMS[name]
    tol, limit, _, methods = GROUPS[group]
    budget = cap or limit
    dest.mkdir(parents=True, exist_ok=True)
    base = dest / f"{name}_norm4"
    styles = {m: (LABELS[group][m], *STYLES[STYLE_KEY.get(m, m)][1:]) for m in methods}
    with TemporaryDirectory(dir=dest) as tmp:
        target = Path(tmp) / base.name
        if redraw:
            series = load_series(base, methods)
            with np.load(base.with_suffix(".npz")) as trace:
                budget, tol = int(trace["max_iter"]), float(trace["tol"])
                if any(len(series[m]) != len(trace[m + "_x"]) for m in methods):
                    raise ValueError(f"{base}: inconsistent CSV and NPZ lengths")
        else:
            series, paths = compute(name, budget, start, archive)
            save(target, series, paths, start, budget, tol)
        zoom_end = None
        if zoom and group == "ps":
            last = max(len(series[m])-1 for m in ("SPGMO", "ASPGMO"))
            if 0 < last <= budget / 10:
                # Round the horizontal interval up to a multiple of 20.
                zoom_end = 20 * (last // 20 + 1)
        draw_residuals(target, series, styles, budget, tol, close=close, zoom_end=zoom_end)
        for path in Path(tmp).iterdir():
            path.replace(dest / path.name)
    print("Saved", base.with_suffix(".png"), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", nargs="+", choices=list(PROBLEMS), default=list(PROBLEMS))
    parser.add_argument("--start", type=int, default=PLOT_START)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--max-iter", type=int, help="Shorter trial budget for all selected problems")
    parser.add_argument("--archive", type=Path, help="Compare against runs/<batch> before publishing")
    parser.add_argument("--redraw", action="store_true", help="Render saved data without running the solvers")
    parser.add_argument("--no-zoom", action="store_true", help="Omit the early-iteration detail in PS panels")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.start <= 200:
        parser.error("Choose a shared start between 1 and 200")
    if args.max_iter is not None and not 1 <= args.max_iter <= min(GROUPS[PROBLEMS[p]][1] for p in args.problems):
        parser.error("Use a positive iteration cap within the selected benchmark budgets")
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    for name in args.problems:
        render(name, args.output_dir, start=args.start, cap=args.max_iter,
               archive=args.archive, redraw=args.redraw, close=args.no_show, zoom=not args.no_zoom)
    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
