"""Reproduce Figures 5 and 6. Run from any directory, e.g.
python data/error/definition4_curves.py --jobs 4 --no-show
python data/error/definition4_curves.py --redraw --no-show
python data/error/plot_norm2.py --problems QPh --start 1 --output-dir runs/start1 --no-show
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np

DATA = Path(__file__).resolve().parent
BASE = DATA.parent.parent
sys.path[:0] = [str(BASE / folder) for folder in ("test", "methods", "Problems")]
from paper_runs import GROUPS, SEED, local_module

TOL, TABLE_BUDGET, _, METHODS = GROUPS["qp"]
CURVE_BUDGET = TABLE_BUDGET
# One-based illustration shared by both figures.
# This start illustrates the effect of acceleration, not an average run.
PLOT_START = 3
PERIODS = (100, 200, 300, 500)
RESTARTS = {f"ASPGMO-{t}": t for t in PERIODS}
PANELS = {"norm6": tuple(METHODS), "norm2": ("ASPGMO", *RESTARTS, "ASPGMO-sc")}


def initial_point(func, start=1):
    """Reproduce row 'start' of the benchmark without changing the model seed."""
    if not isinstance(start, (int, np.integer)) or not 1 <= start <= 200:
        raise ValueError("The benchmark start must be an integer from 1 to 200")
    row = np.random.RandomState(SEED).rand(start, func.dim)[-1]
    return func.width * row + func.interval_start


def run_curve(task):
    name, label, x0, budget = task
    func = local_module("Problems", name)
    period = RESTARTS.get(label)
    method = local_module("methods", "ABB_L_rs" if period else METHODS[label])
    options = {"restart": period} if period else {}
    result = method.MGD(func, x0.copy(), TOL, budget, return_info=True,
                        record_residuals=True, continue_after_tol=True, **options)
    if result.status == "accuracy_failure":
        raise RuntimeError(f"{name} {label} at k={len(result.steps)}: {result.message}")
    if not np.array_equal(result.trajectory[0], x0):
        raise RuntimeError(f"{name} {label} changed the initial point")
    values = np.column_stack((result.residuals, result.residual_bounds))
    if len(values) != len(result.trajectory) or not np.isfinite(values).all():
        raise RuntimeError(f"{name} {label} has an incomplete residual history")
    last = len(values) - 1
    # Retain actual iterates at the budget, at first attainment and at both ends
    # for independent verification, without storing every 1000-dimensional vector.
    indices = sorted({0, min(1, last), min(TABLE_BUDGET, last), last, result.first_hit or 0})
    print(f"{name} {label}  k={last}  first_hit={result.first_hit}  R={values[-1,0]:.7g}",
          flush=True)
    return label, values, result.first_hit, indices, result.trajectory[indices]


def compute(name, panels, budget, jobs, start=PLOT_START):
    if not 1 <= budget <= TABLE_BUDGET:
        raise ValueError(f"Iteration budget must be between 1 and {TABLE_BUDGET}")
    x0 = initial_point(local_module("Problems", name), start)
    labels = dict.fromkeys(label for panel in panels for label in PANELS[panel])
    tasks = [(name, label, x0, budget) for label in labels]
    if jobs == 1:
        rows = list(map(run_curve, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            rows = list(pool.map(run_curve, tasks))
    if len({values[0, 0] for _, values, *_ in rows}) != 1:
        raise RuntimeError(f"{name} has inconsistent initial residuals")
    return {label: (values, hit, indices, points)
            for label, values, hit, indices, points in rows}


def save_panel(base, panel, results, start=PLOT_START):
    samples = {}
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "k", "residual", "lower", "upper"])
        for label in PANELS[panel]:
            values, hit, indices, points = results[label]
            writer.writerows((label, k, *row) for k, row in enumerate(values))
            samples[label + "_k"] = indices
            samples[label + "_x"] = points
    np.savez_compressed(base.with_suffix(".npz"), seed=SEED, start=start,
                        table_tol=TOL, table_budget=TABLE_BUDGET, **samples)
    with base.with_name(base.name + "_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "restart", "seed", "start", "tol", "table_budget",
                         "first_hit", "hit_by_table_budget", "R_at_table_budget", "last_k", "R_last"])
        for label in PANELS[panel]:
            values, hit, *_ = results[label]
            reached = hit is not None and hit <= TABLE_BUDGET
            writer.writerow([label, RESTARTS.get(label), SEED, start, TOL, TABLE_BUDGET,
                             hit, reached if reached or len(values) > TABLE_BUDGET else "",
                             values[TABLE_BUDGET, 0] if len(values) > TABLE_BUDGET else "",
                             len(values) - 1, values[-1, 0]])


STYLES = {
    "PGMO": (r"PGMO$_L$", "#4c387d", "-"),
    "APGMO": (r"APGMO$_L$", "#c77b00", "--"),
    "APGMO-sc": (r"APGMO$_{\rm sc}$", "#272b33", "-."),
    "SPGMO": (r"SPGMO$_L$", "#008564", (0, (4, 1, 1, 1))),
    "ASPGMO": (r"ASPGMO$_L$", "#cb402c", "-"),
    "ASPGMO-sc": (r"ASPGMO$_{\rm sc}$", "#0066b3", "-"),
    "ASPGMO-100": (r"ASPGMO$_L$-100", "#008564", "--"),
    "ASPGMO-200": (r"ASPGMO$_L$-200", "#6f4090", "-."),
    "ASPGMO-300": (r"ASPGMO$_L$-300", "#c77b00", (0, (3, 1))),
    "ASPGMO-500": (r"ASPGMO$_L$-500", "#272b33", (0, (5, 1, 1, 1))),
}


def early_detail(ax, series, styles, budget, tol, end):
    """Magnify the first few accepted iterates in a free region on the right."""
    lo, hi = np.log10(ax.get_ylim())
    # Reserve room for tick labels and avoid obscuring any of the four curves.
    right = np.concatenate([np.asarray(v)[budget // 2:] for v in series.values()])
    occupied = (np.log10(right[right > 0]) - lo) / (hi - lo)
    levels = np.sort(np.r_[0., 1., occupied, (np.log10(tol)-lo)/(hi-lo)])
    gap = np.diff(levels)
    j = int(np.argmax(gap))
    if gap[j] < 0.34:
        return
    height = min(0.31, gap[j] - 0.12)
    bottom = levels[j] + 0.08 + (gap[j] - 0.12 - height) / 2
    inset = ax.inset_axes([0.59, bottom, 0.375, height])
    inset.set_yscale("log")
    inset.set_xlim(0, end)
    inset.set_ylim(ax.get_ylim())
    inset.set_yticks(ax.get_yticks())
    inset.set_xticks(np.linspace(0, end, 5, dtype=int))
    inset.tick_params(labelsize=8, length=2, pad=2)
    inset.minorticks_off()
    inset.grid(which="major", linewidth=0.4, color="#e1e4e9")
    inset.axhline(tol, color="#596271", ls="--", lw=0.75)
    for label, curve in series.items():
        _, color, style = styles[label]
        part = np.asarray(curve)[:end+1]
        inset.plot(np.arange(len(part)), np.ma.masked_less_equal(part, 0),
                   color=color, linestyle=style, linewidth=1.05)


def draw_residuals(base, series, styles, budget, tol, *, close=True, dpi=500, zoom_end=None):
    """Draw actual iterates only. Run metadata is kept in the accompanying files."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    ax.set_yscale("log")
    ax.set_xlim(0, budget)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_xlabel(r"Iteration $k$", fontsize=12)
    ax.set_ylabel(r"$\|d(x^k)\|_2$", fontsize=12)
    ax.grid(which="major", linewidth=0.5, color="#e1e4e9")
    ax.set_axisbelow(True)
    ax.axhline(tol, color="#596271", ls="--", lw=1.0, zorder=1)
    for label, r in series.items():
        text, color, style = styles[label]
        # A true zero is retained in the CSV. No log floor or tail padding.
        ax.plot(np.arange(len(r)), np.ma.masked_less_equal(r, 0), label=text,
                color=color, linestyle=style, linewidth=1.1)
    lo, hi = ax.get_ylim()
    ax.set_yticks(10.0 ** np.arange(2 * np.ceil(np.log10(lo) / 2),
                                    np.log10(hi), 2))
    if zoom_end is not None:
        early_detail(ax, series, styles, budget, tol, zoom_end)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2 if len(series) == 4 else 3, fontsize=9.6,
              frameon=False, handlelength=2.2, columnspacing=1.2, handletextpad=0.5)
    fig.savefig(base.with_suffix(".png"), dpi=dpi)
    if close:
        plt.close(fig)
    return fig


def draw_panel(base, panel, results, budget, close=True, dpi=500, start=PLOT_START):
    series = {m: results[m][0][:, 0] for m in PANELS[panel]}
    return draw_residuals(base, series, STYLES, budget, TOL, close=close, dpi=dpi)


def load_series(base, labels):
    """Read the exact accepted iteration indices from a saved panel."""
    series = {label: [] for label in labels}
    with base.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            curve = series[row["method"]]
            value = float(row["residual"])
            if int(row["k"]) != len(curve) or not 0 <= value < np.inf:
                raise ValueError(f"{base}: invalid residual history")
            curve.append(value)
    if not all(series.values()):
        raise ValueError(f"{base}: missing curve")
    return series


def redraw_panel(base, panel, close=True):
    """Update an existing PNG without changing the saved trajectory or start."""
    series = load_series(base, PANELS[panel])
    budget = max(len(curve) - 1 for curve in series.values())
    return draw_residuals(base, series, STYLES, budget, TOL, close=close)


def main(panels=("norm6", "norm2")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", nargs="+", choices=("QPg", "QPh"), default=["QPg", "QPh"])
    parser.add_argument("--max-iter", type=int, default=CURVE_BUDGET)
    parser.add_argument("--start", type=int, default=PLOT_START,
                        help="Shared row of the QP benchmark (1 to 200)")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--redraw", action="store_true", help="Render the existing CSVs without rerunning QP")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.start <= 200:
        parser.error("--start must be between 1 and 200")
    if args.jobs < 1 or not 1 <= args.max_iter <= TABLE_BUDGET:
        parser.error(f"--jobs must be positive and --max-iter must be between 1 and {TABLE_BUDGET}")
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.problems:
        if args.redraw:
            for panel in panels:
                redraw_panel(args.output_dir / f"{name}_{panel}", panel, close=args.no_show)
            continue
        results = compute(name, panels, args.max_iter, args.jobs, args.start)
        for panel in panels:
            base = args.output_dir / f"{name}_{panel}"
            save_panel(base, panel, results, args.start)
            draw_panel(base, panel, results, args.max_iter, args.no_show, start=args.start)
    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
