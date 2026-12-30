"""Purity of the pooled nondominated front, for minimization."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .front_values import BASE, FrontData
else:
    from front_values import BASE, FrontData
from profile_style import draw_profile, save_profile
import numpy as np


def coverage(groups, grid=1e-8):
    """Return |P| and (unique vectors, hits) per method, including empty methods.

    Round after pooling and normalizing, then compare exactly on that grid.
    Equal vectors count once in P and once for *each* method attaining them.
    """
    if not np.isfinite(grid) or not 0 <= grid <= 1:
        raise ValueError("grid must be in [0,1]")
    pool = np.vstack(groups)
    if not len(pool):
        return 0, [(0, 0) for _ in groups]
    if not np.isfinite(pool).all():
        raise ValueError("Filter nonfinite points before computing dominance")
    if grid:
        span = np.ptp(pool, axis=0)
        scaled = (pool - pool.min(axis=0)) / np.where(span > 0, span, 1)
        pool = np.rint(scaled / grid)

    unique, ids = np.unique(pool, axis=0, return_inverse=True)
    # np.unique sorts rows lexicographically. Only earlier distinct rows can
    # dominate a row, and every dominated row has a nondominated predecessor.
    front = np.ones(len(unique), dtype=bool)
    for i, point in enumerate(unique):
        if front[i]:
            front[i+1:] &= ~np.all(unique[i+1:] >= point, axis=1)
    counts = []
    for block in np.split(ids.ravel(), np.cumsum([len(x) for x in groups[:-1]])):
        distinct = np.unique(block)
        counts.append((len(distinct), int(front[distinct].sum())))
    return int(front.sum()), counts


def summarize(dataset, grid=1e-8, include_max_iter=False):
    """Compute one common reference front per problem, not per method."""
    rows = []
    eligible = ["converged", "max_iter"] if include_max_iter else ["converged"]
    if not dataset.status:
        eligible = ["unknown"]
        print("No per-start statuses: reporting finite feasible endpoints only, not verified convergence.")
    for name in dataset.problems:
        sets, details = [], []
        for method, label in zip(dataset.methods, dataset.labels):
            F, status, model = dataset.load(name, method)
            if dataset.group == "ordinary" and details and len(F) != details[0]["runs"]:
                raise ValueError(f"{name}: ordinary methods have different numbers of starts")
            valid = np.isfinite(F).all(axis=1)
            use = valid & np.isin(status, eligible)
            sets.append(F[use])
            details.append(dict(problem=name, method=method, label=label, model=model,
                                batch=dataset.archive.parent.name if dataset.archive else "",
                                selection="+".join(eligible), grid=grid, runs=len(F),
                                converged=int(sum(status == "converged")) if dataset.status else "",
                                max_iter=int(sum(status == "max_iter")) if dataset.status else "",
                                invalid=int(sum(~valid)), used=int(sum(use))))
        size, counts = coverage(sets, grid)
        best = max(hits for _, hits in counts)
        for row, (n, hits) in zip(details, counts):
            row.update(unique=n, hits=hits, front=size,
                       purity=hits / size if size else np.nan,
                       ratio=best / hits if hits else (np.inf if size else np.nan))
            rows.append(row)
        print(f"{name:8} |P|={size:4}  " + "  ".join(
            f"{r['method']}={r['purity']:.4f}" for r in details))
    return rows


def plot_profile(rows, group, labels, *, title="Purity"):
    # Each problem contributes once. Undefined fronts are excluded, but a
    # zero contribution (+inf) stays in the denominator at every finite tau.
    ratios = np.array([r["ratio"] for r in rows]).reshape(-1, len(labels))
    ratios = ratios[~np.isnan(ratios).all(axis=1)]
    finite = np.unique(ratios[np.isfinite(ratios)])
    if len(ratios):
        end = max(1.05, 1.05 * finite[-1]) if finite.size else 1.05
        tau = np.r_[finite if finite.size else [1.], end]
        rho = np.column_stack([(col[:, None] <= tau).mean(axis=0) for col in ratios.T])
    else:
        tau, rho = np.empty(0), np.empty((0, len(labels)))
    return draw_profile(group, title, tau, rho, labels, outside=title != "Purity")


def main(group, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--output-dir", type=Path, help="default: <data-dir>/Metric")
    parser.add_argument("--grid", type=float, default=1e-8, help="normalized grid spacing, 0 for exact comparisons")
    parser.add_argument("--include-max-iter", action="store_true", help="also count finite endpoints at the iteration cap")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    dataset = FrontData(group, args.data_dir)
    rows = summarize(dataset, args.grid, args.include_max_iter)
    dest = args.output_dir or dataset.data / "Metric"
    dest.mkdir(parents=True, exist_ok=True)
    stem = {"ordinary": "Purity", "qp": "Purity_QP2000", "ps": "Purity_PS"}[group]
    fig = plot_profile(rows, group, dataset.labels)
    with TemporaryDirectory(dir=dest) as folder:
        out = Path(folder) / stem
        with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        save_profile(fig, out.with_suffix(".png"))
        for path in Path(folder).iterdir():
            path.replace(dest / path.name)
    print(f"Saved {dest / stem} (.csv and .png)")
    import matplotlib.pyplot as plt
    if not args.no_show:
        plt.show()
    plt.close(fig)
