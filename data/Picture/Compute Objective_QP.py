"""QP 散点图，主图与放大图使用同一批完整目标 F_i(x) = f_i(x) + g_i(x)。

python -B "data/Picture/Compute Objective_QP.py" --data-dir data --no-show --all
python -B "data/Picture/Compute Objective_QP.py" --problems QPe QPf QPg QPh --no-show
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Metric"))
sys.path.append(str(HERE.parents[1]))
from front_values import FrontData
from paper_runs import GROUPS
from data.error.definition4_curves import STYLES as NORM_STYLES

import numpy as np


# 在 PyCharm 中直接修改 r 即可切换问题。0 到 7 依次对应 QPa 到 QPh。
r = 6
Problem = list(GROUPS["qp"][2])

# 每个问题单独设置子图，修改对应行即可。这里填原始目标值，包含坐标轴的科学计数倍率。
# 四个数依次为 (横轴下限, 横轴上限, 纵轴下限, 纵轴上限)。
# 手动范围始终生效，即使框内没有点。填 "auto" 自动选取范围，填 None 关闭子图。
ZOOM = {
    "QPa": "auto",                       # 示例 (-200, -100, -150, -60)
    "QPb": "auto",                       # 示例 (0, 500, -200, -70)
    "QPc": "auto",                       # 示例 (0, 5e3, -200, -10)
    "QPd": "auto",                       # 示例 (0, 5e4, -200, 0)
    "QPe": None,                         # 只画主图
    "QPf": (1.15e8, 2.55e8, -7.5e4, -6.25e4),
    "QPg": (0.50e11, 5.25e11, -1.06e7, -8.1e6),
    "QPh": (0, 3.5e11, -1.065e7, -6.5e6),
}

# 这些问题与 QP_norm6 共用配色、图例和版式。是否显示放大图仅由 ZOOM 控制。
# 放大图位置依次为左边距、下边距、宽、高（主图占比）。
NORM_INSETS = {
    "QPe": (0.50, 0.21, 0.38, 0.20),
    "QPf": (0.34, 0.16, 0.62, 0.355),
    "QPg": (0.32, 0.21, 0.64, 0.49),
    "QPh": (0.28, 0.24, 0.66, 0.49),
}

Method = list(GROUPS["qp"][3])
# 只画三种缩放方法时可改为 Method = ["SPGMO", "ASPGMO", "ASPGMO-sc"]
STYLE = {
    "PGMO":      ("PGMO$_L$",   "purple", "*"),
    "APGMO":     ("APGMO$_L$",  "orange", "^"),
    "APGMO-sc":  ("APGMO_sc",   "black",  "."),
    "SPGMO":     ("SPGMO$_L$",  "green",  "o"),
    "ASPGMO":    ("ASPGMO$_L$", "red",    "s"),
    "ASPGMO-sc": ("ASPGMO_sc",  "blue",   "D"),
}

def load_composite_points(dataset, problem, methods, *, with_status=False):
    """保留有限的收敛点及迭代上限点。无记录的历史终点单独注明。"""
    points, statuses = {}, {}
    for method in methods:
        # 与 Purity 共用 front_values.objective_values 中的 Func.Val(x) + Func.g(x)。
        # 若旧批次与现行定义不同，load 会核对旧公式并返回已含 g 的存档目标。
        F, status, model = dataset.load(problem, method)
        if F.ndim != 2 or F.shape[1] != 2:
            raise ValueError(f"{problem} {method}: expected two composite objectives")
        valid = np.isfinite(F).all(axis=1) & np.isin(status, ("converged", "max_iter", "unknown"))
        points[method] = F[valid]
        statuses[method] = status[valid]
        print(f"{problem} {method}  F=f+g  model={model}  plotted={valid.sum()}/{len(F)}")
    return (points, statuses) if with_status else points


def zoom_bounds(problem, points):
    bounds = ZOOM.get(problem, "auto")
    if bounds is None:
        return None
    if bounds != "auto":
        try:
            x0, x1, y0, y1 = map(float, bounds)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{problem} 的 ZOOM 应为 (x_min, x_max, y_min, y_max)、'auto' 或 None") from exc
        if not np.isfinite([x0, x1, y0, y1]).all() or x0 >= x1 or y0 >= y1:
            raise ValueError(f"{problem} 子图范围 {bounds} 无效。上下限必须有限，下限必须小于上限。")
        return x0, x1, y0, y1

    # 由两个单目标最小值对应的点确定前沿所在区域，两侧各留 5%。
    # 若该区域与全部数据范围相同，则无需重复画一张相同的图。
    if not any(len(F) for F in points.values()):
        return None
    F = np.vstack(list(points.values()))
    lo = F.min(axis=0)
    hi = np.array([F[F[:, 1].argmin(), 0], F[F[:, 0].argmin(), 1]])
    pad = 0.05 * (hi - lo)
    if np.any(pad <= 0) or np.all(F <= hi + pad):
        return None
    return lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1]


def norm_scatter_style(method, marker, color):
    """Keep the smaller, overlapping markers visible along the same front."""
    if marker == "x":
        size = {"SPGMO": 25, "ASPGMO": 14}.get(method, 11)
        return dict(marker=marker, s=size, color=color, linewidths=0.8, alpha=0.86)
    if method in ("SPGMO", "ASPGMO"):
        return dict(marker=marker, s=22 if method == "SPGMO" else 10,
                    facecolors="none", edgecolors=color, linewidths=0.75)
    return dict(marker=marker, s=5 if method == "ASPGMO-sc" else 14,
                color=color, linewidths=0.35)


def norm_layout(ax, inset, handles, labels):
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.ticker import MaxNLocator

    ax.set_xlabel(r"$F_1(x)$", fontsize=12)
    ax.set_ylabel(r"$F_2(x)$", fontsize=12)
    for axes in (ax, inset):
        if axes is None:
            continue
        main = axes is ax
        axes.grid(which="major", linewidth=0.5 if main else 0.4, color="#e1e4e9")
        axes.set_axisbelow(True)
        axes.ticklabel_format(axis="both", style="sci", scilimits=(0, 0),
                              useMathText=True, useOffset=False)
        for axis in (axes.xaxis, axes.yaxis):
            axis.get_offset_text().set_fontsize(10 if main else 8)
            if main:
                axis.set_major_locator(MaxNLocator(nbins=6))
            else:
                n = 8 if axis is axes.xaxis else 5
                axis.set_major_locator(MaxNLocator(nbins=n, steps=(1, 2, 2.5, 5, 10)))
        if not main:
            axes.tick_params(labelsize=8, length=2, pad=2)
            for spine in axes.spines.values():
                spine.set_color("#596271")
                spine.set_linewidth(0.7)
    if handles:
        # A mixed method shows both symbols under one label, keeping six entries.
        ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)},
                  loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.6,
                  frameon=False, handlelength=2.2, columnspacing=1.2, handletextpad=0.5,
                  markerscale=1.35)
    else:
        ax.text(.5, .8, "No valid endpoints", transform=ax.transAxes, ha="center")


def plot_qp(problem, dataset=None):
    import matplotlib.pyplot as plt

    if dataset is None:
        dataset = FrontData("qp")
    points, statuses = load_composite_points(dataset, problem, Method, with_status=True)
    bounds = zoom_bounds(problem, points)
    norm = problem in NORM_INSETS
    fig, ax = (plt.subplots(figsize=(6.4, 4.8), layout="constrained") if norm
               else plt.subplots(figsize=(8, 6)))
    inset = None
    inset_count = 0
    if bounds is not None:
        x0, x1, y0, y1 = bounds
        inset = ax.inset_axes(NORM_INSETS.get(problem, (0.21, 0.27, 0.38, 0.35)))
        inset.set(xlim=(x0, x1), ylim=(y0, y1))
        inset.tick_params(labelsize=10)

    has_limits = False
    handles, labels = [], []
    for method, F in points.items():
        if not len(F):
            continue
        label, color, marker = STYLE[method]
        if norm:
            label, color, _ = NORM_STYLES[method]
        symbols = []
        capped = statuses[method] == "max_iter"
        has_limits |= bool(capped.any())
        # A capped run keeps its method color but uses a cross in both views.
        for selected, symbol, size in ((~capped, marker, 10), (capped, "x", 15)):
            if not selected.any():
                continue
            x, y = F[selected].T
            style = (norm_scatter_style(method, symbol, color) if norm
                     else dict(marker=symbol, s=size, c=color))
            symbols.append(ax.scatter(x, y, label=label if not symbols else "_nolegend_", **style))
            if inset is not None:
                inside = (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
                inset_count += int(inside.sum())
                inset.scatter(x[inside], y[inside], **style)
        if norm:
            handles.append(tuple(symbols))
            labels.append(label)

    if inset is not None:
        print(f"{problem} 子图  F1 ∈ [{x0:g}, {x1:g}]  F2 ∈ [{y0:g}, {y1:g}]  点数 = {inset_count}")
        if not inset_count:
            print(f"当前范围内没有点，已保留指定范围。请调整 ZOOM['{problem}'] 或使用 'auto'。")

    if norm:
        norm_layout(ax, inset, handles, labels)
        return fig

    ax.set_xlabel(r"$F_1(x)$", fontsize=16)
    ax.set_ylabel(r"$F_2(x)$", fontsize=16)
    title = problem if dataset.status else f"{problem} (convergence unverified)"
    ax.set_title(title, fontsize=18)
    ax.tick_params(labelsize=14)
    if has_limits:
        ax.scatter([], [], marker="x", s=24, c="#555555", label="Iteration limit")
    if not any(len(F) for F in points.values()):
        ax.text(.5, .8, "No valid endpoints", transform=ax.transAxes, ha="center")
    else:
        ax.legend(loc="lower right" if inset is not None else "best", fontsize=14)
    for axes in (ax, inset):
        if axes is None:
            continue
        axes.ticklabel_format(axis="both", style="sci", scilimits=(0, 0), useMathText=True)
        for axis in (axes.xaxis, axes.yaxis):
            axis.get_offset_text().set_fontsize(14 if axes is ax else 10)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent)
    parser.add_argument("--output-dir", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--problems", nargs="+", help="e.g. QPa QPg QPh")
    selection.add_argument("--all", action="store_true", help="Plot every problem in the current QP batch")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset = FrontData("qp", args.data_dir)
    problems = dataset.problems if args.all else args.problems
    if not problems:
        problems = [Problem[r] if Problem[r] in dataset.problems else dataset.problems[0]]
    missing = set(problems) - set(dataset.problems)
    if missing:
        parser.error(f"Missing from this QP batch: {sorted(missing)}")
    dest = args.output_dir or dataset.data / "Picture"
    dest.mkdir(parents=True, exist_ok=True)
    for problem in problems:
        figure = plot_qp(problem, dataset)
        output = dest / f"{problem}.png"
        figure.savefig(output, dpi=500, bbox_inches=None if problem in NORM_INSETS else "tight")
        print("Saved", output)
        if args.no_show:
            plt.close(figure)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
