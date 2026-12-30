"""Shared rendering for the paper's performance and purity profiles."""
import numpy as np


# Column order matches the exports in test/paper_output.py.
QP_STYLES = (("#4c387d", "-."), ("#c77b00", "--"), ("#272b33", ":"),
             ("#008564", "-."), ("#cb402c", "--"), ("#0066b3", ":"))
PS_STYLES = (("PGMO", "#bf6200", "--"), ("APGMO", "#155db2", "-."),
             ("SPGMO", "#007957", "-"), ("ASPGMO", "#bf2141", ":"))


def ordinary_legend_labels(labels):
    """Match the error plots without changing method IDs in the data or lines."""
    names = {"PGMO_ls": r"PGMO$_{\rm ls}$", "SPGMO_ls": r"SPGMO$_{\rm ls}$",
             "MPG-Explicit": r"PGMO$_{\rm ex}$", "SPGMO-Explicit": r"SPGMO$_{\rm ex}$"}
    return [names.get(label, label) for label in labels]


def ordinary_styles(labels):
    """Keep the same method colors across fronts, performance and scatter plots."""
    styles = {"PGMO_ls": ("#bf6200", "--"), "SPGMO_ls": ("#007957", "-."),
              "MPG-Explicit": ("#663b94", "-"), "SPGMO-Explicit": ("#bf2141", ":")}
    return [styles[label] for label in labels]


def _format_axes(ax, title, end):
    from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter

    ax.set_xscale("log")
    if end < 4:
        # Use round multipliers even when the last empirical ratio is fractional.
        ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(1, end)
        ticks = ticks[(ticks >= 1) & (ticks <= end)]
    else:
        ticks = np.outer(10. ** np.arange(1 + int(np.log10(end))), [1, 2, 5]).ravel()
        ticks = ticks[ticks <= end]
        ticks = ticks[::max(1, int(np.ceil(len(ticks) / 9)))]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1, end)
    ax.set_ylim(-0.012, 1.03)
    ax.set_title(title, fontsize=19, pad=10)
    ax.set_xlabel(r"$\tau$", fontsize=16)
    ax.set_ylabel(r"$\rho(\tau)$", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.set_axisbelow(True)
    ax.grid(color="#dce1e6", linewidth=0.8)


def draw_profile(group, title, tau, rho, labels, *, outside=False):
    """Draw the supplied step values without resampling or changing their normalization."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 5.6), layout="constrained")
    _format_axes(ax, title, tau[-1] if len(tau) else 2.)
    if not len(tau):
        ax.text(.5, .5, "No eligible endpoints" if title == "Purity" else "No measurable spread",
                ha="center", transform=ax.transAxes)
        return fig

    if group == "ordinary":
        styles = ordinary_styles(labels)
        names = ordinary_legend_labels(labels)
    elif group == "qp":
        styles = QP_STYLES
        names = [s.replace("_L", "$_L$").replace("_sc", r"$_{\rm sc}$") for s in labels]
    elif group == "ps":
        styles = [(color, style) for _, color, style in PS_STYLES]
        names = [s.removesuffix("_bt") + r"$_{\rm bt}$" for s in labels]
    else:
        raise ValueError(f"Unknown profile group: {group}")

    for label, (color, style), curve in zip(labels, styles, rho.T, strict=True):
        line, = ax.step(tau, curve, where="post", label=label, color=color, linestyle=style,
                        linewidth=2.3 if group == "qp" else 2.5)
        if title == "Purity" and style == "-":
            # Keep overlapping dashed profiles visible above a solid line.
            line.set_zorder(1.9)
    if outside or (group == "ordinary" and len(labels) == 6):
        ax.legend(labels=names, loc="upper center", bbox_to_anchor=(.5, -.17),
                  ncol=3 if len(labels) == 6 else 2, fontsize=11.5,
                  frameon=False, columnspacing=1.3)
    elif group == "qp":
        # Purity has a horizontal curve at rho = 0.5 across the entire plot.
        center = (.5, .65) if title == "Purity" else (.5, .5)
        ax.legend(labels=names, loc="center", bbox_to_anchor=center, ncol=2,
                  fontsize=13, columnspacing=1.3, framealpha=0.96)
    else:
        ax.legend(labels=names, loc="lower right", fontsize=13, framealpha=0.96)
    return fig


def save_profile(fig, path):
    """Use a fixed physical size and resolution for adjacent LaTeX panels."""
    fig.savefig(path, dpi=300)
