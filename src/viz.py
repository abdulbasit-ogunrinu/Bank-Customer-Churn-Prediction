"""Shared plotting style and small chart helpers."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import config as C


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#C9D2DA",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#E8EDF2",
            "grid.linewidth": 0.8,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": C.PALETTE["navy"],
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": "#3D4A54",
            "xtick.color": "#5C6B73",
            "ytick.color": "#5C6B73",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.size": 10,
            "font.family": "DejaVu Sans",
        }
    )


def save(fig, name: str) -> None:
    path = C.FIG / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure -> {path.name}")


def churn_rate_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion - correct at small n, unlike normal approx."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bar_with_ci(ax, labels, rates, ns, color=C.PALETTE["teal"], overall=None):
    """Vertical bars with Wilson 95% intervals and an optional overall-rate line."""
    x = np.arange(len(labels))
    cis = [churn_rate_ci(int(round(r * n)), int(n)) for r, n in zip(rates, ns)]
    lo = np.array([c[0] for c in cis])
    hi = np.array([c[1] for c in cis])
    rates = np.asarray(rates, dtype=float)
    ax.bar(x, rates, color=color, width=0.62, zorder=3)
    ax.errorbar(
        x, rates,
        yerr=[np.clip(rates - lo, 0, None), np.clip(hi - rates, 0, None)],
        fmt="none", ecolor="#3D4A54", elinewidth=1.1, capsize=3, zorder=4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if overall is not None:
        ax.axhline(overall, color=C.PALETTE["coral"], ls="--", lw=1.3, zorder=5)
    for xi, r, n, h in zip(x, rates, ns, hi):
        ax.annotate(f"{r:.1%}", (xi, h), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=8.5, color="#2A3540", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85),
                    zorder=6)
        ax.annotate(f"n={int(n):,}", (xi, 0), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=7.5, color="white")
    ymax = max(rates) * 1.22 + 0.03
    ax.set_ylim(0, ymax)
    step = 0.2 if ymax > 0.55 else (0.1 if ymax > 0.22 else 0.05)
    ax.set_yticks(np.arange(0, min(1.0, ymax) + 1e-9, step))
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def pct_axis(ax, axis="y"):
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v:.0%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def money_axis(ax, axis="x", scale=1e6, unit="m"):
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"${v / scale:,.1f}{unit}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def footer(fig, text: str) -> None:
    fig.text(0.005, -0.02, text, fontsize=7.5, color="#7A8791", ha="left")
