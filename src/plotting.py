"""Shared plot helpers."""
import matplotlib.pyplot as plt
import numpy as np

from src.healpix_tools import resolution

PLOT_DIR = "/home/m/m301049/wivern_retrieval/plots"


def zoom_label(z):
    return f"zoom {z} (~{resolution(z):.3g} km)"


def despine(*axes):
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)


def savefig(fig, fname):
    """Save to PLOT_DIR and show."""
    fig.savefig(f"{PLOT_DIR}/{fname}", dpi=150, bbox_inches="tight")
    plt.show()


def plot_size_contribution(contrib, labels, colors, ylabel, title, fname):
    """Cumulative contribution of DCS size bins to a flux, over size percentile.

    contrib: {run: dict(frac, area)}: ``frac`` the contribution of each of the
    equal-count size bins (smallest first), ``area`` the areas (km2) of all
    objects of the run.
    Top: cumulative contribution at the upper bin edges, with a dot at the end
    (the total share of DCS). Bottom (shared x): DCS area at each percentile.
    """
    fig, (ax, ax_a) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True, height_ratios=[2, 1],
                                   layout="constrained")
    pct_fine = np.linspace(0, 100, 401)
    for name, c in contrib.items():
        x = np.linspace(0, 100, c["frac"].size + 1)
        cum = np.concatenate([[0], np.cumsum(c["frac"])])
        ax.plot(100, cum[-1], "o", color=colors[name], ms=5, clip_on=False)
        ax.plot(x, cum, color=colors[name], lw=1.5, label=f"{labels[name]} ({c['area'].size} DCS)")
        ax_a.plot(pct_fine, np.percentile(c["area"], pct_fine), color=colors[name], lw=1.5)
    ax.set(ylim=(0, 1), ylabel=ylabel)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax_a.set(yscale="log", ylabel="DCS area (km²)", xlabel="DCS size percentile (%)")
    despine(ax, ax_a)
    ax_a.set_xticks(np.arange(0, 101, 20))
    ax_a.set_xlim(0, 101.5)  # room for the line ends at 100 %
    ax.set_title(title, fontsize=9)
    savefig(fig, fname)
