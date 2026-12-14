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


# DCS overlay on maps: green stands out against red/blue/white (RdBu) fields
DCS_FILL, DCS_EDGE = "#00e676", "#004d1a"


def global_axes(fig, *args, central_longitude=180):
    """Global Robinson GeoAxes with thin coastlines (``args`` as fig.add_subplot)."""
    import cartopy.crs as ccrs

    ax = fig.add_subplot(*args, projection=ccrs.Robinson(central_longitude=central_longitude))
    ax.set_global()
    ax.coastlines(lw=0.4, color="0.3")
    return ax


def draw_objects(ax, labels, fill=DCS_FILL, edge=DCS_EDGE, alpha=0.85, width=1):
    """Overlay objects of a nested HEALPix label field (-1: none) on a GeoAxes:
    filled in one colour (``fill=None``: outlines only), each object outlined
    (``width`` image pixels, inside the objects).

    The outlines are found in image space (pixels whose object differs from a
    neighbour pixel), so they stay thin at any map scale. Create the figure
    with the final dpi: healpix_show samples at the figure dpi.
    """
    import easygems.healpix as egh
    from matplotlib.colors import ListedColormap
    from scipy.ndimage import binary_dilation

    im = egh.healpix_show(np.where(labels >= 0, labels, np.nan).astype("f8"), ax=ax,
                          cmap=ListedColormap([fill or "none"]),
                          alpha=0 if fill is None else alpha, interpolation="nearest")
    img = np.ma.filled(im.get_array().astype("f8"), np.nan)
    is_edge = np.zeros(img.shape, bool)
    for d in (0, 1):
        n = img.shape[d]
        a, b = np.take(img, range(n - 1), d), np.take(img, range(1, n), d)
        diff = (a != b) & (np.isfinite(a) | np.isfinite(b))  # NaN != NaN: exclude both-NaN
        sl = [slice(None)] * 2
        sl[d] = slice(1, None)
        is_edge[tuple(sl)] |= diff & np.isfinite(b)
        sl[d] = slice(None, -1)
        is_edge[tuple(sl)] |= diff & np.isfinite(a)
    if width > 1:
        is_edge = binary_dilation(is_edge, iterations=width - 1) & np.isfinite(img)
    ax.imshow(np.where(is_edge, 1.0, np.nan), extent=im.get_extent(), origin="lower",
              cmap=ListedColormap([edge]), interpolation="none")
