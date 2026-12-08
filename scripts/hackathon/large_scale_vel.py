# %% imports
# PDF of instantaneous w at 500 hPa in the tropics, per HEALPix zoom level, for
# the global hackathon (DYAMOND3, 2020) runs with instantaneous 3D w (SIMS in
# src/hackathon.py).
#
# Every run is read at its highest zoom and coarsened by block means over the
# nested HEALPix children (NaN-aware), so all runs are coarsened the same way.
# A run therefore appears at its own zoom and all coarser ones. The catalog's
# own low zooms are not used: they are made differently per model (IFS z7 is
# linear interpolation, not an area mean).
# Tropics: cells whose centre lies within +-LAT_MAX. HEALPix cells have equal
# area, so no area weights are needed.
#
# Needs the "hackathon" env: /home/m/m301049/.conda/envs/hackathon/bin/python
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, open_3d, w_snapshot
from src.healpix_tools import coarsen_all, lat_band
from src.plotting import despine, savefig, zoom_label
from src.w_pdf import W_EDGES, binned, plot_edges, zoom_counts

# %% open all runs (lazy, only metadata is read)
for name in SIMS:
    da = open_3d(name)[SIMS[name]["var"]]
    print(f"{name:24s} {da.attrs.get('units')!s:9s} {dict(da.sizes)} "
          f"{str(da.time.values[0])[:16]} .. {str(da.time.values[-1])[:16]}")

# %% PDF: compute the histograms (about 30 min, cached in HIST_FILE)
P_W = 500  # hPa
ZOOMS = range(0, 12)
HIST_FILE = "/work/mh0731/m301049/hackathon/w500_tropics_hist.nc"
RECOMPUTE = False


def histograms(name):
    """Counts (zoom, bin) of tropical w at P_W over TIMES; NaN above the max zoom."""
    zmax = SIMS[name]["zoom"]
    masks = {z: lat_band(z, LAT_MAX) for z in ZOOMS}
    counts = 0
    for i, t in enumerate(TIMES):
        counts = counts + zoom_counts(coarsen_all(w_snapshot(name, t, P_W), zmax), masks,
                                      len(ZOOMS))
        print(f"{SIMS[name]['label']}: {i + 1}/{len(TIMES)} {t}", flush=True)
    return counts


if RECOMPUTE or not os.path.exists(HIST_FILE):
    with ThreadPoolExecutor(len(SIMS)) as pool:  # I/O bound, one thread per run
        counts = dict(zip(SIMS, pool.map(histograms, SIMS)))
    hist = xr.Dataset(
        {"counts": (("simulation", "zoom", "bin"), np.stack([counts[n] for n in SIMS]))},
        coords={"simulation": list(SIMS), "zoom": list(ZOOMS),
                "bin_lower": ("bin", W_EDGES[:-1]), "bin_upper": ("bin", W_EDGES[1:])},
        attrs={"description": f"histograms of w (m s-1) at {P_W} hPa, "
                              f"|lat| <= {LAT_MAX}, block means of the highest zoom",
               "times": " ".join(str(t) for t in TIMES)},
    )
    os.makedirs(os.path.dirname(HIST_FILE), exist_ok=True)
    hist.to_netcdf(HIST_FILE)
hist = xr.open_dataset(HIST_FILE)

# %% PDF: plotting settings and helpers
# Linear bins: N_BINS equal bins between two quantiles of w. The y-axis is the
# fraction of all samples of a run in a bin; with the same number of bins in
# every panel these fractions compare across panels. A curve sums to slightly
# less than 1, since the tails outside the quantiles are not shown. Empty bins
# are gaps. The lower y limit is just below the smallest plotted value.
# Zooms: one blue ramp, light (coarse) to dark (fine)
ZOOM_COLORS = dict(zip(range(3, 12), ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                                      "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]))
N_BINS = 40
ZOOMS_PLOT = range(3, 12)  # zooms 0-2 have too few cells in the tropics
TITLE = (f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), {len(TIMES)} snapshots "
         f"{TIMES[0]:%Y-%m-%d} – {TIMES[-1]:%Y-%m-%d}")


def pct(q):
    return f"{100 * q:.6g} %"


def finish(fig, axes, y_min, ylabel="fraction of samples per bin"):
    """Common axis styling of the PDF figures."""
    for ax in axes.flat:
        if not ax.axison:  # panel used for the legend
            continue
        ax.axvline(0, color="0.6", lw=0.5, zorder=0)
        despine(ax)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes.flat[0].set(yscale="log", ylim=(0.8 * y_min, None))
    for ax in axes[-1]:
        ax.set_xlabel(f"w at {P_W} hPa (m s$^{{-1}}$)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)


def plot_per_zoom(q_lo, q_hi, fname):
    """One panel per zoom, all runs available at that zoom. Bins per zoom from
    the smallest q_lo to the largest q_hi quantile of the runs at that zoom."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharey=True, layout="constrained")
    y_min = np.inf
    for ax, z in zip(axes.flat, ZOOMS_PLOT):
        cz = hist.counts.sel(zoom=z).dropna("simulation", how="all")  # runs at this zoom
        edges = plot_edges(cz.values, q_lo, q_hi, N_BINS)
        for name, c in zip(cz.simulation.values, cz.values):
            x, frac = binned(c, edges)
            y_min = min(y_min, np.nanmin(frac))
            ax.plot(x, frac, color=COLORS[name], lw=1.5, label=SIMS[name]["label"])
        ax.set(title=zoom_label(z), xlim=(edges[0], edges[-1]))
    finish(fig, axes, y_min)
    handles, labels = axes.flat[0].get_legend_handles_labels()  # zoom 3 has all runs
    fig.legend(handles, labels, loc="outside lower center", ncols=len(SIMS), frameon=False)
    fig.suptitle(f"{TITLE}, {N_BINS} bins covering the {pct(q_lo)} – {pct(q_hi)} quantiles")
    savefig(fig, fname)


def plot_per_run(q_lo, q_hi, fname):
    """One panel per run, one line per zoom (3 .. the run's highest zoom). The
    same bins and x-axis in all panels: from the smallest q_lo to the largest
    q_hi quantile of the runs at their highest zoom."""
    c_max = [hist.counts.sel(simulation=name, zoom=SIMS[name]["zoom"]).values
             for name in SIMS]
    edges = plot_edges(c_max, q_lo, q_hi, N_BINS)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True,
                             layout="constrained")
    y_min = np.inf
    for ax, name in zip(axes.flat, SIMS):
        zmax = SIMS[name]["zoom"]
        for z in ZOOMS_PLOT:
            if z > zmax:
                break
            x, frac = binned(hist.counts.sel(simulation=name, zoom=z).values, edges)
            y_min = min(y_min, np.nanmin(frac))
            ax.plot(x, frac, color=ZOOM_COLORS[z], lw=1.5, label=zoom_label(z))
        ax.set_title(f"{SIMS[name]['label']} (up to zoom {zmax})")
    axes.flat[0].set_xlim(edges[0], edges[-1])
    # legend in the free sixth panel; the first run (ICON) has all zooms
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    finish(fig, axes, y_min)
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    # the panel above the legend is the last one in its column: label its x-axis
    axes[0, -1].tick_params(labelbottom=True)
    axes[0, -1].set_xlabel(f"w at {P_W} hPa (m s$^{{-1}}$)")
    fig.suptitle(f"{TITLE}, {N_BINS} bins covering the {pct(q_lo)} – {pct(q_hi)} "
                 "quantiles of the highest zooms")
    savefig(fig, fname)


# %% PDF: one panel per zoom, nearly the full distribution (0.001 - 99.999 %)
plot_per_zoom(1e-5, 1 - 1e-5, "w500_pdf_tropics_zooms_q0.001.png")

# %% PDF: one panel per zoom, core of the distribution (1 - 99 %)
plot_per_zoom(0.01, 0.99, "w500_pdf_tropics_zooms_q1.png")

# %% PDF: one panel per run, one line per zoom (0.001 - 99.999 % of the highest zoom)
plot_per_run(1e-5, 1 - 1e-5, "w500_pdf_tropics_runs_q0.001.png")

# %%
