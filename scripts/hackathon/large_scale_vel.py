# %% imports
# PDF of instantaneous w at 300 hPa in the tropics, per HEALPix zoom level, for
# the global hackathon (DYAMOND3, 2020) runs with instantaneous 3D w (SIMS in
# src/hackathon.py), from all 1460 common 6-hourly snapshots (TIMES_ALL): the
# coarse zooms have few cells per snapshot (zoom 3: 384 in the tropics).
#
# Every run is read at its highest zoom and coarsened by block means over the
# nested HEALPix children (NaN-aware), so all runs are coarsened the same way.
# A run therefore appears at its own zoom and all coarser ones. The catalog's
# own low zooms are not used: they are made differently per model (IFS z7 is
# linear interpolation, not an area mean).
# Tropics: cells whose centre lies within +-LAT_MAX. HEALPix cells have equal
# area, so no area weights are needed.
#
# Reads are grouped by time chunk (time_blocks): ICON gh and NICAM store 4 time
# steps per chunk, ARP-GEM 28. Blocks run in forked processes (sum_over_blocks).
# IFS omega -> w uses the density from zoom-7 T and q (RHO_ZOOM): ~2x faster for
# IFS than zoom 11, rms error 0.5 %.
#
# Needs the "hackathon3" env (zarr 3 for hsc0021) and a compute node, ~1 h.
# Run it as a script in a fresh process: in a session that has already opened
# the stores, every worker would inherit them.
#   sbatch --partition=compute --account=bu1562 --nodes=1 --exclusive --time=08:00:00 \
#     --output=/work/mh0731/m301049/hackathon/logs/large_scale_vel_%j.log \
#     --wrap="/home/m/m301049/.conda/envs/hackathon3/bin/python scripts/hackathon/large_scale_vel.py"
import os
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES_ALL, open_3d, sum_over_blocks, w_block
from src.healpix_tools import coarsen_all, lat_band
from src.plotting import despine, savefig, zoom_label
from src.w_pdf import W_EDGES, binned_cut, tail_edges, zoom_counts

# %% PDF: compute the histograms (cached in HIST_FILE)
# One run after the other (sum_over_blocks: a fresh pool of forked processes
# per run). A run's counts are saved in PART_DIR when it is done; an
# interrupted computation resumes from there.
P_W = 300  # hPa
ZOOMS = range(0, 12)
RHO_ZOOM = 7  # IFS: zoom of T and q for the density in omega -> w
HIST_FILE = f"/work/mh0731/m301049/hackathon/w{P_W}_tropics_hist_all.nc"
PART_DIR = HIST_FILE.removesuffix(".nc") + "_parts"
RECOMPUTE = False
N_WORKERS = 24  # processes per run; IFS: ~5 GB metadata + ~3 GB per block
MASKS = {z: lat_band(z, LAT_MAX) for z in ZOOMS}


def block_counts(task):
    """Counts (zoom, bin) of tropical w at P_W, summed over ``times`` (one time
    chunk of the run); NaN above the run's highest zoom. ``task``: (name, times)."""
    name, times = task
    zmax = SIMS[name]["zoom"]
    w = w_block(name, times, P_W, rho_zoom=RHO_ZOOM)
    return sum(zoom_counts(coarsen_all(x, zmax), MASKS, len(ZOOMS)) for x in w)


def run_counts(name):
    """Counts (zoom, bin) of one run summed over TIMES_ALL (cached in PART_DIR)."""
    part = f"{PART_DIR}/{name}.npy"
    if os.path.exists(part):
        return np.load(part)
    counts = sum_over_blocks(name, TIMES_ALL, block_counts, N_WORKERS)
    os.makedirs(PART_DIR, exist_ok=True)
    np.save(part, counts)
    return counts


if RECOMPUTE or not os.path.exists(HIST_FILE):
    if RECOMPUTE:
        shutil.rmtree(PART_DIR, ignore_errors=True)
    counts = {name: run_counts(name) for name in SIMS}
    hist = xr.Dataset(
        {"counts": (("simulation", "zoom", "bin"), np.stack([counts[n] for n in SIMS]))},
        coords={"simulation": list(SIMS), "zoom": list(ZOOMS),
                "bin_lower": ("bin", W_EDGES[:-1]), "bin_upper": ("bin", W_EDGES[1:])},
        attrs={"description": f"histograms of w (m s-1) at {P_W} hPa, "
                              f"|lat| <= {LAT_MAX}, block means of the highest zoom; "
                              f"IFS: density from T, q at zoom {RHO_ZOOM}",
               "times": f"{TIMES_ALL[0]} .. {TIMES_ALL[-1]} every 6 h ({len(TIMES_ALL)})"},
    )
    hist.to_netcdf(HIST_FILE)
    shutil.rmtree(PART_DIR)
hist = xr.open_dataset(HIST_FILE)

# %% the runs (lazy, only metadata is read; after the computation, see above)
for name in SIMS:
    da = open_3d(name)[SIMS[name]["var"]]
    print(f"{name:24s} {da.attrs.get('units')!s:9s} {dict(da.sizes)} "
          f"{str(da.time.values[0])[:16]} .. {str(da.time.values[-1])[:16]}")

# %% PDF: plotting settings and helpers
# Linear bins: N_BINS + 1 equal bins per panel, one centred on w = 0
# (tail_edges). Each curve is cut where fewer than N_TAIL samples of its run and
# zoom lie beyond (tail_limits), so the x range grows with the sample size; a
# panel spans the widest curve. The y-axis is the fraction of all samples of a
# run in a bin; with the same number of bins in every panel these fractions
# compare across panels. Empty bins are gaps. The
# lower y limit is just below the smallest plotted value.
N_BINS = 40
N_TAIL = 10  # samples beyond the end of a curve
ZOOMS_PLOT = range(3, 12)  # zooms 0-2 have too few cells in the tropics
TITLE = (f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), {len(TIMES_ALL)} 6-hourly snapshots "
         f"{TIMES_ALL[0]:%Y-%m-%d} – {TIMES_ALL[-1]:%Y-%m-%d}, ~{N_BINS} bins, one centred on 0; "
         f"curves end where < {N_TAIL} samples lie beyond")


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


def draw_zoom(ax, z, runs=None):
    """Curves of ``runs`` (default: all available) at zoom ``z`` into ``ax``, with
    bins over their widest tail limits. Returns the smallest plotted value."""
    cz = hist.counts.sel(zoom=z).dropna("simulation", how="all")  # runs at this zoom
    if runs is not None:
        cz = cz.sel(simulation=runs)
    edges = tail_edges(cz.values, N_TAIL, N_BINS)
    y_min = np.inf
    for name, c in zip(cz.simulation.values, cz.values):
        x, frac = binned_cut(c, edges, N_TAIL)
        y_min = min(y_min, np.nanmin(frac))
        ax.plot(x, frac, color=COLORS[name], lw=1.5, label=SIMS[name]["label"])
    ax.set(title=zoom_label(z), xlim=(edges[0], edges[-1]))
    return y_min


def plot_per_zoom(fname):
    """One panel per zoom, all runs available at that zoom."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharey=True, layout="constrained")
    y_min = min(draw_zoom(ax, z) for ax, z in zip(axes.flat, ZOOMS_PLOT))
    finish(fig, axes, y_min)
    handles, labels = axes.flat[0].get_legend_handles_labels()  # zoom 3 has all runs
    fig.legend(handles, labels, loc="outside lower center", ncols=len(SIMS), frameon=False)
    fig.suptitle(TITLE)
    savefig(fig, fname)


def plot_one_zoom(z, runs, fname):
    """One zoom, only ``runs``."""
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    finish(fig, np.array([[ax]]), draw_zoom(ax, z, runs))
    ax.legend(frameon=False)
    fig.suptitle(TITLE.replace("snapshots ", "snapshots\n", 1).replace("; ", ";\n"), fontsize=9)
    savefig(fig, fname)


# %% PDF: one panel per zoom
plot_per_zoom(f"w{P_W}_pdf_tropics_zooms.png")

# %% PDF: zoom 3, main runs only (ICON = hsc0021, IFS uncoupled, NICAM)
plot_one_zoom(3, ["hsc0021", "ifs_tco3999_rcbmf", "nicam_gl11"], f"w{P_W}_pdf_tropics_zoom3_main.png")

# %%
