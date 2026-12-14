# %% imports
# PDF of instantaneous w at 300 hPa in the tropics per HEALPix zoom (3-9), as in
# large_scale_vel.py, and the share of each w bin that lies inside deep
# convective systems (DCS) tracked by TOOCAN, for TOOCAN_RUNS (ICON = hsc0021,
# IFS, NICAM) and all 1460 six-hourly snapshots (TIMES_ALL).
#
# DCS share: every cell counts with its DCS cover fraction f, the fraction of its
# zoom-9 pixels inside any TOOCAN DCS at that hour (all systems in the cell, not
# only the largest). The DCS histogram sums f per w bin, so DCS share of a bin =
# DCS histogram / histogram. Zoom 9 is the TOOCAN grid, so f is 0 or 1 there.
# IFS: OLR (and so TOOCAN) is the mean over the hour before the snapshot.
#
# Needs the "hackathon3" env and compute nodes. One job per run (writes that
# run's counts to PART_DIR), then a final run without --run combines and plots:
#   for r in hsc0021 ifs_tco3999_rcbmf nicam_gl11; do
#     sbatch --partition=compute --account=bu1562 --nodes=1 --exclusive --time=02:00:00 \
#       --output=/work/mh0731/m301049/hackathon/logs/toocan_w_pdf_${r}_%j.log \
#       --wrap="/home/m/m301049/.conda/envs/hackathon3/bin/python scripts/hackathon/toocan_w_pdf.py --run $r"
#   done
# Run it as a script in a fresh process (see sum_over_blocks).
import os
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import Z_MASK, toocan_labels, toocan_mask
from src.hackathon import (COLORS, LAT_MAX, SIMS, TIMES_ALL, TOOCAN_RUNS, reset_after_fork,
                           sum_over_blocks, w_block)
from src.healpix_tools import block_mean, coarsen_all, lat_band
from src.plotting import PLOT_DIR, despine, savefig, zoom_label
from src.w_pdf import W_EDGES, binned_counts, tail_edges, tail_limits, zoom_counts

# %% compute the histograms (cached in HIST_FILE)
P_W = 300  # hPa
ZOOMS = range(0, Z_MASK + 1)
RHO_ZOOM = 7  # IFS: zoom of T and q for the density in omega -> w
HIST_FILE = f"/work/mh0731/m301049/hackathon/w{P_W}_tropics_toocan_hist.nc"
PART_DIR = HIST_FILE.removesuffix(".nc") + "_parts"
RECOMPUTE = False
N_WORKERS = 24  # processes per run; IFS: ~5 GB metadata + ~3 GB per block
MASKS = {z: lat_band(z, LAT_MAX) for z in ZOOMS}
RUN = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else None


def init_worker():
    reset_after_fork()
    toocan_labels.cache_clear()


def block_counts(task):
    """Counts and DCS-weighted counts (2, zoom, bin) of tropical w at P_W,
    summed over ``times`` (one time chunk of the run). ``task``: (name, times)."""
    name, times = task
    w = w_block(name, times, P_W, rho_zoom=RHO_ZOOM)
    out = 0
    for x, t in zip(w, times):
        fields = coarsen_all(x, SIMS[name]["zoom"])
        dcs = toocan_mask(name, t).astype("f8")
        frac = {z: block_mean(dcs, Z_MASK, z) for z in ZOOMS}
        out = out + np.stack([zoom_counts(fields, MASKS, len(ZOOMS)),
                              zoom_counts(fields, MASKS, len(ZOOMS), weights=frac)])
    return out


def run_counts(name):
    """(2, zoom, bin) of one run summed over TIMES_ALL (cached in PART_DIR)."""
    part = f"{PART_DIR}/{name}.npy"
    if os.path.exists(part):
        return np.load(part)
    counts = sum_over_blocks(name, TIMES_ALL, block_counts, N_WORKERS, init_worker)
    os.makedirs(PART_DIR, exist_ok=True)
    np.save(part, counts)
    return counts


if RUN is not None:  # batch job for one run
    if RECOMPUTE and os.path.exists(f"{PART_DIR}/{RUN}.npy"):
        os.remove(f"{PART_DIR}/{RUN}.npy")
    run_counts(RUN)
    sys.exit()

if RECOMPUTE or not os.path.exists(HIST_FILE):
    if RECOMPUTE:
        shutil.rmtree(PART_DIR, ignore_errors=True)
    counts = np.stack([run_counts(name) for name in TOOCAN_RUNS])
    hist = xr.Dataset(
        {"counts": (("simulation", "zoom", "bin"), counts[:, 0]),
         "dcs_counts": (("simulation", "zoom", "bin"), counts[:, 1],
                        {"long_name": "counts weighted by the TOOCAN DCS cover fraction"})},
        coords={"simulation": TOOCAN_RUNS, "zoom": list(ZOOMS),
                "bin_lower": ("bin", W_EDGES[:-1]), "bin_upper": ("bin", W_EDGES[1:])},
        attrs={"description": f"histograms of w (m s-1) at {P_W} hPa, |lat| <= {LAT_MAX}, "
                              "block means of the highest zoom; dcs_counts: each cell weighted "
                              f"by the fraction of its zoom-{Z_MASK} cells inside any TOOCAN DCS; "
                              f"IFS: density from T, q at zoom {RHO_ZOOM}",
               "times": f"{TIMES_ALL[0]} .. {TIMES_ALL[-1]} every 6 h ({len(TIMES_ALL)})"},
    )
    hist.to_netcdf(HIST_FILE)
    shutil.rmtree(PART_DIR)
hist = xr.open_dataset(HIST_FILE)

# %% plot: per zoom the PDF (top) and the DCS share of each w bin (bottom)
# Bins and tail cut as in large_scale_vel.py: ~N_BINS linear bins, one centred
# on 0; curves end where fewer than N_TAIL samples lie beyond. Dotted lines:
# the DCS share of all samples (the DCS area fraction of the tropics).
N_BINS = 40
N_TAIL = 10
ZOOMS_PLOT = range(3, Z_MASK + 1)

TITLE = (f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), {len(TIMES_ALL)} 6-hourly snapshots "
         f"{TIMES_ALL[0]:%Y-%m-%d} – {TIMES_ALL[-1]:%Y-%m-%d}; DCS: TOOCAN, cells weighted "
         f"by their DCS cover fraction; curves end where < {N_TAIL} samples lie beyond")


def draw_zoom(ax, ax_f, z, ylabels=True, total=True):
    """PDF (``ax``) and DCS share per w bin (``ax_f``) of all runs at zoom ``z``.
    ``total``: dotted lines at the DCS share of all samples.
    Returns the smallest plotted PDF value."""
    c_all, c_dcs = hist.counts.sel(zoom=z).values, hist.dcs_counts.sel(zoom=z).values
    edges = tail_edges(c_all, N_TAIL, N_BINS)
    x = 0.5 * (edges[1:] + edges[:-1])
    y_min = np.inf
    for name, ca, cd in zip(hist.simulation.values, c_all, c_dcs):
        n_all, n_dcs = binned_counts(ca, edges), binned_counts(cd, edges)
        lo, hi = tail_limits(ca, N_TAIL)
        cut = (x < lo) | (x > hi) | (n_all <= 0)
        frac = np.where(cut, np.nan, n_all / ca.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(cut, np.nan, n_dcs / n_all)
        y_min = min(y_min, np.nanmin(frac))
        ax.plot(x, frac, color=COLORS[name], lw=1.5, label=SIMS[name]["label"])
        ax_f.plot(x, share, color=COLORS[name], lw=1.5)
        if total:
            ax_f.axhline(cd.sum() / ca.sum(), color=COLORS[name], lw=0.8, ls=":")
    ax.set(title=zoom_label(z), xlim=(edges[0], edges[-1]), yscale="log")
    ax.tick_params(labelbottom=False)
    ax_f.set(ylim=(-0.03, 1.05), yticks=[0, 0.5, 1], xlabel=f"w at {P_W} hPa (m s$^{{-1}}$)")
    for a in (ax, ax_f):
        a.axvline(0, color="0.6", lw=0.5, zorder=0)
        despine(a)
    ax_f.xaxis.set_major_locator(plt.MaxNLocator(5))
    if ylabels:
        ax.set_ylabel("fraction of samples per bin")
        ax_f.set_ylabel("DCS share")
    return y_min


def legend_entries(ax):
    handles, labels = ax.get_legend_handles_labels()
    return (handles + [plt.Line2D([], [], color="0.3", lw=0.8, ls=":")],
            labels + ["DCS share of all samples"])


# %% plot: zooms 3-9, shared y-axis
fig = plt.figure(figsize=(15, 8.5), layout="constrained")
gs = fig.add_gridspec(4, 4, height_ratios=[3, 1.3, 3, 1.3])
y_min = np.inf
ax_pdf0 = None
for k, z in enumerate(ZOOMS_PLOT):
    row, col = 2 * (k // 4), k % 4
    ax = fig.add_subplot(gs[row, col], sharey=ax_pdf0)
    ax_f = fig.add_subplot(gs[row + 1, col], sharex=ax)
    ax_pdf0 = ax_pdf0 or ax
    y_min = min(y_min, draw_zoom(ax, ax_f, z, ylabels=col == 0))
    if col > 0:
        ax.tick_params(labelleft=False)
ax_pdf0.set_ylim(0.8 * y_min, None)
ax_leg = fig.add_subplot(gs[2:, 3])
ax_leg.axis("off")
ax_leg.legend(*legend_entries(ax_pdf0), loc="center", frameon=False)
fig.suptitle(TITLE)
savefig(fig, f"w{P_W}_pdf_tropics_toocan_share.png")

# %% plot: zooms 3 and 9 only, each y-axis ending at the end of its curves
fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), height_ratios=[3, 1.3], layout="constrained")
for col, z in enumerate((3, Z_MASK)):
    y_min = draw_zoom(axes[0, col], axes[1, col], z, ylabels=col == 0)
    axes[0, col].set_ylim(0.8 * y_min, None)
    axes[1, col].sharex(axes[0, col])
# zoom 3 (~800 km) block means are the mesoscale velocity w-bar
axes[1, 0].set_xlabel(f"$\\overline{{w}}$ at {P_W} hPa (m s$^{{-1}}$)")
axes[1, 1].set_xlabel(f"$w$ at {P_W} hPa (m s$^{{-1}}$)")
fig.legend(*legend_entries(axes[0, 0]), loc="outside lower center", ncols=4, frameon=False)
fig.suptitle(TITLE.replace("; DCS", ";\nDCS"), fontsize=10)
savefig(fig, f"w{P_W}_pdf_tropics_toocan_share_z3_z9.png")

# %% presentation: zoom 3 only, no titles, no DCS share of all samples
fig, (ax, ax_f) = plt.subplots(2, 1, figsize=(5.5, 5), height_ratios=[3, 1.3], sharex=True,
                               layout="constrained")
y_min = draw_zoom(ax, ax_f, 3, total=False)
ax.set(title="", ylim=(0.8 * y_min, None), ylabel="Fraction of samples")
ax_f.set(xlabel=f"$\\overline{{w}}_{{{P_W}}}$ / m s$^{{-1}}$")
ax.legend(frameon=False)
fig.savefig(f"{PLOT_DIR}/presentation_wivern_1/w{P_W}_pdf_tropics_toocan_share_z3.png", dpi=300,
            bbox_inches="tight")

# %%
