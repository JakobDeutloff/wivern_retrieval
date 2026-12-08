# %% imports
# PDF of instantaneous w at 500 hPa inside deep convective systems (DCS), per
# HEALPix zoom level, for ICON, IFS (uncoupled) and NICAM from the global
# hackathon. Same times and bins as large_scale_vel.py; only cells inside DCS
# are counted. DCS objects at zoom 9 (Tb < 235 K, >= 625 km2): src/dcs.py.
#
# Mask at other zooms: zoom > 9: each child inherits the mask of its zoom-9
# parent; zoom < 9: a cell is DCS if >= 50 % of its zoom-9 cells are DCS.
# w is the block mean of the highest zoom over all children, as before; the
# mask only selects which cells enter the histogram.
#
# Needs the "hackathon" env and a compute node (N_WORKERS snapshots in parallel).
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import MIN_AREA, TB_MAX, Z_MASK, dcs_mask
from src.hackathon import COLORS, DCS_RUNS, LAT_MAX, SIMS, TIMES, w_snapshot
from src.healpix_tools import coarsen_all, lat_band, masks_all
from src.plotting import despine, savefig, zoom_label
from src.w_pdf import W_EDGES, binned, plot_edges, zoom_counts

# %% settings
P_W = 500  # hPa
ZOOMS = range(0, 12)
MIN_FRAC = 0.5  # zoom < Z_MASK: minimum DCS fraction of a coarse cell
HIST_FILE = f"/work/mh0731/m301049/hackathon/w500_tropics_dcs{TB_MAX:.0f}K_hist.nc"
RECOMPUTE = False
N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11


# %% DCS mask and histograms (cached in HIST_FILE)
def snapshot_hist(name, t):
    """Counts (zoom, bin) of tropical DCS w, and the numbers of DCS and of all
    tropical cells (zoom), for one run and time. Zooms above the run's highest
    zoom are NaN."""
    zmax = SIMS[name]["zoom"]
    dcs = masks_all(dcs_mask(name, t), Z_MASK, zmax, MIN_FRAC)
    sel = {z: lat_band(z, LAT_MAX) & dcs[z] for z in dcs}
    counts = zoom_counts(coarsen_all(w_snapshot(name, t, P_W), zmax), sel, len(ZOOMS))
    n_dcs, n_all = np.zeros(len(ZOOMS)), np.zeros(len(ZOOMS))
    for z in sel:
        n_dcs[z], n_all[z] = sel[z].sum(), lat_band(z, LAT_MAX).sum()
    print(f"{SIMS[name]['label']} {t}", flush=True)
    return counts, n_dcs, n_all


def histograms(name, pool):
    """Counts (zoom, bin) summed over TIMES and the DCS area fraction (zoom)."""
    parts = list(pool.map(lambda t: snapshot_hist(name, t), TIMES))
    counts = sum(p[0] for p in parts)
    n_dcs, n_all = sum(p[1] for p in parts), sum(p[2] for p in parts)
    with np.errstate(invalid="ignore"):
        return counts, np.where(n_all > 0, n_dcs / n_all, np.nan)


if RECOMPUTE or not os.path.exists(HIST_FILE):
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = {name: histograms(name, pool) for name in DCS_RUNS}
    hist = xr.Dataset(
        {"counts": (("simulation", "zoom", "bin"), np.stack([res[n][0] for n in DCS_RUNS])),
         "dcs_fraction": (("simulation", "zoom"), np.stack([res[n][1] for n in DCS_RUNS]),
                          {"long_name": "fraction of tropical cells inside DCS"})},
        coords={"simulation": DCS_RUNS, "zoom": list(ZOOMS),
                "bin_lower": ("bin", W_EDGES[:-1]), "bin_upper": ("bin", W_EDGES[1:])},
        attrs={"description": f"histograms of w (m s-1) at {P_W} hPa, |lat| <= {LAT_MAX}, "
                              f"inside DCS: Tb < {TB_MAX} K objects >= {MIN_AREA} km2 at "
                              f"zoom {Z_MASK}; coarser zooms: DCS fraction >= {MIN_FRAC}",
               "times": " ".join(str(t) for t in TIMES)},
    )
    os.makedirs(os.path.dirname(HIST_FILE), exist_ok=True)
    hist.to_netcdf(HIST_FILE)
hist = xr.open_dataset(HIST_FILE)
print(hist.dcs_fraction.to_pandas().T.round(4))

# %% plot: one panel per zoom, all runs, 0.001 - 99.999 % quantiles
# Same style as large_scale_vel.py: N_BINS linear bins per zoom between the
# smallest q_lo and largest q_hi quantile of the runs at that zoom, y = fraction
# of the DCS samples of a run per bin, empty bins are gaps.
N_BINS = 40
ZOOMS_PLOT = range(3, 12)
Q_LO, Q_HI = 1e-5, 1 - 1e-5

fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharey=True, layout="constrained")
y_min = np.inf
for ax, z in zip(axes.flat, ZOOMS_PLOT):
    cz = hist.counts.sel(zoom=z).dropna("simulation", how="all")
    edges = plot_edges(cz.values, Q_LO, Q_HI, N_BINS)
    for name, c in zip(cz.simulation.values, cz.values):
        x, frac = binned(c, edges)
        y_min = min(y_min, np.nanmin(frac))
        f9 = 100 * hist.dcs_fraction.sel(simulation=name, zoom=Z_MASK).item()
        ax.plot(x, frac, color=COLORS[name], lw=1.5,
                label=f"{SIMS[name]['label']} (DCS: {f9:.1f} % of tropical area)")
    ax.axvline(0, color="0.6", lw=0.5, zorder=0)
    despine(ax)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set(title=zoom_label(z), xlim=(edges[0], edges[-1]))
axes.flat[0].set(yscale="log", ylim=(0.8 * y_min, None))
for ax in axes[-1]:
    ax.set_xlabel(f"w at {P_W} hPa (m s$^{{-1}}$)")
for ax in axes[:, 0]:
    ax.set_ylabel("fraction of DCS samples per bin")
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=len(DCS_RUNS), frameon=False)
fig.suptitle(f"Inside DCS (Tb < {TB_MAX:.0f} K, ≥ {MIN_AREA:.0f} km²), tropics "
             f"({LAT_MAX}°S–{LAT_MAX}°N), {len(TIMES)} snapshots; {N_BINS} bins covering "
             f"the {100 * Q_LO:.6g} – {100 * Q_HI:.6g} % quantiles")
savefig(fig, f"w500_pdf_tropics_dcs{TB_MAX:.0f}K_zooms_q0.001.png")

# %%
