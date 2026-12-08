# %% imports
# PDF of instantaneous w at 500 hPa inside deep convective systems (DCS), per
# HEALPix zoom level, for ICON, IFS (uncoupled) and NICAM from the global
# hackathon. Same times and bins as large_scale_vel.py; only cells inside DCS
# are counted. Data access and the DCS objects at zoom 9 (Tb < 235 K, >= 625
# km2) are in dcs_common.py.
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

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval/scripts/hackathon")
from dcs_common import (COLORS, EARTH_RADIUS, LAT_MAX, MIN_AREA, P_W, SIMS, TB_MAX,
                        TIMES, Z_MASK, block_mean, coarsen_all, dcs_mask, tropics_mask,
                        w_snapshot)

# %% settings (bins as in large_scale_vel.py)
ZOOMS = range(0, 12)
W_MIN, W_MAX, N_LOG = 1e-5, 100, 1400
_pos = np.logspace(np.log10(W_MIN), np.log10(W_MAX), N_LOG + 1)
EDGES = np.concatenate([-_pos[::-1], _pos])
MIN_FRAC = 0.5  # zoom < Z_MASK: minimum DCS fraction of a coarse cell

HIST_FILE = f"/work/mh0731/m301049/hackathon/w500_tropics_dcs{TB_MAX:.0f}K_hist.nc"
RECOMPUTE = False


# %% DCS mask and histograms (cached in HIST_FILE)
def masks_all(mask, zmax):
    """DCS mask at every zoom 0 .. zmax from the mask at Z_MASK."""
    out = {}
    for z in range(zmax + 1):
        if z >= Z_MASK:
            out[z] = np.repeat(mask, 4 ** (z - Z_MASK))
        else:
            out[z] = block_mean(mask.astype("f8"), Z_MASK, z) >= MIN_FRAC
    return out


def snapshot_hist(name, t):
    """Counts (zoom, bin) of tropical DCS w, and DCS / all tropical cells (zoom),
    for one run and time. Zooms above the run's highest zoom are NaN."""
    zmax = SIMS[name]["zoom"]
    counts = np.full((len(ZOOMS), len(EDGES) - 1), np.nan)
    counts[: zmax + 1] = 0
    n_dcs, n_all = np.zeros(len(ZOOMS)), np.zeros(len(ZOOMS))
    dcs = masks_all(dcs_mask(name, t), zmax)
    fields = coarsen_all(w_snapshot(name, t, P_W), zmax)
    for z, w in fields.items():
        sel = TROPICS[z] & dcs[z]
        n_dcs[z], n_all[z] = sel.sum(), TROPICS[z].sum()
        x = w[sel]
        counts[z] = np.histogram(np.clip(x[np.isfinite(x)], -W_MAX, W_MAX), EDGES)[0]
    print(f"{SIMS[name]['label']} {t}", flush=True)
    return counts, n_dcs, n_all


def histograms(name, pool):
    """Counts (zoom, bin) summed over TIMES and the DCS area fraction (zoom)."""
    parts = list(pool.map(lambda t: snapshot_hist(name, t), TIMES))
    counts = sum(p[0] for p in parts)
    n_dcs, n_all = sum(p[1] for p in parts), sum(p[2] for p in parts)
    with np.errstate(invalid="ignore"):
        return counts, np.where(n_all > 0, n_dcs / n_all, np.nan)


N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11
if RECOMPUTE or not os.path.exists(HIST_FILE):
    TROPICS = {z: tropics_mask(z) for z in ZOOMS}
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = {name: histograms(name, pool) for name in SIMS}
    hist = xr.Dataset(
        {"counts": (("simulation", "zoom", "bin"), np.stack([res[n][0] for n in SIMS])),
         "dcs_fraction": (("simulation", "zoom"), np.stack([res[n][1] for n in SIMS]),
                          {"long_name": "fraction of tropical cells inside DCS"})},
        coords={"simulation": list(SIMS), "zoom": list(ZOOMS),
                "bin_lower": ("bin", EDGES[:-1]), "bin_upper": ("bin", EDGES[1:])},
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
PLOT_DIR = "/home/m/m301049/wivern_retrieval/plots"
N_BINS = 40
ZOOMS_PLOT = range(3, 12)
Q_LO, Q_HI = 1e-5, 1 - 1e-5

fine_edges = np.append(hist.bin_lower.values, hist.bin_upper.values[-1])


def cdf_at_edges(c):
    return np.concatenate([[0], np.cumsum(c)]) / c.sum()


def quantile(c, q):
    return np.interp(q, cdf_at_edges(c), fine_edges)


def binned(c, edges):
    frac = np.diff(np.interp(edges, fine_edges, cdf_at_edges(c)))
    frac[frac <= 0] = np.nan
    return 0.5 * (edges[1:] + edges[:-1]), frac


def zoom_label(z):
    return f"zoom {z} (~{hp.nside2resol(hp.order2nside(z)) * EARTH_RADIUS / 1e3:.3g} km)"


fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharey=True, layout="constrained")
y_min = np.inf
for ax, z in zip(axes.flat, ZOOMS_PLOT):
    cz = hist.counts.sel(zoom=z).dropna("simulation", how="all")
    lo = min(quantile(c, Q_LO) for c in cz.values)
    hi = max(quantile(c, Q_HI) for c in cz.values)
    edges = np.linspace(lo, hi, N_BINS + 1)
    for name, c in zip(cz.simulation.values, cz.values):
        x, frac = binned(c, edges)
        y_min = min(y_min, np.nanmin(frac))
        f9 = 100 * hist.dcs_fraction.sel(simulation=name, zoom=Z_MASK).item()
        ax.plot(x, frac, color=COLORS[name], lw=1.5,
                label=f"{SIMS[name]['label']} (DCS: {f9:.1f} % of tropical area)")
    ax.axvline(0, color="0.6", lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set(title=zoom_label(z), xlim=(lo, hi))
axes.flat[0].set(yscale="log", ylim=(0.8 * y_min, None))
for ax in axes[-1]:
    ax.set_xlabel(f"w at {P_W} hPa (m s$^{{-1}}$)")
for ax in axes[:, 0]:
    ax.set_ylabel("fraction of DCS samples per bin")
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=len(SIMS), frameon=False)
fig.suptitle(f"Inside DCS (Tb < {TB_MAX:.0f} K, ≥ {MIN_AREA:.0f} km²), tropics "
             f"({LAT_MAX}°S–{LAT_MAX}°N), {len(TIMES)} snapshots; {N_BINS} bins covering "
             f"the {100 * Q_LO:.6g} – {100 * Q_HI:.6g} % quantiles")
fig.savefig(f"{PLOT_DIR}/w500_pdf_tropics_dcs{TB_MAX:.0f}K_zooms_q0.001.png",
            dpi=150, bbox_inches="tight")
plt.show()

# %%
