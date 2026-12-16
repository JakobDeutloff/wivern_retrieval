# %% imports
# Contribution of DCS tracked by TOOCAN, by their size, to the tropical
# (30S-30N) precipitation, zoom 9, for TOOCAN_RUNS (ICON = hsc0021, IFS,
# NICAM). Same snapshots, DCS and plot as dcs_toocan_isoflux.py, with the
# precipitation in place of the isentropic mass flux.
#
# Precipitation: mean rate over the hour ending at the snapshot hour (PRECIP in
# src/hackathon.py), block mean to zoom 9. A DCS gets the precipitation of its
# tropical cells at that hour; its size is its TOOCAN 235 K area at that hour.
# Snapshots are independent (no accumulation over the DCS lifetime).
#
# Needs the "hackathon3" env (zarr 3 for hsc0021 and the TOOCAN labels).
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import Z_MASK, size_bins, toocan_objects
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, TOOCAN_RUNS, precip_snapshot
from src.healpix_tools import cell_area, lat_band, per_object
from src.plotting import despine, plot_size_contribution, savefig

OBJ_FILE = "/work/mh0731/m301049/hackathon/toocan_precip_objects.nc"
RECOMPUTE = False
N_WORKERS = 8  # snapshots in parallel (I/O bound; IFS reads zoom 11)
N_SIZE_BINS = 100  # 1 % wide percentile bins
TROPICS = lat_band(Z_MASK, LAT_MAX)
CELL_M2 = cell_area(Z_MASK) * 1e6


# %% TOOCAN objects and their precipitation per snapshot (cached in OBJ_FILE)
def snapshot(name, t):
    """Per-object TOOCAN id, area (km2) and precipitation (kg s-1) over its
    tropical cells; the tropical total precipitation (kg s-1)."""
    labels, area, ids = toocan_objects(name, t)
    pr = precip_snapshot(name, t, Z_MASK) * CELL_M2  # kg s-1 per cell
    lab = np.where(TROPICS, labels, -1)
    keep = per_object(lab, area.size) > 0  # >= 1 tropical cell
    print(f"{SIMS[name]['label']} {t}: {keep.sum()} DCS", flush=True)
    return dict(area=area[keep], precip=per_object(lab, area.size, pr)[keep],
                toocan_id=ids[keep], total_precip=pr[TROPICS].sum())


if RECOMPUTE or not os.path.exists(OBJ_FILE):
    tasks = [(name, t) for name in TOOCAN_RUNS for t in TIMES]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = list(pool.map(lambda a: snapshot(*a), tasks))

    def per_obj(key):
        return np.concatenate([r[key] for r in res])

    objs = xr.Dataset(
        {"area": ("object", per_obj("area"), {"units": "km2",
                  "long_name": "TOOCAN 235 K cold-cloud area at the snapshot hour"}),
         "precip": ("object", per_obj("precip"), {"units": "kg s-1",
                    "long_name": "precipitation over the tropical cells, mean over the hour "
                                 "ending at the snapshot"}),
         "toocan_id": ("object", per_obj("toocan_id"), {"long_name": "TOOCAN INT_DCSnumber"}),
         "time_index": ("object", np.concatenate(
             [np.full(r["area"].size, TIMES.get_loc(t)) for (_, t), r in zip(tasks, res)])),
         "simulation_index": ("object", np.concatenate(
             [np.full(r["area"].size, TOOCAN_RUNS.index(n)) for (n, _), r in zip(tasks, res)])),
         "total_precip": (("simulation", "time"),
                          np.array([r["total_precip"] for r in res]).reshape(len(TOOCAN_RUNS), -1),
                          {"units": "kg s-1", "long_name": "tropical precipitation"})},
        coords={"simulation": TOOCAN_RUNS, "time": TIMES},
        attrs={"description": f"DCS tracked by TOOCAN (zoom {Z_MASK}) with >= 1 cell within "
                              f"|lat| <= {LAT_MAX} at the snapshot hour, all sizes"},
    )
    objs.to_netcdf(OBJ_FILE)
objs = xr.open_dataset(OBJ_FILE)

# %% size bins with equal numbers of objects and their contributions
rng = np.random.default_rng(0)
contrib = {}  # run -> dict(frac, area)
for i, name in enumerate(TOOCAN_RUNS):
    sel = objs.simulation_index.values == i
    area, precip = objs.area.values[sel], objs.precip.values[sel]
    total = objs.total_precip.sel(simulation=name).sum().item()
    frac = np.array([precip[g].sum() for g in size_bins(area, N_SIZE_BINS, rng)]) / total
    contrib[name] = dict(frac=frac, area=area)
    mm_day = total / objs.sizes["time"] / (TROPICS.sum() * CELL_M2) * 86400
    print(f"{SIMS[name]['label']}: tropical precipitation {mm_day:.2f} mm/day; TOOCAN DCS share "
          f"{100 * frac.sum():.1f} %; {sel.sum()} DCS")

# %% plot: cumulative contribution of the size bins over size percentile
plot_size_contribution(
    contrib, {n: SIMS[n]["label"] for n in TOOCAN_RUNS}, COLORS,
    ylabel="cumulative fraction of\ntropical precipitation",
    title=f"Precipitation (mean over the hour ending at the snapshot), tropics ({LAT_MAX}°S–"
          f"{LAT_MAX}°N), zoom {Z_MASK}, {len(TIMES)} snapshots\nDCS tracked by TOOCAN, 235 K "
          f"area at the snapshot hour (all sizes), cumulative over {100 / N_SIZE_BINS:g} % size "
          "bins (smallest first)",
    fname="precip_toocan_size.png")

# %% plot: precipitation of a DCS as a function of its size
# As the isentropic flux vs size in dcs_toocan_isoflux.py. Log area bins (area
# at the snapshot hour); left: mean precipitation per DCS, right: precipitation
# per unit DCS area (sum of precipitation / sum of area in the bin). Bins with
# fewer than N_MIN_BIN DCS are left out.
N_MIN_BIN = 10
size_edges = np.logspace(2, 6.2, 22)  # 5 bins per decade
size_mid = np.sqrt(size_edges[1:] * size_edges[:-1])
fig, (ax_p, ax_d) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for i, name in enumerate(TOOCAN_RUNS):
    sel = objs.simulation_index.values == i
    area, precip = objs.area.values[sel], objs.precip.values[sel]
    n = np.histogram(area, size_edges)[0]
    p_sum = np.histogram(area, size_edges, weights=precip)[0]
    a_sum = np.histogram(area, size_edges, weights=area)[0]
    ok = n >= N_MIN_BIN
    kw = dict(color=COLORS[name], lw=1.5, marker="o", ms=3, label=SIMS[name]["label"])
    ax_p.plot(size_mid[ok], p_sum[ok] / n[ok], **kw)
    mean = p_sum.sum() / (a_sum.sum() * 1e6) * 3600  # area-weighted mean over all bins
    # kg m-2 s-1 -> mm h-1; the legend of this panel lists the means only
    ax_d.plot(size_mid[ok], p_sum[ok] / (a_sum[ok] * 1e6) * 3600, **{**kw, "label": None})
    ax_d.axhline(mean, color=COLORS[name], lw=1, ls="--",
                 label=f"{SIMS[name]['label']} mean: {mean:.2f} mm h$^{{-1}}$")
    print(f"{SIMS[name]['label']}: area-weighted mean per DCS area {mean:.4g}")
ax_p.set(xscale="log", yscale="log", xlabel="DCS area at the snapshot hour / km²",
         ylabel="mean precipitation per DCS / kg s$^{-1}$", title="Per DCS")
ax_d.set(xscale="log", ylim=(0, None), xlabel="DCS area at the snapshot hour / km²",
         ylabel="precipitation per DCS area / mm h$^{-1}$", title="Per unit DCS area")
for ax in (ax_p, ax_d):
    ax.legend(frameon=False)
    despine(ax)
fig.suptitle(f"Precipitation (mean over the hour ending at the snapshot) of the DCS tracked by "
             f"TOOCAN, tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, {len(TIMES)} snapshots;"
             f"\n5 log bins per decade, bins with ≥ {N_MIN_BIN} DCS", fontsize=9)
savefig(fig, "precip_toocan_vs_size.png")

# %%
