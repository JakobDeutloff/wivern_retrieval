# %% imports
# Where does the tropical isentropic upward mass flux at P_MF (300 hPa) come
# from, if not from the DCS tracked by TOOCAN? Each tropical (30S-30N) zoom-9
# cell of a snapshot falls into one category:
#   1. DCS:              inside a TOOCAN DCS at the snapshot hour
#   2. short-lived deep: Tb < 235 K, but not in a TOOCAN DCS (cold clouds that
#                        TOOCAN drops, e.g. because they do not live long enough)
#   3. shallow / cloudy: Tb >= 235 K and total hydrometeor water path > WP_MIN
#   4. cloud-free:       the rest
# and its isentropic flux (src.dcs.iso_flux, as in dcs_toocan_isoflux.py) is
# summed per category. Tb is from the hourly OLR TOOCAN tracked (so category 2 is
# consistent with the labels); the water path per run is described at
# WATER_PATH in src/hackathon.py (NICAM: only cloud liquid and ice, 3-hourly,
# mean of the steps 1.5 h before and after the snapshot).
#
# Same 70 snapshots (TIMES) as dcs_toocan_isoflux.py. Needs the "hackathon3" env
# and a compute node:
#     sbatch --partition=compute --account=bu1562 --nodes=1 --exclusive --time=02:00:00 \
#         --output=dcs_flux_categories.out --wrap="/home/m/m301049/.conda/envs/hackathon3/bin/python \
#         scripts/hackathon/dcs_flux_categories.py"
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import to_rgba

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import TB_MAX, Z_MASK, iso_flux, toocan_objects, toocan_tb, tropical_fields
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, TOOCAN_RUNS, water_path_snapshot
from src.healpix_tools import lat_band
from src.plotting import despine, savefig

P_MF = 300  # hPa
D_THETA = 1.0  # K, theta_e bin width
WP_MIN = 1e-3  # kg m-2, total hydrometeor water path of a cloudy cell
CATEGORIES = ["DCS", "short-lived deep", "shallow", "cloud-free"]
OUT_FILE = f"/work/mh0731/m301049/hackathon/isoflux{P_MF}_categories.nc"
RECOMPUTE = False
N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11


# %% isentropic flux, Eulerian upward flux and area per category (cached in OUT_FILE)
def snapshot(name, t):
    """Per category: isentropic and Eulerian upward mass flux (kg s-1) and number
    of tropical cells; also the number of cells without a valid water path."""
    labels, _, _ = toocan_objects(name, t)
    f, th, lab = tropical_fields(name, t, labels, P_MF)
    iso = iso_flux(f, th, D_THETA)
    tropics = lat_band(Z_MASK, LAT_MAX)
    tb = toocan_tb(name, t)[tropics]
    wp = water_path_snapshot(name, t, Z_MASK)[tropics]
    dcs = lab >= 0
    deep = ~dcs & (tb < TB_MAX)
    shallow = ~dcs & ~deep & (wp > WP_MIN)
    cat = np.select([dcs, deep, shallow], [0, 1, 2], 3)
    out = dict(flux_iso=np.bincount(cat, iso, 4), flux_up=np.bincount(cat, np.maximum(f, 0), 4),
               n_cells=np.bincount(cat, minlength=4), n_wp_nan=np.isnan(wp).sum())
    share = 100 * out["flux_iso"] / iso.sum()
    print(f"{SIMS[name]['label']} {t}: " + ", ".join(
        f"{c} {s:.0f} %" for c, s in zip(CATEGORIES, share)), flush=True)
    return out


if RECOMPUTE or not os.path.exists(OUT_FILE):
    tasks = [(name, t) for name in TOOCAN_RUNS for t in TIMES]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = list(pool.map(lambda a: snapshot(*a), tasks))
    shape = (len(TOOCAN_RUNS), len(TIMES))

    def stack(key):
        return np.array([r[key] for r in res]).reshape(shape + np.shape(res[0][key]))

    dims = ("simulation", "time", "category")
    out = xr.Dataset(
        {"flux_iso": (dims, stack("flux_iso"), {"units": "kg s-1", "long_name":
                      f"isentropic upward mass flux at {P_MF} hPa, tropics"}),
         "flux_up": (dims, stack("flux_up"), {"units": "kg s-1", "long_name":
                     f"Eulerian upward mass flux at {P_MF} hPa, tropics"}),
         "n_cells": (dims, stack("n_cells"), {"long_name": f"number of zoom-{Z_MASK} cells"}),
         "n_wp_nan": (dims[:2], stack("n_wp_nan"), {"long_name":
                      "number of tropical cells without a valid water path"})},
        coords={"simulation": TOOCAN_RUNS, "time": TIMES, "category": CATEGORIES},
        attrs={"tb_max": TB_MAX, "wp_min": WP_MIN, "d_theta": D_THETA, "zoom": Z_MASK,
               "lat_max": LAT_MAX})
    out.to_netcdf(OUT_FILE)
out = xr.open_dataset(OUT_FILE)

# %% summary: mean shares of flux and area per category
mean = out.mean("time")
for name in TOOCAN_RUNS:
    m = mean.sel(simulation=name)
    print(f"{SIMS[name]['label']}: isentropic flux {m.flux_iso.sum().item() / 1e9:.2f} 1e9 kg/s, "
          f"cells without water path {m.n_wp_nan.item():.0f}")
    for c in CATEGORIES:
        x = m.sel(category=c)
        print(f"  {c:17s} flux_iso {100 * x.flux_iso / m.flux_iso.sum():5.1f} %, "
              f"flux_up {100 * x.flux_up / m.flux_up.sum():5.1f} %, "
              f"area {100 * x.n_cells / m.n_cells.sum():5.1f} %")

# %% plot: tropical isentropic upward mass flux per run, stacked by category
# Like isomassflux300_toocan_total.png (DCS hatched), with the rest split into
# short-lived deep convection, shallow (cloudy) cells and cloud-free cells.
ALPHA = {"DCS": 0.35, "short-lived deep": 0.6, "shallow": 0.35, "cloud-free": 0.12}
HATCH = {"DCS": "///", "short-lived deep": "", "shallow": "..", "cloud-free": ""}
fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
for i, name in enumerate(TOOCAN_RUNS):
    flux = mean.flux_iso.sel(simulation=name).values / 1e9
    bottom = 0
    for c, x in zip(CATEGORIES, flux):
        ax.bar(i, x, 0.6, bottom=bottom, color=to_rgba(COLORS[name], ALPHA[c]),
               edgecolor=COLORS[name], hatch=HATCH[c], lw=1.0)
        ax.text(i, bottom + x / 2, f"{100 * x / flux.sum():.0f} %", ha="center", va="center",
                fontsize=8)
        bottom += x
for c in CATEGORIES[::-1]:
    ax.bar(0, 0, color=to_rgba("0.3", ALPHA[c]), edgecolor="0.3", hatch=HATCH[c], label=c)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
ax.set(xticks=range(len(TOOCAN_RUNS)), xticklabels=[SIMS[n]["label"] for n in TOOCAN_RUNS],
       ylabel=f"isentropic upward mass flux\nat {P_MF} hPa / 10$^9$ kg s$^{{-1}}$")
despine(ax)
ax.set_title(f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, mean of {len(TIMES)} snapshots, "
             f"θ$_e$ bins of {D_THETA:g} K\nDCS: TOOCAN; short-lived deep: T$_b$ < {TB_MAX:g} K "
             f"outside DCS;\nshallow: T$_b$ ≥ {TB_MAX:g} K, water path > {WP_MIN:g} kg m$^{{-2}}$",
             fontsize=8)
savefig(fig, f"isomassflux{P_MF}_toocan_categories.png")
