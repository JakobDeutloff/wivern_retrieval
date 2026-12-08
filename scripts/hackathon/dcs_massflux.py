# %% imports
# Contribution of DCS of different size to the upward mass flux at P_MF (300 hPa)
# in the tropics (30S-30N), zoom 9, for ICON, IFS (uncoupled) and NICAM.
# DCS objects (Tb < 235 K, >= 625 km2, zoom 9): src/dcs.py.
#
# Per snapshot (same 70 times as dcs_vel.py), for every zoom-9 cell i:
#   <rho w>_i  block mean of rho w from the highest zoom (rho from the model's
#              own T and q), <w>_i block mean of w
#   upward mass flux      M_i = max(<rho w>_i, 0) * A          (kg s-1)
#   convective mass flux  C_i = M_i where <w>_i > W_CONV, else 0
#   totals: sums over tropical cells; per object: area (km2, whole object, also
#   beyond 30 deg) and the sums of M_i and C_i over its tropical cells. Only
#   objects with >= 1 tropical cell are kept.
# Size bins: per model N_SIZE_BINS bins with equal numbers of objects (all
# snapshots), ranked by area, ties in random order.
# Contribution of a bin = sum over snapshots of its flux / sum of the total
# (grand totals); 1 - sum of the bins is the flux outside DCS.
#
# Needs the "hackathon" env and a compute node (N_WORKERS snapshots in parallel).
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import CELL_AREA, MIN_AREA, TB_MAX, Z_MASK, dcs_objects, size_bins
from src.hackathon import COLORS, DCS_RUNS, LAT_MAX, SIMS, TIMES, w_snapshot
from src.healpix_tools import coarsen, lat_band, per_object
from src.plotting import plot_size_contribution

P_MF = 300  # hPa
W_CONV = 1.0  # m s-1, convective mass flux: <w> at zoom 9 above this
OBJ_FILE = f"/work/mh0731/m301049/hackathon/dcs{TB_MAX:.0f}K_massflux{P_MF}_objects.nc"
RECOMPUTE = False
N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11
N_SIZE_BINS = 100  # 1 % wide percentile bins
TROPICS = lat_band(Z_MASK, LAT_MAX)


# %% objects and mass fluxes per snapshot (cached in OBJ_FILE)
def snapshot(name, t):
    """Per-object area (km2), upward and convective mass flux (kg s-1) and area
    within the tropics (km2), and the tropical totals of both fluxes, for one
    run and time."""
    labels, area = dcs_objects(name, t)
    labels = np.where(TROPICS, labels, -1)
    w, rho = w_snapshot(name, t, P_MF, with_rho=True)
    zmax = SIMS[name]["zoom"]
    rhow = np.nan_to_num(coarsen(rho * w, zmax, Z_MASK))
    w9 = np.nan_to_num(coarsen(w, zmax, Z_MASK))
    up = np.where(TROPICS, np.maximum(rhow, 0), 0) * CELL_AREA * 1e6
    conv = np.where(w9 > W_CONV, up, 0)
    n_trop = per_object(labels, area.size)
    keep = n_trop > 0
    print(f"{SIMS[name]['label']} {t}: {keep.sum()} objects", flush=True)
    return dict(area=area[keep], flux=per_object(labels, area.size, up)[keep],
                flux_conv=per_object(labels, area.size, conv)[keep],
                area_tropics=n_trop[keep] * CELL_AREA,
                total_flux=up.sum(), total_flux_conv=conv.sum())


if RECOMPUTE or not os.path.exists(OBJ_FILE):
    tasks = [(name, t) for name in DCS_RUNS for t in TIMES]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = list(pool.map(lambda a: snapshot(*a), tasks))

    def per_obj(key):
        return np.concatenate([r[key] for r in res])

    def per_snap(key):
        return np.array([r[key] for r in res]).reshape(len(DCS_RUNS), len(TIMES))

    objs = xr.Dataset(
        {"area": ("object", per_obj("area"), {"units": "km2"}),
         "flux": ("object", per_obj("flux"), {"units": "kg s-1",
                  "long_name": f"upward mass flux at {P_MF} hPa over the tropical cells"}),
         "flux_conv": ("object", per_obj("flux_conv"), {"units": "kg s-1",
                       "long_name": f"convective (w > {W_CONV} m s-1) mass flux at {P_MF} hPa "
                                    "over the tropical cells"}),
         "area_tropics": ("object", per_obj("area_tropics"),
                          {"units": "km2", "long_name": f"area within |lat| <= {LAT_MAX}"}),
         "simulation_index": ("object", np.concatenate(
             [np.full(r["area"].size, DCS_RUNS.index(n)) for (n, _), r in zip(tasks, res)])),
         "time_index": ("object", np.concatenate(
             [np.full(r["area"].size, list(TIMES).index(t)) for (_, t), r in zip(tasks, res)])),
         "total_flux": (("simulation", "time"), per_snap("total_flux"),
                        {"units": "kg s-1", "long_name": f"tropical upward mass flux at {P_MF} hPa"}),
         "total_flux_conv": (("simulation", "time"), per_snap("total_flux_conv"),
                             {"units": "kg s-1",
                              "long_name": f"tropical convective mass flux at {P_MF} hPa"})},
        coords={"simulation": DCS_RUNS, "time": TIMES},
        attrs={"description": f"DCS objects (Tb < {TB_MAX} K, >= {MIN_AREA} km2, zoom {Z_MASK}) "
                              f"with >= 1 cell within |lat| <= {LAT_MAX}; fluxes at zoom {Z_MASK}"},
    )
    os.makedirs(os.path.dirname(OBJ_FILE), exist_ok=True)
    objs.to_netcdf(OBJ_FILE)
objs = xr.open_dataset(OBJ_FILE)

# %% size bins with equal numbers of objects and their contributions
rng = np.random.default_rng(0)
contrib = {"flux": {}, "flux_conv": {}}  # kind -> run -> dict(frac, area)
tropics_area = TROPICS.sum() * CELL_AREA * len(TIMES)  # km2, all snapshots
for i, name in enumerate(DCS_RUNS):
    sel = objs.simulation_index.values == i
    area = objs.area.values[sel]
    groups = size_bins(area, N_SIZE_BINS, rng)
    outside = 1 - objs.area_tropics.values[sel].sum() / tropics_area
    print(f"{SIMS[name]['label']}: {area.size} objects, "
          f"{100 * outside:.1f} % of the tropical area outside DCS")
    for kind in contrib:
        flux = objs[kind].values[sel]
        total = objs[f"total_{kind}"].sel(simulation=name).sum().item()
        frac = np.array([flux[g].sum() for g in groups]) / total
        contrib[kind][name] = dict(frac=frac, area=area)
        print(f"  {kind}: mean total {total / len(TIMES):.3g} kg/s, "
              f"outside DCS {100 * (1 - frac.sum()):.1f} %")

# %% plots: cumulative contribution of the size bins over size percentile
KIND_LABEL = {"flux": "upward mass flux",
              "flux_conv": f"convective mass flux (w > {W_CONV:g} m s$^{{-1}}$)"}
KIND_FILE = {"flux": "massflux", "flux_conv": "convmassflux"}


def plot(kind):
    plot_size_contribution(
        contrib[kind], {n: SIMS[n]["label"] for n in DCS_RUNS}, COLORS,
        ylabel=f"cumulative fraction of tropical\n{KIND_LABEL[kind]}",
        title=f"{KIND_LABEL[kind].capitalize()} at {P_MF} hPa, tropics ({LAT_MAX}°S–{LAT_MAX}°N), "
              f"zoom {Z_MASK}, {len(TIMES)} snapshots\nDCS: Tb < {TB_MAX:.0f} K, "
              f"≥ {MIN_AREA:.0f} km², cumulative over {100 / N_SIZE_BINS:g} % size bins "
              "(smallest first)",
        fname=f"{KIND_FILE[kind]}{P_MF}_dcs{TB_MAX:.0f}K_size.png")


plot("flux")

# %%
plot("flux_conv")

# %%
