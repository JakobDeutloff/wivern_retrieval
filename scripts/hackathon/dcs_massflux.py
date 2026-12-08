# %% imports
# Contribution of DCS of different size to the upward mass flux at P_MF (300 hPa)
# in the tropics (30S-30N), zoom 9, for ICON, IFS (uncoupled) and NICAM.
# DCS objects (Tb < 235 K, >= 625 km2, zoom 9) and data access: dcs_common.py.
#
# Per snapshot (same 70 times as dcs_vel.py), for every zoom-9 cell i:
#   <rho w>_i  block mean of rho w from the highest zoom (rho from the model's
#              own T and q), <w>_i block mean of w
#   upward mass flux      M_i = max(<rho w>_i, 0) * A          (kg s-1)
#   convective mass flux  C_i = M_i where <w>_i > W_CONV, else 0
#   totals: sums over tropical cells; per object: area (km2, whole object, also
#   beyond 30 deg) and the sums of M_i and C_i over its tropical cells. Only
#   objects with >= 1 tropical cell are kept.
# Size bins: per model 10 bins with equal numbers of objects (all snapshots),
# from a ranking of the object areas. Areas are multiples of the cell area
# (~162 km2), so ties at a bin edge are split by a random order.
# Contribution of a bin = sum over snapshots of its flux / sum of the total
# (grand totals); residual = 1 - sum of the bins (flux outside DCS).
#
# Needs the "hackathon" env and a compute node (N_WORKERS snapshots in parallel).
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval/scripts/hackathon")
from dcs_common import (CELL_AREA, COLORS, LAT_MAX, MIN_AREA, SIMS, TB_MAX, TIMES, Z_MASK,
                        coarsen_all, dcs_objects, tropics_mask, w_snapshot)

P_MF = 300  # hPa
W_CONV = 1.0  # m s-1, convective mass flux: <w> at zoom 9 above this
OBJ_FILE = f"/work/mh0731/m301049/hackathon/dcs{TB_MAX:.0f}K_massflux{P_MF}_objects.nc"
RECOMPUTE = False
N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11
N_SIZE_BINS = 100  # 1 % wide percentile bins
PLOT_DIR = "/home/m/m301049/wivern_retrieval/plots"

# %% objects and mass fluxes per snapshot (cached in OBJ_FILE)
TROPICS = tropics_mask(Z_MASK)


def snapshot(name, t):
    """Per-object area (km2), upward and convective mass flux (kg s-1) in the
    tropics, the tropical totals of both, and the per-object area within the
    tropics (km2), for one run and time."""
    labels, area = dcs_objects(name, t)
    w, rho = w_snapshot(name, t, P_MF, with_rho=True)
    zmax = SIMS[name]["zoom"]
    rhow = np.nan_to_num(coarsen_all(rho * w, zmax)[Z_MASK])
    w9 = np.nan_to_num(coarsen_all(w, zmax)[Z_MASK])
    up = np.where(TROPICS, np.maximum(rhow, 0), 0) * CELL_AREA * 1e6
    conv = np.where(w9 > W_CONV, up, 0)
    in_dcs = TROPICS & (labels >= 0)
    lab = labels[in_dcs]
    n_trop = np.bincount(lab, minlength=area.size)
    keep = n_trop > 0
    flux = np.bincount(lab, weights=up[in_dcs], minlength=area.size)
    flux_conv = np.bincount(lab, weights=conv[in_dcs], minlength=area.size)
    print(f"{SIMS[name]['label']} {t}: {keep.sum()} objects", flush=True)
    return area[keep], flux[keep], flux_conv[keep], up.sum(), conv.sum(), \
        n_trop[keep] * CELL_AREA


if RECOMPUTE or not os.path.exists(OBJ_FILE):
    tasks = [(name, t) for name in SIMS for t in TIMES]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = list(pool.map(lambda a: snapshot(*a), tasks))
    sim_i = np.concatenate([np.full(r[0].size, list(SIMS).index(n)) for (n, _), r in zip(tasks, res)])
    time_i = np.concatenate([np.full(r[0].size, list(TIMES).index(t)) for (_, t), r in zip(tasks, res)])
    shape = (len(SIMS), len(TIMES))
    objs = xr.Dataset(
        {"area": ("object", np.concatenate([r[0] for r in res]), {"units": "km2"}),
         "flux": ("object", np.concatenate([r[1] for r in res]), {"units": "kg s-1",
                  "long_name": f"upward mass flux at {P_MF} hPa over the tropical cells"}),
         "flux_conv": ("object", np.concatenate([r[2] for r in res]), {"units": "kg s-1",
                       "long_name": f"convective (w > {W_CONV} m s-1) mass flux at {P_MF} hPa "
                                    "over the tropical cells"}),
         "area_tropics": ("object", np.concatenate([r[5] for r in res]),
                          {"units": "km2", "long_name": f"area within |lat| <= {LAT_MAX}"}),
         "simulation_index": ("object", sim_i), "time_index": ("object", time_i),
         "total_flux": (("simulation", "time"), np.array([r[3] for r in res]).reshape(shape),
                        {"units": "kg s-1", "long_name": f"tropical upward mass flux at {P_MF} hPa"}),
         "total_flux_conv": (("simulation", "time"), np.array([r[4] for r in res]).reshape(shape),
                             {"units": "kg s-1",
                              "long_name": f"tropical convective mass flux at {P_MF} hPa"})},
        coords={"simulation": list(SIMS), "time": TIMES},
        attrs={"description": f"DCS objects (Tb < {TB_MAX} K, >= {MIN_AREA} km2, zoom {Z_MASK}) "
                              f"with >= 1 cell within |lat| <= {LAT_MAX}; fluxes at zoom {Z_MASK}"},
    )
    os.makedirs(os.path.dirname(OBJ_FILE), exist_ok=True)
    objs.to_netcdf(OBJ_FILE)
objs = xr.open_dataset(OBJ_FILE)

# %% size bins with equal numbers of objects and their contributions
rng = np.random.default_rng(0)
contrib = {}  # (name, kind) -> dict(frac, residual, area, n); kind: "flux" / "flux_conv"
# fraction of the tropical area (all snapshots) outside DCS
TROPICS_AREA = TROPICS.sum() * CELL_AREA * len(TIMES)  # km2
area_outside = {name: 1 - objs.area_tropics.values[objs.simulation_index.values == i].sum()
                / TROPICS_AREA for i, name in enumerate(SIMS)}
for i, name in enumerate(SIMS):
    sel = objs.simulation_index.values == i
    area = objs.area.values[sel]
    order = np.lexsort((rng.random(area.size), area))  # by area, ties random
    groups = np.array_split(order, N_SIZE_BINS)
    print(f"{SIMS[name]['label']}: {area.size} objects, "
          f"{100 * area_outside[name]:.1f} % of the tropical area outside DCS")
    for kind in ("flux", "flux_conv"):
        flux = objs[kind].values[sel]
        total = objs[f"total_{kind}"].sel(simulation=name).sum().item()
        frac = np.array([flux[g].sum() / total for g in groups])
        contrib[name, kind] = dict(frac=frac, residual=1 - frac.sum(), n=area.size,
                                   area=area)
        print(f"  {kind}: mean total {total / len(TIMES):.3g} kg/s, "
              f"outside DCS {100 * (1 - frac.sum()):.1f} %")

# %% plots: contribution per size bin over size percentile
# Top: cumulative contribution of the 1 % size bins, from the smallest DCS up,
# at the upper edge of each bin (ends at 1 - flux outside DCS).
# Bottom (shared x): DCS area at each percentile.
X_PCT = 100 * np.arange(N_SIZE_BINS + 1) / N_SIZE_BINS  # bin edges
PCT_TICKS = np.arange(0, 101, 20)
PCT_FINE = np.linspace(0, 100, 401)
KIND_LABEL = {"flux": "upward mass flux",
              "flux_conv": f"convective mass flux (w > {W_CONV:g} m s$^{{-1}}$)"}
KIND_FILE = {"flux": "massflux", "flux_conv": "convmassflux"}


def plot(kind):
    fig, (ax, ax_a) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True, height_ratios=[2, 1],
                                   layout="constrained")
    for name in SIMS:
        c = contrib[name, kind]
        cum = np.concatenate([[0], np.cumsum(c["frac"])])
        # dot at the end: total fraction carried by DCS
        ax.plot(100, cum[-1], "o", color=COLORS[name], ms=5, clip_on=False)
        ax.plot(X_PCT, cum, color=COLORS[name], lw=1.5,
                label=f"{SIMS[name]['label']} ({c['n']} DCS)")
        ax_a.plot(PCT_FINE, np.percentile(c["area"], PCT_FINE), color=COLORS[name], lw=1.5)
    ax.set(ylim=(0, 1), ylabel=f"cumulative fraction of tropical\n{KIND_LABEL[kind]}")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax_a.set(yscale="log", ylabel="DCS area (km²)", xlabel="DCS size percentile (%)")
    for a in (ax, ax_a):
        a.spines[["top", "right"]].set_visible(False)
    ax_a.set_xticks(PCT_TICKS)
    ax_a.set_xlim(0, 101.5)  # room for the line ends at 100 %
    ax.set_title(
        f"{KIND_LABEL[kind].capitalize()} at {P_MF} hPa, tropics ({LAT_MAX}°S–{LAT_MAX}°N), "
        f"zoom {Z_MASK}, {len(TIMES)} snapshots\nDCS: Tb < {TB_MAX:.0f} K, ≥ {MIN_AREA:.0f} km², "
        f"cumulative over {100 / N_SIZE_BINS:g} % size bins (smallest first)", fontsize=9)
    fig.savefig(f"{PLOT_DIR}/{KIND_FILE[kind]}{P_MF}_dcs{TB_MAX:.0f}K_size.png", dpi=150,
                bbox_inches="tight")
    plt.show()


plot("flux")

# %%
plot("flux_conv")

# %%
