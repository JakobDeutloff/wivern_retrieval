# %% imports
# Contribution of DCS of different size to the wave-filtered (isentropic)
# upward mass flux at P_MF (300 hPa) in the tropics (30S-30N), zoom 9, for
# ICON, IFS (uncoupled) and NICAM. DCS objects (Tb < 235 K, >= 625 km2,
# zoom 9): src/dcs.py. Same plot as dcs_massflux.py.
#
# Isentropic mass flux (after Pauluis & Mrowiec 2013, at one pressure level,
# src.dcs.iso_flux): reversible motions such as gravity waves move air up and
# down at the same equivalent potential temperature theta_e, so summing rho w
# by theta_e class cancels them, while convective updrafts of high-theta_e air
# remain. Per snapshot, over all tropical zoom-9 cells (block means of the
# highest zoom):
#   f_i      = <rho w>_i * A                       (kg s-1)
#   theta_e  from <T>, <q> (Bolton 1980, eq. 43) in bins of D_THETA
#   Psi_b    = sum of f_i in bin b (up and down)
#   M_iso    = sum over bins of max(Psi_b, 0)      wave-filtered upward flux
# Attribution to cells (proportional within each bin): a rising cell in bin b
# gets max(f_i, 0) * max(Psi_b, 0) / U_b, U_b = sum of max(f_i, 0) in bin b.
# These add up to M_iso. Per object: sum over its tropical cells.
# Size bins and contributions as in dcs_massflux.py (1 % bins, grand totals
# over all snapshots, cumulative from the smallest DCS).
# Sensitivity: M_iso and its DCS share also for D_THETA_TEST.
#
# Needs the "hackathon" env and a compute node (N_WORKERS snapshots in parallel).
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import CELL_AREA, MIN_AREA, TB_MAX, Z_MASK, dcs_objects, iso_flux, size_bins
from src.hackathon import COLORS, DCS_RUNS, LAT_MAX, SIMS, TIMES, level_snapshot, w_snapshot
from src.healpix_tools import coarsen, lat_band, per_object
from src.plotting import despine, plot_size_contribution, savefig
from src.thermo import theta_e

P_MF = 300  # hPa
D_THETA = 1.0  # K, theta_e bin width
D_THETA_TEST = (0.5, 2.0)  # K, sensitivity of the totals
OBJ_FILE = f"/work/mh0731/m301049/hackathon/dcs{TB_MAX:.0f}K_isoflux{P_MF}_objects.nc"
RECOMPUTE = False
N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11
N_SIZE_BINS = 100  # 1 % wide percentile bins
TROPICS = lat_band(Z_MASK, LAT_MAX)


# %% objects and isentropic mass fluxes per snapshot (cached in OBJ_FILE)
def theta_e_tropics(name, t):
    """theta_e (K) at P_MF of the tropical zoom-9 cells, from block means of T and q."""
    zmax = SIMS[name]["zoom"]
    tq = [coarsen(x, zmax, Z_MASK)[TROPICS] for x in level_snapshot(name, t, P_MF)]
    return theta_e(*tq, P_MF)


def tropical_fields(name, t):
    """Signed mass flux f (kg s-1), theta_e (K) and DCS object label (-1 outside
    DCS) of the tropical zoom-9 cells, and the area (km2) of all objects."""
    labels, area = dcs_objects(name, t)
    w, rho = w_snapshot(name, t, P_MF, with_rho=True)
    f = coarsen(rho * w, SIMS[name]["zoom"], Z_MASK)[TROPICS] * CELL_AREA * 1e6
    th = theta_e_tropics(name, t)
    ok = np.isfinite(f) & np.isfinite(th)
    return np.where(ok, f, 0), np.where(ok, th, np.nanmedian(th)), labels[TROPICS], area


def snapshot(name, t):
    """Per-object area (km2) and isentropic upward mass flux (kg s-1) in the
    tropics; tropical totals of the Eulerian upward and the isentropic flux,
    and the isentropic total and its DCS part for each D_THETA_TEST."""
    f, th, lab, area = tropical_fields(name, t)
    in_dcs = lab >= 0
    iso = iso_flux(f, th, D_THETA)
    keep = per_object(lab, area.size) > 0
    tests = []
    for d in D_THETA_TEST:
        x = iso_flux(f, th, d)
        tests.append([x.sum(), x[in_dcs].sum()])
    up = np.maximum(f, 0).sum()
    print(f"{SIMS[name]['label']} {t}: M_iso / M_up = {iso.sum() / up:.2f}", flush=True)
    return dict(area=area[keep], flux_iso=per_object(lab, area.size, iso)[keep],
                total_flux_up=up, total_flux_iso=iso.sum(), tests=tests)


if RECOMPUTE or not os.path.exists(OBJ_FILE):
    tasks = [(name, t) for name in DCS_RUNS for t in TIMES]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = list(pool.map(lambda a: snapshot(*a), tasks))
    shape = (len(DCS_RUNS), len(TIMES))

    def per_snap(key):
        return np.array([r[key] for r in res]).reshape(*shape, *np.shape(res[0][key]))

    tests = per_snap("tests")
    objs = xr.Dataset(
        {"area": ("object", np.concatenate([r["area"] for r in res]), {"units": "km2"}),
         "flux_iso": ("object", np.concatenate([r["flux_iso"] for r in res]), {"units": "kg s-1",
                      "long_name": f"isentropic upward mass flux at {P_MF} hPa over the "
                                   "tropical cells"}),
         "simulation_index": ("object", np.concatenate(
             [np.full(r["area"].size, DCS_RUNS.index(n)) for (n, _), r in zip(tasks, res)])),
         "total_flux_up": (("simulation", "time"), per_snap("total_flux_up"),
                           {"units": "kg s-1", "long_name": "tropical Eulerian upward mass flux"}),
         "total_flux_iso": (("simulation", "time"), per_snap("total_flux_iso"),
                            {"units": "kg s-1", "long_name": "tropical isentropic upward mass flux"}),
         "test_total_flux_iso": (("simulation", "time", "d_theta"), tests[..., 0],
                                 {"units": "kg s-1"}),
         "test_dcs_flux_iso": (("simulation", "time", "d_theta"), tests[..., 1],
                               {"units": "kg s-1", "long_name": "part inside DCS"})},
        coords={"simulation": DCS_RUNS, "time": TIMES, "d_theta": list(D_THETA_TEST)},
        attrs={"description": f"DCS objects (Tb < {TB_MAX} K, >= {MIN_AREA} km2, zoom {Z_MASK}) "
                              f"with >= 1 cell within |lat| <= {LAT_MAX}; isentropic flux "
                              f"with theta_e bins of {D_THETA} K per snapshot"},
    )
    os.makedirs(os.path.dirname(OBJ_FILE), exist_ok=True)
    objs.to_netcdf(OBJ_FILE)
objs = xr.open_dataset(OBJ_FILE)

# %% size bins with equal numbers of objects, contributions and sensitivity
rng = np.random.default_rng(0)
contrib = {}  # run -> dict(frac, area)
for i, name in enumerate(DCS_RUNS):
    sel = objs.simulation_index.values == i
    area, flux = objs.area.values[sel], objs.flux_iso.values[sel]
    total = objs.total_flux_iso.sel(simulation=name).sum().item()
    frac = np.array([flux[g].sum() for g in size_bins(area, N_SIZE_BINS, rng)]) / total
    contrib[name] = dict(frac=frac, area=area)
    ratio = total / objs.total_flux_up.sel(simulation=name).sum().item()
    shares = [f"{100 * frac.sum():.1f} % ({D_THETA:g} K)"]
    for d in D_THETA_TEST:
        s = objs.sel(simulation=name, d_theta=d).sum("time")
        shares.append(f"{100 * s.test_dcs_flux_iso.item() / s.test_total_flux_iso.item():.1f} % "
                      f"({d:g} K)")
    print(f"{SIMS[name]['label']}: M_iso / M_up = {ratio:.2f}; DCS share of M_iso: "
          + ", ".join(shares))

# %% plot: cumulative contribution of the size bins over size percentile
plot_size_contribution(
    contrib, {n: SIMS[n]["label"] for n in DCS_RUNS}, COLORS,
    ylabel="cumulative fraction of tropical\nisentropic upward mass flux",
    title=f"Isentropic (θ$_e$ bins of {D_THETA:g} K) upward mass flux at {P_MF} hPa, tropics "
          f"({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, {len(TIMES)} snapshots\nDCS: Tb < "
          f"{TB_MAX:.0f} K, ≥ {MIN_AREA:.0f} km², cumulative over {100 / N_SIZE_BINS:g} % size "
          "bins (smallest first)",
    fname=f"isomassflux{P_MF}_dcs{TB_MAX:.0f}K_size.png")

# %% plot: tropical mass fluxes of the three runs side by side
# Mean over the snapshots of the tropical totals: Eulerian upward flux, the
# isentropic (wave-filtered) upward flux and the part of it inside DCS.
QUANTITIES = ["Eulerian upward", "isentropic upward", "isentropic upward\ninside DCS"]
values = {name: np.array([
    objs.total_flux_up.sel(simulation=name).mean().item(),
    objs.total_flux_iso.sel(simulation=name).mean().item(),
    objs.flux_iso.values[objs.simulation_index.values == i].sum() / len(TIMES),
]) / 1e12 for i, name in enumerate(DCS_RUNS)}

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
x = np.arange(len(QUANTITIES))
width = 0.8 / len(DCS_RUNS)
for j, name in enumerate(DCS_RUNS):
    xb = x + (j - (len(DCS_RUNS) - 1) / 2) * width
    bars = ax.bar(xb, values[name], width * 0.92, color=COLORS[name], label=SIMS[name]["label"])
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
ax.set_xticks(x, QUANTITIES)
ax.set_ylabel("tropical mass flux (10$^{12}$ kg s$^{-1}$)")
despine(ax)
ax.legend(frameon=False)
ax.set_title(f"Mass flux at {P_MF} hPa, tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, "
             f"mean of {len(TIMES)} snapshots\nisentropic: θ$_e$ bins of {D_THETA:g} K; "
             f"DCS: Tb < {TB_MAX:.0f} K, ≥ {MIN_AREA:.0f} km²", fontsize=9)
savefig(fig, f"massflux{P_MF}_total_iso_dcs.png")

# %% plot: histogram of theta_e at P_MF for one snapshot
# theta_e of the tropical zoom-9 cells (block means of T and q from the highest
# zoom), fraction of cells per D_THETA bin, one line per model.
T_EXAMPLE = TIMES[3]

with ThreadPoolExecutor(len(DCS_RUNS)) as pool:
    th_ex = dict(zip(DCS_RUNS, pool.map(lambda n: theta_e_tropics(n, T_EXAMPLE), DCS_RUNS)))
th_ex = {name: th[np.isfinite(th)] for name, th in th_ex.items()}
th_all = np.concatenate(list(th_ex.values()))
th_edges = np.arange(np.floor(np.percentile(th_all, 0.01)),
                     np.ceil(np.percentile(th_all, 99.99)) + D_THETA, D_THETA)

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name, th in th_ex.items():
    ax.stairs(np.histogram(th, th_edges)[0] / th.size, th_edges, color=COLORS[name], lw=1.5,
              label=f"{SIMS[name]['label']} (median {np.median(th):.1f} K)")
ax.set(xlabel=f"θ$_e$ at {P_MF} hPa (K)",
       ylabel=f"fraction of tropical cells per {D_THETA:g} K bin")
despine(ax)
ax.legend(frameon=False)
ax.set_title(f"θ$_e$ at {P_MF} hPa, tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, "
             f"{T_EXAMPLE:%Y-%m-%d %H} UTC", fontsize=10)
savefig(fig, f"thetae{P_MF}_hist_{T_EXAMPLE:%Y%m%d%H}.png")

# %%
