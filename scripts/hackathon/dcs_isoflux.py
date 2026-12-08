# %% imports
# Contribution of DCS of different size to the wave-filtered (isentropic)
# upward mass flux at P_MF (300 hPa) in the tropics (30S-30N), zoom 9, for
# ICON, IFS (uncoupled) and NICAM. DCS objects (Tb < 235 K, >= 625 km2,
# zoom 9) and data access: dcs_common.py. Same plot as dcs_massflux.py.
#
# Isentropic mass flux (after Pauluis & Mrowiec 2013, at one pressure level):
# reversible motions such as gravity waves move air up and down at the same
# equivalent potential temperature theta_e, so summing rho w by theta_e class
# cancels them, while convective updrafts of high-theta_e air remain.
# Per snapshot, over all tropical zoom-9 cells (block means of the highest zoom):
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

sys.path.insert(0, "/home/m/m301049/wivern_retrieval/scripts/hackathon")
from dcs_common import (CELL_AREA, COLORS, LAT_MAX, MIN_AREA, SIMS, TB_MAX, TIMES, Z_MASK,
                        coarsen_all, dcs_objects, tropics_mask, w_dss, w_snapshot)

P_MF = 300  # hPa
D_THETA = 1.0  # K, theta_e bin width
D_THETA_TEST = (0.5, 2.0)  # K, sensitivity of the totals
OBJ_FILE = f"/work/mh0731/m301049/hackathon/dcs{TB_MAX:.0f}K_isoflux{P_MF}_objects.nc"
RECOMPUTE = False
N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11
N_SIZE_BINS = 100  # 1 % wide percentile bins
PLOT_DIR = "/home/m/m301049/wivern_retrieval/plots"

# %% objects and isentropic mass fluxes per snapshot (cached in OBJ_FILE)
TROPICS = tropics_mask(Z_MASK)


def theta_e(t, q, p):
    """Equivalent potential temperature (K), Bolton (1980) eq. 43.
    t (K), q specific humidity (kg kg-1), p (hPa)."""
    r = np.maximum(q, 1e-10) / (1 - q)  # mixing ratio, kg kg-1
    e = p * r / (0.622 + r)  # vapour pressure, hPa
    t_l = 2840 / (3.5 * np.log(t) - np.log(e) - 4.805) + 55  # T at the LCL
    r_g = 1e3 * r  # g kg-1
    return (t * (1000 / p) ** (0.2854 * (1 - 0.28e-3 * r_g))
            * np.exp((3.376 / t_l - 0.00254) * r_g * (1 + 0.81e-3 * r_g)))


def iso_flux(f, th, d_theta):
    """Per-cell share of the isentropic upward flux (proportional attribution)."""
    b = np.floor(th / d_theta).astype(int)
    b -= b.min()
    psi = np.bincount(b, weights=f)
    up = np.bincount(b, weights=np.maximum(f, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.where(up > 0, np.maximum(psi, 0) / up, 0)
    return np.maximum(f, 0) * factor[b]


def tropical_fields(name, t):
    """Signed mass flux f (kg s-1), theta_e (K) and DCS object label (-1 outside
    DCS) of the tropical zoom-9 cells, and the area (km2) of all objects."""
    sim = SIMS[name]
    zmax = sim["zoom"]
    labels, area = dcs_objects(name, t)
    w, rho = w_snapshot(name, t, P_MF, with_rho=True)
    ds = w_dss[name].sel(time=t, pressure=P_MF)
    tq = [coarsen_all(ds[sim[v]].values.astype("f8"), zmax)[Z_MASK][TROPICS] for v in ("t", "q")]
    f = coarsen_all(rho * w, zmax)[Z_MASK][TROPICS] * CELL_AREA * 1e6
    ok = np.isfinite(f) & np.isfinite(tq[0]) & np.isfinite(tq[1])
    f = np.where(ok, f, 0)
    th = np.where(ok, theta_e(*tq, P_MF), np.nanmedian(theta_e(*tq, P_MF)))
    return f, th, labels[TROPICS], area


def snapshot(name, t):
    """Per-object area (km2) and isentropic upward mass flux (kg s-1) in the
    tropics; tropical totals of the Eulerian upward and the isentropic flux,
    and the isentropic total and its DCS part for each D_THETA_TEST."""
    sim = SIMS[name]
    f, th, lab, area = tropical_fields(name, t)
    in_dcs = lab >= 0
    iso = iso_flux(f, th, D_THETA)
    keep = np.bincount(lab[in_dcs], minlength=area.size) > 0
    flux = np.bincount(lab[in_dcs], weights=iso[in_dcs], minlength=area.size)
    tests = []
    for d in D_THETA_TEST:
        x = iso_flux(f, th, d)
        tests += [x.sum(), x[in_dcs].sum()]
    print(f"{sim['label']} {t}: M_iso / M_up = {iso.sum() / np.maximum(f, 0).sum():.2f}",
          flush=True)
    return area[keep], flux[keep], np.maximum(f, 0).sum(), iso.sum(), tests


if RECOMPUTE or not os.path.exists(OBJ_FILE):
    tasks = [(name, t) for name in SIMS for t in TIMES]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = list(pool.map(lambda a: snapshot(*a), tasks))
    sim_i = np.concatenate([np.full(r[0].size, list(SIMS).index(n)) for (n, _), r in zip(tasks, res)])
    shape = (len(SIMS), len(TIMES))
    tests = np.array([r[4] for r in res]).reshape(*shape, len(D_THETA_TEST), 2)
    objs = xr.Dataset(
        {"area": ("object", np.concatenate([r[0] for r in res]), {"units": "km2"}),
         "flux_iso": ("object", np.concatenate([r[1] for r in res]), {"units": "kg s-1",
                      "long_name": f"isentropic upward mass flux at {P_MF} hPa over the "
                                   "tropical cells"}),
         "simulation_index": ("object", sim_i),
         "total_flux_up": (("simulation", "time"), np.array([r[2] for r in res]).reshape(shape),
                           {"units": "kg s-1", "long_name": "tropical Eulerian upward mass flux"}),
         "total_flux_iso": (("simulation", "time"), np.array([r[3] for r in res]).reshape(shape),
                            {"units": "kg s-1", "long_name": "tropical isentropic upward mass flux"}),
         "test_total_flux_iso": (("simulation", "time", "d_theta"), tests[..., 0],
                                 {"units": "kg s-1"}),
         "test_dcs_flux_iso": (("simulation", "time", "d_theta"), tests[..., 1],
                               {"units": "kg s-1", "long_name": "part inside DCS"})},
        coords={"simulation": list(SIMS), "time": TIMES, "d_theta": list(D_THETA_TEST)},
        attrs={"description": f"DCS objects (Tb < {TB_MAX} K, >= {MIN_AREA} km2, zoom {Z_MASK}) "
                              f"with >= 1 cell within |lat| <= {LAT_MAX}; isentropic flux "
                              f"with theta_e bins of {D_THETA} K per snapshot"},
    )
    os.makedirs(os.path.dirname(OBJ_FILE), exist_ok=True)
    objs.to_netcdf(OBJ_FILE)
objs = xr.open_dataset(OBJ_FILE)

# %% size bins with equal numbers of objects, contributions and sensitivity
rng = np.random.default_rng(0)
contrib = {}  # name -> dict(frac, area, n)
for i, name in enumerate(SIMS):
    sel = objs.simulation_index.values == i
    area, flux = objs.area.values[sel], objs.flux_iso.values[sel]
    order = np.lexsort((rng.random(area.size), area))  # by area, ties random
    groups = np.array_split(order, N_SIZE_BINS)
    total = objs.total_flux_iso.sel(simulation=name).sum().item()
    frac = np.array([flux[g].sum() / total for g in groups])
    contrib[name] = dict(frac=frac, area=area, n=area.size)
    ratio = total / objs.total_flux_up.sel(simulation=name).sum().item()
    print(f"{SIMS[name]['label']}: M_iso / M_up = {ratio:.2f}; DCS share of M_iso: "
          f"{100 * frac.sum():.1f} % ({D_THETA:g} K)", end="")
    for d in D_THETA_TEST:
        s = objs.sel(simulation=name, d_theta=d).sum("time")
        print(f", {100 * s.test_dcs_flux_iso.item() / s.test_total_flux_iso.item():.1f} % "
              f"({d:g} K)", end="")
    print()

# %% plot: cumulative contribution per size bin over size percentile
# Top: cumulative contribution of the 1 % size bins, from the smallest DCS up,
# at the upper edge of each bin (ends at 1 - flux outside DCS).
# Bottom (shared x): DCS area at each percentile.
X_PCT = 100 * np.arange(N_SIZE_BINS + 1) / N_SIZE_BINS  # bin edges
PCT_FINE = np.linspace(0, 100, 401)

fig, (ax, ax_a) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True, height_ratios=[2, 1],
                               layout="constrained")
for name in SIMS:
    c = contrib[name]
    cum = np.concatenate([[0], np.cumsum(c["frac"])])
    # dot at the end: total fraction carried by DCS
    ax.plot(100, cum[-1], "o", color=COLORS[name], ms=5, clip_on=False)
    ax.plot(X_PCT, cum, color=COLORS[name], lw=1.5,
            label=f"{SIMS[name]['label']} ({c['n']} DCS)")
    ax_a.plot(PCT_FINE, np.percentile(c["area"], PCT_FINE), color=COLORS[name], lw=1.5)
ax.set(ylim=(0, 1), ylabel="cumulative fraction of tropical\nisentropic upward mass flux")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax_a.set(yscale="log", ylabel="DCS area (km²)", xlabel="DCS size percentile (%)")
for a in (ax, ax_a):
    a.spines[["top", "right"]].set_visible(False)
ax_a.set_xticks(np.arange(0, 101, 20))
ax_a.set_xlim(0, 101.5)  # room for the line ends at 100 %
ax.set_title(
    f"Isentropic (θ$_e$ bins of {D_THETA:g} K) upward mass flux at {P_MF} hPa, tropics "
    f"({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, {len(TIMES)} snapshots\nDCS: Tb < {TB_MAX:.0f} K, "
    f"≥ {MIN_AREA:.0f} km², cumulative over {100 / N_SIZE_BINS:g} % size bins (smallest first)",
    fontsize=9)
fig.savefig(f"{PLOT_DIR}/isomassflux{P_MF}_dcs{TB_MAX:.0f}K_size.png", dpi=150,
            bbox_inches="tight")
plt.show()

# %%
# plot: tropical mass fluxes of the three runs side by side
# Mean over the snapshots of the tropical totals: Eulerian upward flux, the
# isentropic (wave-filtered) upward flux and the part of it inside DCS.
QUANTITIES = ["Eulerian upward", "isentropic upward", "isentropic upward\ninside DCS"]
values = {name: np.array([
    objs.total_flux_up.sel(simulation=name).mean().item(),
    objs.total_flux_iso.sel(simulation=name).mean().item(),
    objs.flux_iso.values[objs.simulation_index.values == i].sum() / len(TIMES),
]) / 1e12 for i, name in enumerate(SIMS)}

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
x = np.arange(len(QUANTITIES))
width = 0.8 / len(SIMS)
for j, name in enumerate(SIMS):
    xb = x + (j - (len(SIMS) - 1) / 2) * width
    bars = ax.bar(xb, values[name], width * 0.92, color=COLORS[name], label=SIMS[name]["label"])
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
ax.set_xticks(x, QUANTITIES)
ax.set_ylabel("tropical mass flux (10$^{12}$ kg s$^{-1}$)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
ax.set_title(f"Mass flux at {P_MF} hPa, tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, "
             f"mean of {len(TIMES)} snapshots\nisentropic: θ$_e$ bins of {D_THETA:g} K; "
             f"DCS: Tb < {TB_MAX:.0f} K, ≥ {MIN_AREA:.0f} km²", fontsize=9)
fig.savefig(f"{PLOT_DIR}/massflux{P_MF}_total_iso_dcs.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# plot: histogram of theta_e at P_MF for one snapshot
# theta_e of the tropical zoom-9 cells (block means of T and q from the highest
# zoom), fraction of cells per D_THETA bin, one line per model.
T_EXAMPLE = TIMES[3]


def theta_e_tropics(name, t):
    sim = SIMS[name]
    ds = w_dss[name].sel(time=t, pressure=P_MF)
    tq = [coarsen_all(ds[sim[v]].values.astype("f8"), sim["zoom"])[Z_MASK][TROPICS]
          for v in ("t", "q")]
    th = theta_e(*tq, P_MF)
    return th[np.isfinite(th)]


with ThreadPoolExecutor(len(SIMS)) as pool:
    th_ex = dict(zip(SIMS, pool.map(lambda n: theta_e_tropics(n, T_EXAMPLE), SIMS)))
th_all = np.concatenate(list(th_ex.values()))
th_edges = np.arange(np.floor(np.percentile(th_all, 0.01)),
                     np.ceil(np.percentile(th_all, 99.99)) + D_THETA, D_THETA)

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name, th in th_ex.items():
    ax.stairs(np.histogram(th, th_edges)[0] / th.size, th_edges, color=COLORS[name], lw=1.5,
              label=f"{SIMS[name]['label']} (median {np.median(th):.1f} K)")
ax.set(xlabel=f"θ$_e$ at {P_MF} hPa (K)",
       ylabel=f"fraction of tropical cells per {D_THETA:g} K bin")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
ax.set_title(f"θ$_e$ at {P_MF} hPa, tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, "
             f"{T_EXAMPLE:%Y-%m-%d %H} UTC", fontsize=10)
fig.savefig(f"{PLOT_DIR}/thetae{P_MF}_hist_{T_EXAMPLE:%Y%m%d%H}.png", dpi=150,
            bbox_inches="tight")
plt.show()

# %%
