# %% imports
# Ice water path (IWP, column integral of all frozen hydrometeors) against IR
# brightness temperature in the tropics (30S-30N), for the TOOCAN runs (ICON =
# hsc0021, IFS, NICAM), on the same 8 snapshots as tb_binned_profiles.py.
#
# Tb is the TOOCAN one (src.dcs.toocan_tb: zoom-9 OLR TOOCAN tracked, TOOCAN 2.08
# polynomial): ICON and NICAM instantaneous, IFS hourly mean over the hour ending
# at the snapshot (IFS has no instantaneous OLR).
#
# IWP is integrated from the INSTANTANEOUS 3D fields at the snapshot (25 pressure
# levels, sum of q dp / g), because ICON and NICAM have no instantaneous 2D water
# paths (ICON: 1-h and daily means only; NICAM clivi: 3-h means only):
#   ICON:  cli + qs + qg (zoom 9 of the PT6H_point store, exact block means)
#   IFS:   ciwc + cswc (no graupel in IFS), zoom 11, NaN-aware block means to zoom 9
#   NICAM: qall (all hydrometeors) where T < 0 C, zoom 9 (catalog maximum, conservative
#          remap). Its 2D clivi (all frozen hydrometeors, 3-h means) agrees with this
#          integral within 1 % in the tropical mean.
# Levels below ground (NaN) count as 0. For a check, the 2D water path
# (water_path_snapshot with ICE_WATER_PATH, different time sampling except IFS) is
# printed next to it.
#
# Per run, the tropical zoom-9 columns of all snapshots go into a joint histogram
# of 1 K Tb bins and log IWP bins; the sum of IWP per Tb bin and of Tb per IWP bin
# are kept for the bin means. Columns with IWP below IWP_EDGES[0] (incl. 0) go into
# the lowest IWP bin of the joint histogram and are left out of the Tb sums.
# Cached in OUT_FILE.
#
# Parallel: one task per (snapshot, variable) in forked processes, one pool per run.
# Run as a fresh script: the parent must not open a store before the pools fork.
# Needs the "hackathon3" env (zarr 3); ~ minutes in the VS Code session (compute node).
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import dask
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.constants import G
from src.dcs import TB_MAX, Z_MASK, toocan_tb
from src.hackathon import (COLORS, ICE_WATER_PATH, LAT_MAX, SIMS, TIMES, TOOCAN_RUNS,
                           open_3d, open_zoom, reset_after_fork, water_path_snapshot)
from src.healpix_tools import lat_band
from src.plotting import despine, savefig

SNAPSHOTS = TIMES[::9]  # the 8 snapshots of tb_binned_profiles.py
TB_EDGES = np.arange(150.0, 351.0, 1.0)  # K
IWP_EDGES = np.logspace(-5, 2, 101)  # kg m-2, 100 log bins
# 3D frozen hydrometeors per run; NICAM: qall where ta < T_FREEZE
ICE_3D = {
    "hsc0021": dict(ice=("cli", "qs", "qg"), zoom=Z_MASK),
    "ifs_tco3999_rcbmf": dict(ice=("ciwc", "cswc"), zoom=11),  # chunks hold one level
    "nicam_gl11": dict(ice=("qall",), t="ta", zoom=Z_MASK),
}
T_FREEZE = 273.15  # K
OUT_FILE = "/work/mh0731/m301049/hackathon/tb_iwp.nc"
IWP_SOURCE = "3d_instantaneous"  # cache attribute; a cache with another source is recomputed
RECOMPUTE = False
N_WORKERS = 16  # processes per run
TROPICS = lat_band(Z_MASK, LAT_MAX)


# %% joint histogram of Tb and IWP (cached)
def tropical_levels(task):
    """One 3D variable of one snapshot at zoom 9 (NaN-aware block means from the
    native zoom), tropical cells, (pressure, cell); and the pressure levels (hPa)."""
    name, var, time = task
    zoom = ICE_3D[name]["zoom"]
    da = (open_zoom(name, Z_MASK) if zoom == Z_MASK else open_3d(name))[var].sel(time=time)
    if zoom == Z_MASK:  # small: all levels at once (hsc0021 chunks hold all levels)
        with dask.config.set(scheduler="threads", num_workers=4):
            return da.values.astype("f8")[:, TROPICS], da["pressure"].values
    m = np.empty((da.sizes["pressure"], TROPICS.sum()))
    for k in range(m.shape[0]):  # level by level (IFS chunks hold one level)
        xk = da.isel(pressure=k).values.reshape(TROPICS.size, -1)[TROPICS]
        ok = np.isfinite(xk)
        with np.errstate(invalid="ignore"):
            m[k] = np.where(ok, xk, 0).sum(-1, dtype="f8") / ok.sum(-1)
    return m, da["pressure"].values


def column_integral(q, p):
    """Mass column integral (kg m-2) of q (pressure, cell) on the pressure levels
    p (hPa, ascending); layer bounds halfway between levels, top bound 0. NaN = 0."""
    edges = np.concatenate([[0], (p[1:] + p[:-1]) / 2, [p[-1] + (p[-1] - p[-2]) / 2]])
    return (np.nan_to_num(q) * np.diff(edges)[:, None] * 100).sum(0) / G


def iwp_3d(name, f, p):
    """Instantaneous tropical zoom-9 IWP (kg m-2) from the fields f {var: (pressure, cell)}."""
    v = ICE_3D[name]
    ice = sum(f[c] for c in v["ice"])
    if "t" in v:
        ice = np.where(f[v["t"]] < T_FREEZE, ice, 0)
    return column_integral(ice, p)


def snapshot(name, t, iwp):
    """Joint histogram (Tb, IWP), IWP sum per Tb bin, Tb sum and number of
    columns per IWP bin (IWP below IWP_EDGES[0] not included) and number of
    columns without valid Tb or IWP, for one run and snapshot."""
    tb = toocan_tb(name, t)[TROPICS]
    iwp_2d = water_path_snapshot(name, t, Z_MASK, ICE_WATER_PATH[name])[TROPICS]
    ok = np.isfinite(tb) & np.isfinite(iwp)
    r = np.corrcoef(np.log10(iwp[ok] + 1e-5), np.log10(iwp_2d[ok] + 1e-5))[0, 1]
    tb, iwp = tb[ok], iwp[ok]
    hist = np.histogram2d(tb, np.clip(iwp, IWP_EDGES[0], IWP_EDGES[-1] * 0.999),
                          [TB_EDGES, IWP_EDGES])[0]
    iwp_sum = np.histogram(tb, TB_EDGES, weights=iwp)[0]
    tb_sum = np.histogram(iwp, IWP_EDGES, weights=tb)[0]
    n_iwp = np.histogram(iwp, IWP_EDGES)[0]
    print(f"{SIMS[name]['label']} {t}: {(~ok).sum()} columns without Tb or IWP, "
          f"{(tb < TB_EDGES[0]).sum() + (tb >= TB_EDGES[-1]).sum()} outside the Tb bins; "
          f"mean IWP 3D {iwp.mean():.3f}, 2D {np.nanmean(iwp_2d):.3f} kg m-2, "
          f"r(log IWP) {r:.3f}", flush=True)
    return hist, iwp_sum, (~ok).sum(), tb_sum, n_iwp


def cache_ok():
    """Cache exists and has the current IWP source, bins and variables."""
    if not os.path.exists(OUT_FILE):
        return False
    with xr.open_dataset(OUT_FILE) as ds:
        return ("tb_sum" in ds and ds.attrs.get("iwp_source") == IWP_SOURCE
                and np.array_equal(ds.iwp_edges.values, IWP_EDGES))


if RECOMPUTE or not cache_ok():
    fork = mp.get_context("fork")
    iwp = {}
    for name in TOOCAN_RUNS:  # one pool per run: a worker should not hold several runs
        v = ICE_3D[name]
        variables = [*v["ice"], *([v["t"]] if "t" in v else [])]
        tasks = [(name, var, t) for t in SNAPSHOTS for var in variables]
        with ProcessPoolExecutor(min(N_WORKERS, len(tasks)), mp_context=fork,
                                 initializer=reset_after_fork) as ex:
            res = dict(zip(tasks, ex.map(tropical_levels, tasks)))
        for t in SNAPSHOTS:
            iwp[name, t] = iwp_3d(name, {var: res[name, var, t][0] for var in variables},
                                  res[name, variables[0], t][1])
        print(f"{SIMS[name]['label']}: 3D fields read", flush=True)
        del res
    tasks = [(name, t) for name in TOOCAN_RUNS for t in SNAPSHOTS]
    with ThreadPoolExecutor(12) as pool:
        res = list(pool.map(lambda a: snapshot(*a, iwp[a]), tasks))
    shape = (len(TOOCAN_RUNS), len(SNAPSHOTS))
    hist = np.array([r[0] for r in res]).reshape(*shape, *res[0][0].shape)
    iwp_sum = np.array([r[1] for r in res]).reshape(*shape, -1)
    n_nan = np.array([r[2] for r in res]).reshape(shape)
    tb_sum = np.array([r[3] for r in res]).reshape(*shape, -1)
    n_iwp = np.array([r[4] for r in res]).reshape(*shape, -1)
    xr.Dataset(
        {"hist": (("simulation", "time", "tb", "iwp"), hist,
                  {"long_name": f"number of tropical zoom-{Z_MASK} columns"}),
         "iwp_sum": (("simulation", "time", "tb"), iwp_sum,
                     {"units": "kg m-2", "long_name": "sum of ice water path per Tb bin"}),
         "tb_sum": (("simulation", "time", "iwp"), tb_sum,
                    {"units": "K", "long_name": "sum of Tb per IWP bin"}),
         "n_iwp": (("simulation", "time", "iwp"), n_iwp,
                   {"long_name": "number of columns per IWP bin (unclipped)"}),
         "n_invalid": (("simulation", "time"), n_nan,
                       {"long_name": "columns without valid Tb or IWP"}),
         "tb_edges": ("tb_edge", TB_EDGES, {"units": "K"}),
         "iwp_edges": ("iwp_edge", IWP_EDGES, {"units": "kg m-2"})},
        coords={"simulation": TOOCAN_RUNS, "time": SNAPSHOTS,
                "tb": ("tb", (TB_EDGES[:-1] + TB_EDGES[1:]) / 2, {"units": "K"}),
                "iwp": ("iwp", np.sqrt(IWP_EDGES[:-1] * IWP_EDGES[1:]), {"units": "kg m-2"})},
        attrs={"zoom": Z_MASK, "lat_max": LAT_MAX, "iwp_source": IWP_SOURCE,
               "ice_3d": str(ICE_3D)}).to_netcdf(OUT_FILE)
out = xr.open_dataset(OUT_FILE)

# %% plot: joint distribution per run with bin mean and median, and the means of all runs
TB_PLOT_BIN = 2  # K, multiple of the 1 K bins of the cache
N_MIN = 100  # Tb bins with fewer columns (all snapshots) are left out of mean/median
k = int(round(TB_PLOT_BIN / (TB_EDGES[1] - TB_EDGES[0])))
tot = out[["hist", "iwp_sum"]].sum("time").coarsen(tb=k, boundary="trim").sum()
tb_edges = TB_EDGES[:tot.sizes["tb"] * k + 1:k]
tb_mid = (tb_edges[:-1] + tb_edges[1:]) / 2
log_w = np.diff(np.log10(IWP_EDGES))
n_tb = tot.hist.sum("iwp")
has_data = (n_tb >= N_MIN).any("simulation").values
x_lim = tb_edges[np.argmax(has_data)], tb_edges[has_data.size - np.argmax(has_data[::-1])]
norm = mpl.colors.LogNorm(1e-5, 1e-2)

fig, axes = plt.subplots(1, len(TOOCAN_RUNS) + 1, figsize=(15, 4), sharex=True, sharey=True,
                         layout="constrained")
means = {}
for ax, name in zip(axes, TOOCAN_RUNS):
    o = tot.sel(simulation=name)
    h = o.hist.values
    n = h.sum(1)
    ok = n >= N_MIN
    # density: fraction of all columns per K and per decade of IWP
    dens = h / h.sum() / TB_PLOT_BIN / log_w
    mesh = ax.pcolormesh(tb_edges, IWP_EDGES, np.where(dens > 0, dens, np.nan).T,
                         cmap="Blues", norm=norm)
    with np.errstate(invalid="ignore", divide="ignore"):
        means[name] = np.where(ok, o.iwp_sum.values / n, np.nan)
        cdf = np.cumsum(h, 1) / n[:, None]
    i_med = np.argmax(cdf >= 0.5, 1)  # IWP bin holding the median
    median = np.where(ok & (i_med > 0), np.sqrt(IWP_EDGES[i_med] * IWP_EDGES[i_med + 1]), np.nan)
    ax.plot(tb_mid, means[name], color="k", lw=1.4, label="mean")
    ax.plot(tb_mid, median, color="k", lw=1.2, ls="--", label="median")
    ax.set_title(SIMS[name]["label"])
for name in TOOCAN_RUNS:
    axes[-1].plot(tb_mid, means[name], color=COLORS[name], lw=1.6, label=SIMS[name]["label"])
axes[-1].set_title("Mean IWP")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
for ax in axes:
    ax.axvline(TB_MAX, color="0.5", lw=0.8, ls=":")
    ax.set(yscale="log", xlim=x_lim, ylim=(IWP_EDGES[0], IWP_EDGES[-1]), xlabel="T$_b$ / K")
    despine(ax)
axes[0].set_ylabel("IWP / kg m$^{-2}$")
fig.colorbar(mesh, ax=axes[:-1], label="Columns / fraction K$^{-1}$ decade$^{-1}$",
             pad=0.01, extend="both")
fig.suptitle(f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom-{Z_MASK} columns of {len(SNAPSHOTS)} "
             f"snapshots ({SNAPSHOTS[0]:%Y-%m} .. {SNAPSHOTS[-1]:%Y-%m}, two at each of 00/06/12/18 "
             f"UTC), T$_b$ from OLR as in TOOCAN. IWP: instantaneous, integrated from 3D (ICON: "
             f"ice, snow, graupel; IFS: ice, snow; NICAM: all hydrometeors where T < 0 °C).\nShading: joint distribution (IWP < "
             f"{IWP_EDGES[0]:g} kg m$^{{-2}}$ in the lowest bin); lines: mean and median IWP per "
             f"{TB_PLOT_BIN:g} K T$_b$ bin (bins with < {N_MIN} columns left out); dotted: "
             f"T$_b$ = {TB_MAX:g} K", fontsize=8)
savefig(fig, "tb_iwp.png")

# %% plot: mean Tb per IWP bin (all runs) and the joint distribution of IWP and Tb per run
N_MIN_IWP = 100  # IWP bins with fewer columns (all snapshots) are left out of the mean
tot_iwp = out[["tb_sum", "n_iwp", "hist"]].sum("time")
fig, axes = plt.subplots(1, len(TOOCAN_RUNS) + 1, figsize=(16, 4.2), sharex=True, sharey=True,
                         layout="constrained")
iwp = out.iwp.values
log_w = np.diff(np.log10(IWP_EDGES))
norm = mpl.colors.LogNorm(1e-5, 1e-2)
for i, name in enumerate(TOOCAN_RUNS):
    o = tot_iwp.sel(simulation=name)
    n = o.n_iwp.values
    with np.errstate(invalid="ignore", divide="ignore"):
        tb_mean = np.where(n >= N_MIN_IWP, o.tb_sum.values / n, np.nan)
    axes[0].plot(iwp, tb_mean, color=COLORS[name], lw=1.6, label=SIMS[name]["label"])
    # joint distribution: fraction of all columns per K and per decade of IWP
    h = o.hist.values  # (tb, iwp)
    dens = h / h.sum() / (TB_EDGES[1] - TB_EDGES[0]) / log_w
    ax = axes[i + 1]
    mesh = ax.pcolormesh(IWP_EDGES, TB_EDGES, np.where(dens > 0, dens, np.nan),
                         cmap="Blues", norm=norm)
    ax.plot(iwp, tb_mean, color="k", lw=1.2, label="mean T$_b$")
    # share of columns below TB_MAX (1 K bins: TB_MAX is a bin edge)
    frac = h[TB_EDGES[:-1] < TB_MAX].sum() / h.sum() * 100
    ax.text(0.97, 0.03, f"T$_b$ < {TB_MAX:g} K: {frac:.1f} % of columns", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9)
    ax.set_title(SIMS[name]["label"])
    print(f"{SIMS[name]['label']}: {frac:.1f} % of tropical columns with Tb < {TB_MAX:g} K")
axes[0].set_title("Mean T$_b$")
axes[0].legend(frameon=False)
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
for ax in axes:
    ax.axhline(TB_MAX, color="0.3", lw=0.9, ls="--")
    ax.set(xscale="log", xlabel="IWP / kg m$^{-2}$")
    despine(ax)
axes[0].set(ylabel="T$_b$ / K", ylim=(TB_EDGES[-1] - 30, 180))
fig.colorbar(mesh, ax=axes[1:], label="Columns / fraction K$^{-1}$ decade$^{-1}$", pad=0.01,
             extend="both")
fig.suptitle(f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom-{Z_MASK} columns of {len(SNAPSHOTS)} "
             f"snapshots: T$_b$ (TOOCAN) against the instantaneous IWP (from 3D), "
             f"{IWP_EDGES.size - 1} log IWP bins, 1 K T$_b$ bins. Mean: bins with < {N_MIN_IWP} "
             f"columns left out. Shading: IWP < {IWP_EDGES[0]:g} kg m$^{{-2}}$ in the lowest bin. "
             f"Dashed: T$_b$ = {TB_MAX:g} K", fontsize=8)
savefig(fig, "tb_iwp_mean_tb.png")
