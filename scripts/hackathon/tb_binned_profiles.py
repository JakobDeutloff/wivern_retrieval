# %% imports
# How far do updrafts reach beyond the cloud edge? Profiles of condensate (all
# hydrometeors) and vertical velocity composited by IR brightness temperature, for the TOOCAN
# runs (ICON = hsc0021, IFS, NICAM).
#
# Every tropical (30S-30N) zoom-9 column of SNAPSHOTS is put into a 1 K Tb bin;
# the condensate and w of all columns of a bin (pooled over the snapshots) are
# averaged per pressure level. The bin sums are cached at 1 K; the plot merges
# them into TB_PLOT_BIN wide bins, from the coldest cloud tops to clear sky.
#
# Tb is computed exactly as for TOOCAN: the hourly zoom-9 OLR it tracked, through
# the TOOCAN 2.08 polynomial (src.dcs.toocan_tb). The 3D fields are block means
# (NaN-aware, so levels below ground drop out) from the native zoom to zoom 9.
# Because the bin mean is linear, this equals the bin mean over the native
# cells, each taking the Tb of its zoom-9 parent.
#
# Condensate = the sum of all hydrometeors in the 3D output:
#   ICON:  clw + cli + qr + qs + qg
#   IFS:   clwc + ciwc + crwc + cswc (IFS has no graupel)
#   NICAM: qall, all hydrometeors incl. precipitation: under heavy rain (> 10 mm/h)
#          it is ~1 g/kg at 1000 hPa, below cloud base, where ICON has ~0.4 g/kg
#          rain and almost no cloud water (checked 2026-12-16). Its column integral
#          equals clwvi + clivi, NICAM's liquid and ice water paths.
# w: IFS omega is converted with w = -omega / (rho g), rho from the zoom-9 block
# means of T and q. IFS Tb is from the OLR averaged over the hour ending at the
# snapshot (no instantaneous OLR); the 3D fields of all runs are instantaneous.
#
# Snapshots: 8 of the 70 TIMES, spread over 2020-03 .. 2021-02, two at each of
# 00, 06, 12 and 18 UTC (ICON and NICAM have 3D fields only every 6 h). The bin
# sums of each snapshot are cached in CACHE_DIR, so an interrupted job resumes.
#
# Parallel: one task per (snapshot, variable) in forked processes, one pool per
# run (opening IFS costs a few GB per process; a worker should not hold several
# runs). Each task returns the zoom-9 block means of the tropical cells, and the
# parent combines them per snapshot (omega -> w, Tb bins). Run as a fresh script:
# the parent must not open a store before the pools fork.
#
# Needs the "hackathon3" env (zarr 3) and a whole compute node (a 3D field at
# zoom 11 is ~5 GB):
#     sbatch --partition=compute --account=bu1562 --nodes=1 --exclusive --mem=0 --time=00:30:00 \
#         --output=/work/mh0731/m301049/hackathon/logs/tb_binned_profiles_%j.log \
#         --wrap="/home/m/m301049/.conda/envs/hackathon3/bin/python scripts/hackathon/tb_binned_profiles.py"
import multiprocessing as mp
import os
import sys
import time as timer
from concurrent.futures import ProcessPoolExecutor, as_completed

import dask
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.constants import G
from src.dcs import TB_MAX, Z_MASK, toocan_tb
from src.hackathon import LAT_MAX, SIMS, TIMES, TOOCAN_RUNS, open_3d, reset_after_fork
from src.healpix_tools import lat_band
from src.plotting import despine, savefig
from src.thermo import air_density

SNAPSHOTS = TIMES[::9]  # 8 times; TIMES cycles through 06/12/18/00 UTC
TB_EDGES = np.arange(150.0, 351.0, 1.0)  # K, wide enough for all columns
# 3D variables per run: condensate (summed), w, and T, q for omega -> w
VARS = {
    "hsc0021": dict(cond=("clw", "cli", "qr", "qs", "qg"), w="wa_phy"),
    # IFS chunks hold one level: read level by level (a whole field per worker runs out of memory)
    "ifs_tco3999_rcbmf": dict(cond=("clwc", "ciwc", "crwc", "cswc"), w="w", t="t", q="q", per_level=True),
    "nicam_gl11": dict(cond=("qall",), w="wa"),
}
CACHE_DIR = "/work/mh0731/m301049/hackathon/tb_binned_profiles"
RECOMPUTE = False
# worker processes per run: ~6 GB each at zoom 11 (+ the IFS catalog index), 256 GB node
N_WORKERS = {"hsc0021": 24, "ifs_tco3999_rcbmf": 12, "nicam_gl11": 16}
TROPICS = lat_band(Z_MASK, LAT_MAX)
N_BINS = TB_EDGES.size - 1


# %% sums of condensate and w per Tb bin and pressure level (cached per snapshot)
def tropical_levels(task):
    """One 3D variable of one snapshot: NaN-aware zoom-9 block means of the
    tropical cells, (pressure, cell); and the pressure levels (hPa). ``var`` "tb":
    the zoom-9 Tb of the tropical cells (read here, so that the parent never opens
    a store: a pool forked after that can hang in the zarr 3 event loop)."""
    name, var, time = task
    if var == "tb":
        return toocan_tb(name, time)[TROPICS], None
    da = open_3d(name)[var].sel(time=time)
    per_level = VARS[name].get("per_level", False)
    if not per_level:
        with dask.config.set(scheduler="threads", num_workers=8):
            x = da.values  # all levels at once: hsc0021 chunks hold all 25
    m = np.empty((da.sizes["pressure"], TROPICS.sum()))
    for k in range(m.shape[0]):  # level by level: few copies of the ~5 GB field
        xk = da.isel(pressure=k).values if per_level else x[k]
        xk = xk.reshape(TROPICS.size, -1)[TROPICS]  # children of the tropical zoom-9 cells
        ok = np.isfinite(xk)
        with np.errstate(invalid="ignore"):
            m[k] = np.where(ok, xk, 0).sum(-1, dtype="f8") / ok.sum(-1)
    return m, da["pressure"].values


def bin_sums(x, b):
    """Sum and number of the finite values of x (pressure, cell) per bin index b
    (cell), each of shape (pressure, bin)."""
    ok = np.isfinite(x)
    s = np.stack([np.bincount(b, np.where(o, xi, 0), N_BINS) for xi, o in zip(x, ok)])
    n = np.stack([np.bincount(b, o, N_BINS) for o in ok])
    return s, n


def cache_file(name, time):
    return f"{CACHE_DIR}/{name}_{time:%Y%m%dT%H}.nc"


def bin_snapshot(name, time, f, tb, p):
    """Bin sums of one run and snapshot from its fields ``f`` {var: (pressure, cell)}
    and Tb (cell); saved to the cache."""
    v = VARS[name]
    cond = sum(f[c] for c in v["cond"])
    w = f[v["w"]]
    if "t" in v:  # omega (Pa s-1) -> w (m s-1)
        w = -w / (air_density(p[:, None], f[v["t"]], f[v["q"]]) * G)

    b = np.digitize(tb, TB_EDGES) - 1
    keep = (b >= 0) & (b < N_BINS)
    print(f"{SIMS[name]['label']} {time}: {(~keep).sum()} of {keep.size} columns outside "
          f"the Tb bins, Tb {np.nanmin(tb):.1f} .. {np.nanmax(tb):.1f} K", flush=True)
    b = b[keep]
    cond_sum, cond_n = bin_sums(cond[:, keep], b)
    w_sum, w_n = bin_sums(w[:, keep], b)
    dims = ("pressure", "tb")
    ds = xr.Dataset(
        {"cond_sum": (dims, cond_sum, {"units": "kg kg-1",
                                       "long_name": "sum of total hydrometeor mass fraction"}),
         "cond_n": (dims, cond_n, {"long_name": "number of valid condensate values"}),
         "w_sum": (dims, w_sum, {"units": "m s-1", "long_name": "sum of vertical velocity"}),
         "w_n": (dims, w_n, {"long_name": "number of valid w values"}),
         "n_cells": ("tb", np.bincount(b, minlength=N_BINS),
                     {"long_name": f"number of tropical zoom-{Z_MASK} columns"})},
        coords={"pressure": ("pressure", p, {"units": "hPa"}),
                "tb": ("tb", (TB_EDGES[:-1] + TB_EDGES[1:]) / 2,
                       {"units": "K", "long_name": "IR brightness temperature (bin centre)"})},
        attrs={"simulation": name, "time": str(time), "zoom": Z_MASK, "lat_max": LAT_MAX})
    ds.to_netcdf(cache_file(name, time))


os.makedirs(CACHE_DIR, exist_ok=True)
fork = mp.get_context("fork")
for name in TOOCAN_RUNS:
    todo = [t for t in SNAPSHOTS if RECOMPUTE or not os.path.exists(cache_file(name, t))]
    if not todo:
        continue
    v = VARS[name]
    variables = [*v["cond"], v["w"], *[v[k] for k in ("t", "q") if k in v]]
    tasks = [(name, var, t) for t in todo for var in [*variables, "tb"]]
    t0 = timer.time()
    res = {}
    with ProcessPoolExecutor(min(N_WORKERS[name], len(tasks)), mp_context=fork,
                             initializer=reset_after_fork) as ex:
        futures = {ex.submit(tropical_levels, task): task for task in tasks}
        for f in as_completed(futures):
            res[futures[f]] = f.result()
            print(f"{SIMS[name]['label']}: {len(res)}/{len(tasks)} fields, "
                  f"{timer.time() - t0:.0f} s", flush=True)
    for t in todo:
        f = {var: res[(name, var, t)][0] for var in variables}
        bin_snapshot(name, t, f, res[(name, "tb", t)][0], res[(name, variables[0], t)][1])
    del res

out = xr.concat([xr.concat([xr.open_dataset(cache_file(n, t)) for t in SNAPSHOTS], "time")
                 for n in TOOCAN_RUNS], "simulation")
out = out.assign_coords(simulation=TOOCAN_RUNS, time=SNAPSHOTS)

# %% plot: condensate (shading) and w (contours) over Tb and pressure
TB_PLOT_BIN = 4  # K, multiple of the 1 K bins of the cache
P_TOP = 100  # hPa
N_MIN = 100  # bins with fewer columns (all snapshots) are left blank
COND_MIN, COND_MAX = 1e-5, 1e-3  # kg kg-1; below COND_MIN left blank
W_LEVELS = [-0.05, -0.02, -0.01, 0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]  # m s-1
norm = mpl.colors.LogNorm(vmin=COND_MIN, vmax=COND_MAX)
COND_LEVELS = np.logspace(np.log10(COND_MIN), np.log10(COND_MAX), 9)  # 4 per decade
X_TICKS, Y_TICKS = [200, 235, 270, 300, 330], [100, 300, 500, 700, 1000]  # 235 K, 300 hPa bold
k = int(round(TB_PLOT_BIN / (TB_EDGES[1] - TB_EDGES[0])))
tot = out.sum("time").coarsen(tb=k, boundary="trim").sum()
tb_edges = TB_EDGES[:tot.sizes["tb"] * k + 1:k]
tb_mid = (tb_edges[:-1] + tb_edges[1:]) / 2
p = tot.pressure.values
# x axis: from the coldest to the warmest bin with data in any run
has_data = (tot.n_cells >= N_MIN).any("simulation").values
x_lim = tb_edges[np.argmax(has_data)], tb_edges[has_data.size - np.argmax(has_data[::-1])]

fig, axes = plt.subplots(2, len(TOOCAN_RUNS), figsize=(13, 5.5), sharex=True, sharey="row",
                         height_ratios=[1, 4], layout="constrained")
for i, name in enumerate(TOOCAN_RUNS):
    o = tot.sel(simulation=name)
    n = o.n_cells.values
    ok = n >= N_MIN
    with np.errstate(invalid="ignore"):
        cond = (o.cond_sum / o.cond_n).values
        w = (o.w_sum / o.w_n).values
    ax_n, ax = axes[:, i]
    ax_n.stairs(n / n.sum() * 100 / TB_PLOT_BIN, tb_edges, color="0.3")
    ax_n.set_title(SIMS[name]["label"])
    mesh = ax.contourf(tb_mid, p, np.where(ok & (cond >= COND_MIN), cond, np.nan),
                       levels=COND_LEVELS, cmap="Blues", norm=norm, extend="max")
    cs = ax.contour(tb_mid, p, np.where(ok, w, np.nan), levels=W_LEVELS,
                    colors=["#c0392b" if l > 0 else "0.25" if l < 0 else "k" for l in W_LEVELS],
                    linewidths=[1.6 if l == 0 else 0.9 for l in W_LEVELS],
                    linestyles=["dashed" if l < 0 else "solid" for l in W_LEVELS])
    ax.clabel(cs, fontsize=6, fmt="%g")
    ax.set(ylim=(1000, P_TOP), xlim=x_lim, xlabel="T$_b$ / K")
    ax.set_xticks(X_TICKS, labels=[str(t) for t in X_TICKS])
    ax.set_yticks(Y_TICKS, labels=[str(t) for t in Y_TICKS])
    for labels, bold in ((ax.get_xticklabels(), f"{TB_MAX:g}"), (ax.get_yticklabels(), "300")):
        for lab in labels:
            if lab.get_text() == bold:
                lab.set_fontweight("bold")
    despine(ax_n, ax)
axes[0, 0].set_ylabel("columns / % K$^{-1}$")
axes[1, 0].set_ylabel("Pressure / hPa")
cb = fig.colorbar(mesh, ax=axes[1, :], label="Condensate / kg kg$^{-1}$", pad=0.01)
cb.set_ticks([1e-5, 1e-4, 1e-3])
fig.suptitle(f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom-{Z_MASK} columns of {len(SNAPSHOTS)} "
             f"snapshots ({SNAPSHOTS[0]:%Y-%m} .. {SNAPSHOTS[-1]:%Y-%m}, two at each of 00/06/12/18 "
             f"UTC) in {TB_PLOT_BIN:g} K T$_b$ bins (T$_b$ from OLR as in TOOCAN); bins with < {N_MIN} "
             f"columns blank. Top: T$_b$ distribution.\nShading: mean condensate, all hydrometeors "
             f"(IFS: no graupel; blank below {COND_MIN:g} kg kg$^{{-1}}$); contours: mean w / m s$^{{-1}}$ "
             f"(red: up, black: 0, dashed: down)", fontsize=8)
savefig(fig, "tb_binned_condensate_w.png")
