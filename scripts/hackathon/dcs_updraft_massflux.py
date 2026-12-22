# %% imports
# How much of the mass transport across 500 hPa inside deep convective systems (DCS)
# is carried by convective updrafts? ICON (hsc0021) and IFS at zoom 11 (~3 km); NICAM
# (zoom 9, ~12 km) is too coarse to resolve individual updrafts. The example maps are
# in dcs_updrafts.py.
#
# ZOOM: 11 by default; set the environment variable ZOOM=9 to redo everything on the
# zoom-9 grid with NICAM too (ICON: its zoom-9 output, exact block means; IFS: block
# means of the zoom-11 w, since its coarse zooms are interpolated; NICAM: native).
# At zoom 9 the caches go to CACHE_DIR + "_z9" and the plot names end in "_z9".
#
# Both updraft definitions (step 2 and check 3 below) are computed, but the plots are
# made for PLOT_DEFNS only (w500 since Dec 2026), apart from the comparison of the
# two. Plots go to plots/PLOT_SUB.
#
# Updrafts are identified by a threshold on w_max, the column maximum of w between
# P_BOT (850 hPa) and P_TOP (100 hPa) at ZOOM:
#   1. the distribution of w at P_FLUX in the tropics (+-LAT_MAX), in all cells and in
#      the cells of TOOCAN DCS (W_UP = 1 m s-1 was chosen from that of w_max).
#   2. updrafts: w_max > W_UP plus the cells they enclose (the standard definition;
#      adding the cells that share an edge with them doubled the updraft area but
#      changed the flux shares by only a few percent); the DCS area they cover.
#   3. per tropical DCS, the net mass flux across P_FLUX (500 hPa) of its updraft and
#      other cells: their shares of the DCS net flux against the DCS lifetime, and
#      over all DCS, with the net flux of all tropical DCS.
#   4. checks for gravity waves: the net flux of the other DCS cells against the
#      distance to the nearest updraft (compensating subsidence near the updrafts, or
#      wave residuals spread over the anvil?), and the shares with updrafts defined by
#      w > W_UP at P_FLUX instead of w_max (is the result set by the column maximum
#      picking the upward phase of upper-tropospheric waves?).
#
# Snapshots: the 7 SNAPSHOTS of dcs_updrafts.py (TIMES[::11], spread over the year
# and over 00/06/12/18 UTC). IFS: omega -> w = -omega / (rho g), rho from its own T
# and q at zoom 11; IFS w is a hydrostatic diagnostic of omega. DCS: TOOCAN labels at
# the snapshot hour (zoom 9), each zoom-11 cell taking the label of its parent. Mass
# flux: rho (from T and q at ZOOM) times w at ZOOM.
#
# Per snapshot, the tropical cells (at ZOOM) of w_max, w and rho at P_FLUX (500 hPa, for
# the mass transport) and the DCS mask are cached in CACHE_DIR (~0.3 GB each). Forked
# processes, one per snapshot and one pool per run; the parent must not open a store
# before the pools fork. ~1.5 min in the VS Code session (hackathon3 env, zarr 3).
import multiprocessing as mp
import os
import sys
import time as timer
from concurrent.futures import ProcessPoolExecutor, as_completed

import dask
import matplotlib.pyplot as plt
import numpy as np
import healpy as hp
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.constants import EARTH_RADIUS, G
from src.dcs import Z_MASK, toocan_mask, toocan_objects, toocan_tracks
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, open_zoom, reset_after_fork
from src.healpix_tools import cell_area, edge_neighbours, grow_objects, lat_band, resolution
from src.plotting import despine, savefig
from src.thermo import air_density

ZOOM = int(os.environ.get("ZOOM", 11))  # 11, or 9 (with NICAM)
RUNS = ["hsc0021", "ifs_tco3999_rcbmf"] + (["nicam_gl11"] if ZOOM <= 9 else [])
# zoom the fields are read at: IFS block means from zoom 11 (its coarse zooms are
# interpolated); NICAM is zoom 9
READ_ZOOM = {"hsc0021": ZOOM, "ifs_tco3999_rcbmf": 11, "nicam_gl11": 9}
SNAPSHOTS = TIMES[::11]  # as in dcs_updrafts.py
P_TOP, P_BOT = 100, 850  # hPa, layer of w_max
P_FLUX = 500  # hPa
CACHE_DIR = "/work/mh0731/m301049/hackathon/dcs_updraft_massflux" + ("" if ZOOM == 11 else f"_z{ZOOM}")
SFX = "" if ZOOM == 11 else f"_z{ZOOM}"  # of the plot names
PLOT_SUB = "updraft_contribution/"  # subfolder of plots/
PLOT_DEFNS = ["w500"]  # updraft definitions to plot (keys of UPDRAFT_VARS below)
RECOMPUTE = False
TROPICS = lat_band(ZOOM, LAT_MAX)
W_UP = 1  # m s-1, updraft threshold on w_max (chosen from the distributions below)


# %% w_max, w and rho at P_FLUX and the DCS mask of the tropical cells at ZOOM (cached per snapshot)
def cache_file(name, time):
    return f"{CACHE_DIR}/{name}_{time:%Y%m%dT%H}.nc"


def snapshot_fields(task):
    """Compute and cache w_max, w and rho at P_FLUX and the DCS mask of one run and snapshot."""
    name, time = task
    sim = SIMS[name]
    zr = READ_ZOOM[name]
    n_child = 4 ** (zr - ZOOM)
    # cells at zr of the tropical cells at ZOOM, in nested order (block means: reshape)
    cells = (np.flatnonzero(TROPICS)[:, None] * n_child + np.arange(n_child)).ravel()

    def to_zoom(f):
        return f.astype("f8").reshape(-1, n_child).mean(1)

    ds = open_zoom(name, zr).sel(time=time, pressure=slice(P_TOP, P_BOT))
    p = ds.pressure.values
    with dask.config.set(scheduler="threads", num_workers=8):
        x = ds[sim["var"]].values  # (pressure, cell), float32; hsc0021 chunks hold all levels
        if sim["var"] == "w":  # IFS omega (Pa s-1): T and q of all levels for omega -> w
            t, q = (ds[sim[v]].values for v in "tq")
        else:
            t, q = (ds[sim[v]].sel(pressure=P_FLUX).values for v in "tq")
    k_flux = np.flatnonzero(p == P_FLUX)[0]
    if sim["var"] == "w":
        t_flux, q_flux = t[k_flux], q[k_flux]
    else:
        t_flux, q_flux = t, q
    rho = air_density(P_FLUX, to_zoom(t_flux[cells]), to_zoom(q_flux[cells]))
    w = np.empty((p.size, TROPICS.sum()), "f4")
    for k in range(p.size):  # level by level: few copies of the global fields
        wk = x[k][cells].astype("f8")
        if sim["var"] == "w":
            wk = -wk / (air_density(p[k], t[k][cells].astype("f8"), q[k][cells].astype("f8")) * G)
        w[k] = to_zoom(wk)
    in_dcs = np.repeat(toocan_mask(name, time), 4 ** (ZOOM - Z_MASK))[TROPICS]
    xr.Dataset(
        {"w_max": ("cell", np.nanmax(w, 0), {"units": "m s-1",
                                             "long_name": f"maximum w between {P_TOP} and {P_BOT} hPa"}),
         "w_flux_level": ("cell", w[k_flux], {"units": "m s-1", "long_name": f"w at {P_FLUX} hPa"}),
         "rho_flux_level": ("cell", rho.astype("f4"), {"units": "kg m-3",
                                                      "long_name": f"air density at {P_FLUX} hPa"}),
         "in_dcs": ("cell", in_dcs.astype("i1"), {"long_name": "in a TOOCAN DCS"})},
        attrs={"simulation": name, "time": str(time), "zoom": ZOOM,
               "cells": f"the cells of lat_band({ZOOM}, {LAT_MAX}), in order"},
    ).to_netcdf(cache_file(name, time))
    return task


os.makedirs(CACHE_DIR, exist_ok=True)
fork = mp.get_context("fork")
for name in RUNS:
    todo = [(name, t) for t in SNAPSHOTS if RECOMPUTE or not os.path.exists(cache_file(name, t))
            or "rho_flux_level" not in xr.open_dataset(cache_file(name, t)).variables]
    if not todo:
        continue
    t0 = timer.time()
    with ProcessPoolExecutor(len(todo), mp_context=fork, initializer=reset_after_fork) as ex:
        for f in as_completed([ex.submit(snapshot_fields, task) for task in todo]):
            print(f"{SIMS[name]['label']} {f.result()[1]}: {timer.time() - t0:.0f} s", flush=True)

# %% distributions of w at P_FLUX: all tropical cells and those in TOOCAN DCS
EDGES = np.arange(-5, 80.01, 0.25)  # m s-1
hist = {}
for name in RUNS:
    h_all = h_dcs = 0
    for t in SNAPSHOTS:
        with xr.open_dataset(cache_file(name, t)) as ds:
            w_p, in_dcs = ds.w_flux_level.values, ds.in_dcs.values.astype(bool)
        h_all = h_all + np.histogram(w_p, EDGES)[0]
        h_dcs = h_dcs + np.histogram(w_p[in_dcs], EDGES)[0]
    hist[name] = dict(all=h_all, dcs=h_dcs)
    print(f"{SIMS[name]['label']}: DCS share of tropical cells {h_dcs.sum() / h_all.sum():.3f}; "
          f"w{P_FLUX} out of range: {w_p.size * len(SNAPSHOTS) - h_all.sum()} (last snapshot "
          f"{np.nanmin(w_p):.1f} .. {np.nanmax(w_p):.1f} m/s)", flush=True)

# %% plot: PDF and exceedance fraction of w at P_FLUX
fig, (ax_p, ax_e) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
mid = (EDGES[:-1] + EDGES[1:]) / 2
for name in RUNS:
    c, lab = COLORS[name], SIMS[name]["label"]
    for part, ls, desc in (("all", "-", "tropics"), ("dcs", "--", "in TOOCAN DCS")):
        h = hist[name][part]
        ax_p.plot(mid, h / h.sum() / np.diff(EDGES), color=c, ls=ls, lw=1.3, label=f"{lab}, {desc}")
        # fraction of the cells with w above each bin edge
        exceed = np.concatenate([h[::-1].cumsum()[::-1], [0]]) / h.sum()
        ax_e.plot(EDGES, exceed, color=c, ls=ls, lw=1.3)
ax_p.set(xlim=(-3, 6), ylim=(1e-5, 10), yscale="log", xlabel=f"$w_{{{P_FLUX}}}$ / m s$^{{-1}}$",
         ylabel="PDF / (m s$^{-1}$)$^{-1}$", title="PDF")
ax_e.set(xlim=(0, 6), ylim=(1e-5, 1), yscale="log", xlabel="threshold $w_0$ / m s$^{-1}$",
         ylabel=f"fraction of cells with $w_{{{P_FLUX}}} > w_0$", title="Exceedance fraction")
ax_e.grid(which="major", lw=0.3, color="0.8")
ax_p.legend(frameon=False, fontsize=8)
despine(ax_p, ax_e)
fig.suptitle(f"w at {P_FLUX} hPa, zoom-{ZOOM} cells "
             f"(~{resolution(ZOOM):.0f} km), {LAT_MAX}°S–{LAT_MAX}°N, {len(SNAPSHOTS)} snapshots "
             f"({SNAPSHOTS[0]:%Y-%m} .. {SNAPSHOTS[-1]:%Y-%m}, all four UTC hours)", fontsize=9)
savefig(fig, f"{PLOT_SUB}dcs_updraft_w{P_FLUX}_pdf{SFX}.png")

# %% updrafts: w_max > W_UP plus the cells they enclose (src.healpix_tools.grow_objects),
# on the tropical cells (at ZOOM) of each snapshot. Holes touching the edge of the band
# (+-LAT_MAX) are not filled. The masks are cached per snapshot; the DCS area covered by
# updrafts is printed.
# updraft definitions: variable of the snapshot cache thresholded at W_UP, file tag, label.
# "wmax" is the standard one; "w500" (w at P_FLUX) is the check against waves (step 4).
UPDRAFT_VARS = {"wmax": ("w_max", "", "$w_{max}$"), "w500": ("w_flux_level", "_p500", f"$w_{{{P_FLUX}}}$")}


def col_sfx(defn):
    """Suffix of the per-DCS columns of an updraft definition ("" for the standard one)."""
    return "" if defn == "wmax" else f"_{defn}"


def updraft_desc(defn):
    return f"{UPDRAFT_VARS[defn][2]} > {W_UP:g} m s$^{{-1}}$ plus enclosed cells"


def updraft_file(name, time, defn="wmax"):
    return f"{CACHE_DIR}/updraft{UPDRAFT_VARS[defn][1]}_w{W_UP:g}_enclosed_{name}_{time:%Y%m%dT%H}.nc"


_nb = None


def updraft_mask(name, time, defn="wmax"):
    """Updraft mask (bool) of the tropical cells (at ZOOM) (cached): the variable of
    UPDRAFT_VARS[defn] > W_UP plus the cells it encloses."""
    global _nb
    var = UPDRAFT_VARS[defn][0]
    fname = updraft_file(name, time, defn)
    if RECOMPUTE or not os.path.exists(fname):
        if _nb is None:  # ~2 GB, the same for all snapshots
            _nb = edge_neighbours(np.flatnonzero(TROPICS), ZOOM)
        with xr.open_dataset(cache_file(name, time)) as ds:
            core = ds[var].values > W_UP
        up = grow_objects(core, _nb)
        xr.Dataset({"updraft": ("cell", up.astype("i1"), {
            "long_name": f"updraft: {var} > {W_UP:g} m s-1 plus the cells it encloses"})},
            attrs={"cells": f"the cells of lat_band({ZOOM}, {LAT_MAX})"}).to_netcdf(fname)
    with xr.open_dataset(fname) as ds:
        return ds.updraft.values.astype(bool)


rows = []
for name in RUNS:
    for t in SNAPSHOTS:
        with xr.open_dataset(cache_file(name, t)) as ds:
            core, in_dcs = ds.w_max.values > W_UP, ds.in_dcs.values.astype(bool)
        up = updraft_mask(name, t)
        rows.append(dict(run=SIMS[name]["label"], time=t, dcs_cells=in_dcs.sum(),
                         core_in_dcs=core[in_dcs].mean(), up_in_dcs=up[in_dcs].mean(),
                         up_outside=up[~in_dcs].mean(), up_share_in_dcs=in_dcs[up].mean()))
cover = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(cover.round(4).to_string(index=False))
# pooled over the snapshots: weighted by the number of DCS cells (equal-area cells)
for run, g in cover.groupby("run", sort=False):
    wgt = g.dcs_cells / g.dcs_cells.sum()
    print(f"{run}: DCS area covered by w_max > {W_UP:g} m/s: {(g.core_in_dcs * wgt).sum():.1%}; "
          f"by updrafts: {(g.up_in_dcs * wgt).sum():.1%}")

# %% per DCS: net mass flux across P_FLUX from updraft and other cells (cached)
# DCS: TOOCAN labels at the snapshot hour (zoom 9; each cell at ZOOM takes the label of
# its parent), only those lying entirely within +-LAT_MAX. Mass flux of a cell: rho w x
# cell area (kg s-1), signed, so that up- and downward motion (e.g. waves) cancel in
# the sums; no further filtering of waves (e.g. by binning in theta_e).
# Lifetime: INT_duration of the TOOCAN tracking files (h), the whole life of the DCS,
# which can be at any stage at the snapshot.
DCS_FILE = f"{CACHE_DIR}/dcs_net_flux_w{W_UP:g}_enclosed.csv"
CELL_AREA_M2 = cell_area(ZOOM) * 1e6
# step 4: net flux of the non-updraft cells of the DCS by distance to the nearest updraft
# cell (great circle between cell centres; updrafts anywhere in the band count), per
# updraft definition


def dist_file(defn):
    return f"{CACHE_DIR}/dcs_other_flux_by_distance{UPDRAFT_VARS[defn][1]}_w{W_UP:g}_enclosed.csv"


# km; beyond: last bin. Near the updrafts the bins are ~the cell size (2.5 km at zoom
# 11, 10 km at zoom 9); smaller bins alias the discrete distances between cell centres
_fine = 2.5 * 2 ** (11 - ZOOM)
DIST_EDGES = np.concatenate([np.arange(0, 50, _fine), np.arange(50, 201, 10)])


def lifetimes(name):
    """TOOCAN lifetime (h) per DCS id (pandas Series, cached)."""
    fname = f"{CACHE_DIR}/lifetime_{name}.csv"
    if not os.path.exists(fname):
        tr = toocan_tracks(name, ("INT_DCSnumber", "INT_duration"))
        pd.Series(tr.INT_duration.values, index=tr.INT_DCSnumber.values.astype(int),
                  name="lifetime").rename_axis("id").to_csv(fname)
    return pd.read_csv(fname, index_col="id").lifetime


def distance_to(cells_from, cells_to, d_max):
    """Great-circle distance (km) from each cell (at ZOOM) of ``cells_from`` to the nearest
    cell of ``cells_to`` (inf beyond ``d_max`` km)."""
    nside = hp.order2nside(ZOOM)
    tree = cKDTree(np.array(hp.pix2vec(nside, cells_to, nest=True)).T)
    r = EARTH_RADIUS / 1e3
    chord, _ = tree.query(np.array(hp.pix2vec(nside, cells_from, nest=True)).T,
                          distance_upper_bound=2 * np.sin(d_max / (2 * r)))
    return 2 * r * np.arcsin(np.minimum(chord, 2) / 2)


def dcs_cells(name, time):
    """Labels of the tropical cells (at ZOOM) (TOOCAN DCS at ``time``, -1: none), whether
    each DCS lies entirely within the band, and area (km2) and ids of the DCS."""
    labels9, area, ids = toocan_objects(name, time)
    lab = np.repeat(labels9, 4 ** (ZOOM - Z_MASK))[TROPICS]
    n_trop = np.bincount(lab[lab >= 0], minlength=ids.size)
    return lab, n_trop * cell_area(ZOOM) > area - 1, area, ids


def net_flux(name, time):
    """Net mass flux (kg s-1) across P_FLUX of the tropical cells (at ZOOM)."""
    with xr.open_dataset(cache_file(name, time)) as ds:
        return np.nan_to_num(ds.rho_flux_level.values.astype("f8") * ds.w_flux_level.values * CELL_AREA_M2)


if RECOMPUTE or not os.path.exists(DCS_FILE):
    parts = []
    for name in RUNS:
        life = lifetimes(name)
        for t in SNAPSHOTS:
            lab, inside, area, ids = dcs_cells(name, t)
            flux = net_flux(name, t)
            sel = lab >= 0
            L, f = lab[sel], flux[sel]
            d = dict(run=name, time=t, id=ids, area=area, lifetime=life.reindex(ids).values,
                     net_total=np.bincount(L, f, ids.size))
            for defn in UPDRAFT_VARS:
                u = updraft_mask(name, t, defn)[sel]
                sfx = col_sfx(defn)
                d[f"net_updraft{sfx}"] = np.bincount(L, f * u, ids.size)
                d[f"net_other{sfx}"] = np.bincount(L, f * ~u, ids.size)
                d[f"area_updraft{sfx}"] = np.bincount(L, u, ids.size) * cell_area(ZOOM)
            parts.append(pd.DataFrame(d)[inside])
            print(f"{SIMS[name]['label']} {t}: {inside.sum()} of {ids.size} DCS within the band", flush=True)
    pd.concat(parts, ignore_index=True).to_csv(DCS_FILE, index=False)

# step 4: the non-updraft cells of the DCS within the band, by distance to an updraft
trop_cells = np.flatnonzero(TROPICS)
nbin = DIST_EDGES.size
for defn in UPDRAFT_VARS:
    # sum_w (sum of w of the cells, for the comparison with EarthCARE in
    # earthcare_dcs_w500.py) was added later: files without it are rebuilt
    if not RECOMPUTE and os.path.exists(dist_file(defn)) and "sum_w" in pd.read_csv(dist_file(defn), nrows=1):
        continue
    dist_parts = []
    for name in RUNS:
        for t in SNAPSHOTS:
            lab, inside, _, _ = dcs_cells(name, t)
            up = updraft_mask(name, t, defn)
            other = np.zeros(lab.size, bool)
            other[lab >= 0] = inside[lab[lab >= 0]]
            other &= ~up
            dist = distance_to(trop_cells[other], trop_cells[up], DIST_EDGES[-1])
            b = np.minimum(np.digitize(dist, DIST_EDGES) - 1, nbin - 1)  # beyond (inf): last bin
            with xr.open_dataset(cache_file(name, t)) as ds:
                w = np.nan_to_num(ds.w_flux_level.values.astype("f8"))
            dist_parts.append(pd.DataFrame(dict(
                run=name, time=t, bin=np.arange(nbin), d_lo=DIST_EDGES, d_hi=np.append(DIST_EDGES[1:], np.inf),
                n_cells=np.bincount(b, minlength=nbin), net=np.bincount(b, net_flux(name, t)[other], nbin),
                sum_w=np.bincount(b, w[other], nbin))))
            print(f"distances ({defn}) {SIMS[name]['label']} {t}", flush=True)
    pd.concat(dist_parts, ignore_index=True).to_csv(dist_file(defn), index=False)
dcs = pd.read_csv(DCS_FILE, parse_dates=["time"])
for name, g in dcs.groupby("run", sort=False):
    a_up = g.area_updraft.sum()
    a_other = g.area.sum() - a_up
    print(f"{SIMS[name]['label']}: {len(g)} DCS, {g.lifetime.isna().sum()} without lifetime, "
          f"{(g.net_total <= 0).sum()} with net downward (or zero) mass flux. Mean net mass flux "
          f"{g.net_updraft.sum() / (a_up * 1e6):.4f} kg m-2 s-1 in updrafts ({a_up / g.area.sum():.1%} "
          f"of the DCS area), {g.net_other.sum() / (a_other * 1e6):.4f} elsewhere in DCS; updraft share "
          f"of the DCS net mass flux {g.net_updraft.sum() / g.net_total.sum():.1%}")

# %% bootstrap of the ratio of sums
# Shares of the net flux are ratios of sums over many DCS: the net flux of the updraft
# (or other) cells over the net flux of the same DCS, incl. DCS with net downward flux.
# (Per-DCS ratios, and per-snapshot ones in sparse bins, blow up where the net flux in
# the denominator is near zero.) Uncertainty: 16th-84th percentile of the ratio over
# N_BOOT bootstrap resamples of the DCS (as +-1 std for a normal distribution; the std
# itself is dominated by the few resamples whose net flux is near zero in sparse bins).
N_BOOT = 1000
rng = np.random.default_rng(0)


def boot_ratio(num, den):
    """Ratio of sums and the 16th and 84th percentiles of its bootstrap distribution
    (resampling the DCS with replacement)."""
    idx = rng.integers(0, num.size, (N_BOOT, num.size))
    return num.sum() / den.sum(), *np.percentile(num[idx].sum(1) / den[idx].sum(1), [16, 84])


# %% plot: share of the DCS net mass flux from updrafts and the rest, over lifetime
# One point per 1 h lifetime bin (TOOCAN lifetimes are whole hours); bins with fewer
# than N_MIN DCS are not shown.
N_MIN = 20
DEFN = PLOT_DEFNS[0]
ok = dcs[dcs.lifetime.notna()]
life_max = 0
fig, (ax_n, ax) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True, height_ratios=[1, 3],
                               layout="constrained")
for name in RUNS:
    g = ok[ok.run == name]
    c, lab = COLORS[name], SIMS[name]["label"]
    n = g.groupby("lifetime").size()
    ax_n.plot(n.index, n, "o-", color=c, ms=2.5, lw=1)
    pooled = g[f"net_updraft{col_sfx(DEFN)}"].sum() / g.net_total.sum()
    for part, ls, mk in (("updraft", "-", "o"), ("other", "--", "s")):
        res = pd.DataFrame([(life, *boot_ratio(b[f"net_{part}{col_sfx(DEFN)}"].values, b.net_total.values))
                            for life, b in g.groupby("lifetime") if len(b) >= N_MIN],
                           columns=["lifetime", "share", "p16", "p84"])
        life_max = max(life_max, res.lifetime.max())
        ax.plot(res.lifetime, res.share, ls=ls, marker=mk, ms=3, color=c, lw=1.3,
                label=f"{lab}, {'updrafts' if part == 'updraft' else 'rest of the DCS'}"
                      + (f" (all DCS: {pooled:.0%})" if part == "updraft" else ""))
        ax.fill_between(res.lifetime, res.p16, res.p84, color=c, alpha=0.15, lw=0)
ax_n.axhline(N_MIN, color="0.6", lw=0.6, ls=":")
ax_n.set(yscale="log", ylabel="number of DCS")
for y in (0, 1):
    ax.axhline(y, color="0.6", lw=0.6, zorder=0)
ax.set(xlim=(0, life_max + 1), xlabel="DCS lifetime / h",
       ylabel=f"share of the DCS net mass flux at {P_FLUX} hPa")
ax.legend(frameon=False, fontsize=8)
despine(ax_n, ax)
fig.suptitle(f"Tropical TOOCAN DCS ({LAT_MAX}°S–{LAT_MAX}°N), {len(SNAPSHOTS)} snapshots, zoom {ZOOM} (~{resolution(ZOOM):.0f} km): share of the "
             f"net mass flux (ρw) at {P_FLUX} hPa of all DCS\nof a lifetime from updrafts "
             f"({updraft_desc(DEFN)}) and from the rest; band: 16th–84th percentile of {N_BOOT} bootstrap "
             f"resamples of the DCS; lifetimes with < {N_MIN} DCS omitted", fontsize=9)
savefig(fig, f"{PLOT_SUB}dcs_updraft_flux_share_lifetime{'' if DEFN == 'wmax' else '_' + DEFN}{SFX}.png")

# %% plot: over all DCS, share of the net mass flux and the net mass flux itself
# Left: ratio of sums over all DCS of the 7 snapshots (bootstrap as above). Right: net
# mass flux of all tropical DCS of a snapshot (the sum over the DCS), mean over the
# snapshots, with the std between them as error bars. One figure per updraft definition.
def plot_mean_partition(defn):
    """Share of the net flux of all DCS from updrafts and the rest, and their net flux."""
    sfx = col_sfx(defn)
    parts = [("net_total", "all DCS"), (f"net_updraft{sfx}", "updrafts"), (f"net_other{sfx}", "rest of the DCS")]
    fig, (ax_s, ax_f) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    width = 0.7 / len(RUNS)
    for i, name in enumerate(RUNS):
        g = dcs[dcs.run == name]
        c, lab = COLORS[name], SIMS[name]["label"]
        off = (i - (len(RUNS) - 1) / 2) * width
        for j, part in enumerate((f"net_updraft{sfx}", f"net_other{sfx}")):
            share, p16, p84 = boot_ratio(g[part].values, g.net_total.values)
            ax_s.bar(j + off, share, width, color=c, alpha=1 if j == 0 else 0.5,
                     yerr=[[share - p16], [p84 - share]], capsize=3, label=lab if j == 0 else None)
            ax_s.text(j + off, max(share, 0) + 0.04, f"{share:.0%}", ha="center", fontsize=8)
        per_snap = g.groupby("time")[[p for p, _ in parts]].sum() / 1e9
        for j, (part, _) in enumerate(parts):
            ax_f.bar(j + off, per_snap[part].mean(), width, color=c, alpha=[1, 1, 0.5][j],
                     yerr=per_snap[part].std(), capsize=3, label=lab if j == 0 else None)
        print(f"{lab} ({defn}): net mass flux of all tropical DCS per snapshot / 1e9 kg s-1 (mean, std): "
              + ", ".join(f"{d} {per_snap[p].mean():.1f} ± {per_snap[p].std():.1f}" for p, d in parts))
    for ax in (ax_s, ax_f):
        ax.axhline(0, color="0.4", lw=0.6)
        despine(ax)
    ax_s.set(xticks=[0, 1], xticklabels=["updrafts", "rest of the DCS"],
             ylabel=f"share of the DCS net mass flux at {P_FLUX} hPa",
             title="Share of the net mass flux")
    ax_s.axhline(1, color="0.6", lw=0.6, ls=":")
    ax_f.set(xticks=range(len(parts)), xticklabels=[d for _, d in parts],
             ylabel=f"net mass flux at {P_FLUX} hPa / 10$^9$ kg s$^{{-1}}$",
             title="Net mass flux of all tropical DCS")
    ax_s.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Tropical TOOCAN DCS ({LAT_MAX}°S–{LAT_MAX}°N), {len(SNAPSHOTS)} snapshots, zoom {ZOOM} (~{resolution(ZOOM):.0f} km); updrafts: "
                 f"{updraft_desc(defn)}.\nLeft: ratio of sums over all DCS, error bars: 16th–84th percentile of "
                 f"{N_BOOT} bootstrap resamples. Right: sum over the DCS of a snapshot, mean ± std over the "
                 "snapshots", fontsize=9)
    savefig(fig, f"{PLOT_SUB}dcs_updraft_flux_share_mean{'' if defn == 'wmax' else '_' + defn}{SFX}.png")


for defn in PLOT_DEFNS:
    plot_mean_partition(defn)

# %% plot (check 2): net flux of the non-updraft DCS cells against the distance to the
# nearest updraft. Left: mean rho w per distance bin (band: std of the bin mean between
# snapshots). Middle and right: net flux and area of these cells within a distance,
# as shares of the net flux and area of all DCS (the end point of the middle panel, incl.
# the cells beyond the last edge, is the share of the "rest of the DCS"). One figure
# per updraft definition.
def plot_distance(defn):
    """Net flux of the non-updraft DCS cells against the distance to the nearest updraft."""
    sfx = col_sfx(defn)
    dist = pd.read_csv(dist_file(defn), parse_dates=["time"])
    fig, (ax_w, ax_c, ax_a) = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for name in RUNS:
        c, lab = COLORS[name], SIMS[name]["label"]
        dd = dist[dist.run == name]
        g = dcs[dcs.run == name]
        tot = dd.groupby("bin")[["n_cells", "net"]].sum()
        lo, hi = DIST_EDGES, np.append(DIST_EDGES[1:], np.inf)
        rhow = tot.net / (tot.n_cells * CELL_AREA_M2)
        snap = dd.assign(rhow=dd.net / (dd.n_cells * CELL_AREA_M2)).groupby("bin").rhow.std()
        finite = np.isfinite(hi)
        mid = ((lo + hi) / 2)[finite]
        ax_w.plot(mid, rhow[finite], "o-", color=c, ms=3, lw=1.3, label=lab)
        ax_w.fill_between(mid, (rhow - snap)[finite], (rhow + snap)[finite], color=c, alpha=0.15, lw=0)
        beyond = f"beyond {DIST_EDGES[-1]:.0f} km: {rhow.iloc[-1]:.4f} kg m$^{{-2}}$ s$^{{-1}}$"
        edges = np.append(0, hi[finite])
        cum_flux = np.append(0, tot.net.cumsum().values[finite]) / g.net_total.sum()
        cum_area = np.append(0, tot.n_cells.cumsum().values[finite]) * cell_area(ZOOM) / g.area.sum()
        ax_c.plot(edges, cum_flux, color=c, lw=1.5, label=f"{lab} (rest of the DCS in all: "
                  f"{tot.net.sum() / g.net_total.sum():.0%}; {beyond})")
        ax_c.axhline(tot.net.sum() / g.net_total.sum(), color=c, lw=0.8, ls=":")
        ax_a.plot(edges, cum_area, color=c, lw=1.5, label=f"{lab} (updrafts: {g[f'area_updraft{sfx}'].sum() / g.area.sum():.1%})")
        print(f"{lab} ({defn}): rest of the DCS within 10 km of an updraft: {cum_area[np.searchsorted(edges, 10)]:.0%} "
              f"of the DCS area, {cum_flux[np.searchsorted(edges, 10)]:.0%} of the DCS net flux; {beyond}")
    ax_w.axhline(0, color="0.4", lw=0.6)
    ax_c.axhline(0, color="0.4", lw=0.6)
    ax_w.set(xlabel="distance to the nearest updraft / km", ylabel=f"mean ρw at {P_FLUX} hPa / kg m$^{{-2}}$ s$^{{-1}}$",
             title="Non-updraft DCS cells: mean ρw", xlim=(0, DIST_EDGES[-1]))
    ax_c.set(xlabel="distance to the nearest updraft / km", ylabel="share of the DCS net mass flux",
             title="Their net flux within a distance", xlim=(0, DIST_EDGES[-1]))
    ax_a.set(xlabel="distance to the nearest updraft / km", ylabel="share of the DCS area",
             title="Their area within a distance", xlim=(0, DIST_EDGES[-1]), ylim=(0, 1))
    ax_w.legend(frameon=False, fontsize=9)
    ax_c.legend(frameon=False, fontsize=7)
    ax_a.legend(frameon=False, fontsize=8)
    despine(ax_w, ax_c, ax_a)
    fig.suptitle(f"Tropical TOOCAN DCS ({LAT_MAX}°S–{LAT_MAX}°N), {len(SNAPSHOTS)} snapshots, zoom {ZOOM} (~{resolution(ZOOM):.0f} km): the DCS cells outside "
                 f"updrafts ({updraft_desc(defn)}) by their distance to the nearest updraft cell (also outside the "
                 f"DCS); band: std between snapshots", fontsize=9)
    savefig(fig, f"{PLOT_SUB}dcs_updraft_other_flux_distance{'' if defn == 'wmax' else '_' + defn}{SFX}.png")


for defn in PLOT_DEFNS:
    plot_distance(defn)

# %% plot (check 3): updrafts from w_max (standard) and from w at P_FLUX
# Share of the DCS net flux (ratio of sums, bootstrap 16th-84th percentile), share of
# the DCS area and mean rho w of the updrafts, for both definitions.
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
width = 0.35  # two definitions per run
for i, name in enumerate(RUNS):
    g = dcs[dcs.run == name]
    c, lab = COLORS[name], SIMS[name]["label"]
    for j, defn in enumerate(UPDRAFT_VARS):
        sfx = col_sfx(defn)
        x = i + (j - 0.5) * width
        kw = dict(color=c, alpha=1 if j == 0 else 0.5, hatch=None if j == 0 else "//", edgecolor="w",
                  label=f"{UPDRAFT_VARS[defn][2]} > {W_UP:g} m s$^{{-1}}$" if i == 0 else None)
        share, p16, p84 = boot_ratio(g[f"net_updraft{sfx}"].values, g.net_total.values)
        a_share = g[f"area_updraft{sfx}"].sum() / g.area.sum()
        rhow_up = g[f"net_updraft{sfx}"].sum() / (g[f"area_updraft{sfx}"].sum() * 1e6)
        axes[0].bar(x, share, width, yerr=[[share - p16], [p84 - share]], capsize=3, **kw)
        axes[1].bar(x, a_share, width, **kw)
        axes[2].bar(x, rhow_up, width, **kw)
        for ax, v, fmt in zip(axes, (share, a_share, rhow_up), ("{:.0%}", "{:.1%}", "{:.2f}")):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        print(f"{lab}, updrafts {defn}: share of the DCS net flux {share:.1%} ({p16:.1%} .. {p84:.1%}), "
              f"rest {g[f'net_other{sfx}'].sum() / g.net_total.sum():.1%}; area {a_share:.2%}; "
              f"mean rho w {rhow_up:.3f} kg m-2 s-1")
for ax, yl, ti in zip(axes, ("share of the DCS net mass flux", "share of the DCS area",
                             "mean ρw / kg m$^{-2}$ s$^{-1}$"),
                      ("Updraft share of the net flux", "Updraft area", f"Mean ρw of the updrafts")):
    ax.set(xticks=range(len(RUNS)), xticklabels=[SIMS[n]["label"] for n in RUNS], ylabel=yl, title=ti)
    despine(ax)
axes[0].axhline(1, color="0.6", lw=0.6, ls=":")
axes[0].legend(frameon=False, fontsize=8, title="updraft cores", title_fontsize=8)
fig.suptitle(f"Tropical TOOCAN DCS ({LAT_MAX}°S–{LAT_MAX}°N), {len(SNAPSHOTS)} snapshots, zoom {ZOOM} (~{resolution(ZOOM):.0f} km), all at {P_FLUX} hPa: "
             f"updrafts from the column maximum $w_{{max}}$ ({P_BOT}–{P_TOP} hPa) or from w at {P_FLUX} hPa, "
             "each plus enclosed cells", fontsize=9)
savefig(fig, f"{PLOT_SUB}dcs_updraft_flux_share_w500{SFX}.png")

# %%
