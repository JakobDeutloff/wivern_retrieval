# %% imports
# Is the oscillation of w around updraft cores in IFS (rings with a wavelength of
# ~10 km in the distance plot of dcs_updraft_massflux.py, step 5, w500 definition)
# a gravity wave or a numerical artifact? ICON (hsc0021) and IFS, the 7 SNAPSHOTS of
# dcs_updraft_massflux.py.
#
# Cores: w > W_UP at P_CORE plus the cells they enclose (grow_objects, the standard
# updraft definition), for P_CORE in P_CORES. Composites of the other tropical zoom-11
# cells within D_MAX of a core, by the distance to the nearest core (BIN km bins):
#   1. dynamics at the core level: w, horizontal divergence and vertical vorticity
#      (src.healpix_tools, least squares over the 8 neighbours). Gravity waves are
#      (nearly) irrotational; ringing of the spectral transform would also show in the
#      vorticity. For the mean vorticity each cell takes the sign of the vorticity at
#      its nearest core cell, so that cyclonic and anticyclonic cores do not cancel.
#   2. w on all levels (100-1000 hPa). Rings at the same radii at all levels and tied
#      to the level of the cores point to a numerical artifact; a gravity wave
#      propagating away from the cores has phase lines tilted with height.
# Rings: w minus its running mean over SMOOTH km along the distance. Below ~12 km the
# bins hold few, discrete cell distances, and since all levels sample the same cells,
# their noise is coherent in the vertical; the statistics use RING_RANGE.
#
# Result (Dec 2026): IFS rings of 5-7 mm s-1 with a period of ~10 km (~3.5 grid
# lengths), with vertical phase lines, strongest at the level of the cores whichever
# it is, absent in the vorticity; ICON has no rings above the noise. Most likely
# numerical (IFS dynamics or the interpolation of sharp cores to HEALPix), not a
# gravity wave. The amplitude is negligible for the mass flux.
#
# Per snapshot, the bin sums are cached in CACHE_DIR. Forked processes, one per
# snapshot and one pool per run (~8 min in the VS Code session, hackathon3 env);
# the plots afterwards take seconds.
import multiprocessing as mp
import os
import sys
import time as timer
from concurrent.futures import ProcessPoolExecutor

import dask
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.constants import EARTH_RADIUS, G
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, open_3d, reset_after_fork
from src.healpix_tools import divergence, edge_neighbours, grow_objects, lat_band, vorticity
from src.plotting import despine, savefig
from src.thermo import air_density

RUNS = ["hsc0021", "ifs_tco3999_rcbmf"]
WIND = {"hsc0021": ("ua", "va"), "ifs_tco3999_rcbmf": ("u", "v")}
SNAPSHOTS = TIMES[::11]  # as in dcs_updraft_massflux.py
ZOOM = 11
W_UP = 1  # m s-1
P_CORES = [300, 500, 700]  # hPa
D_MAX = 40  # km
BIN = 0.25  # km
EDGES = np.arange(0, D_MAX + BIN / 2, BIN)
MID = (EDGES[:-1] + EDGES[1:]) / 2
SMOOTH = 5  # km, running mean removed to get the rings
RING_RANGE = (14, 34)  # km
CACHE_DIR = "/work/mh0731/m301049/hackathon/test_w_ringing"
RECOMPUTE = False
TROPICS = lat_band(ZOOM, LAT_MAX)
NB = None  # edge neighbours of the tropical cells, set before the fork


# %% composites by distance to the nearest core (cached per snapshot)
def cache_files(name, time):
    tag = f"{CACHE_DIR}/{name}_{time:%Y%m%dT%H}"
    return f"{tag}_levels.csv", f"{tag}_dynamics.csv"


def w_tropics(name, time):
    """w (m s-1) of the tropical zoom-11 cells on all levels between 100 and 1000 hPa,
    (pressure, cell) float32, and the pressure levels (hPa)."""
    sim = SIMS[name]
    ds = open_3d(name).sel(time=time, pressure=slice(100, 1000))
    p = ds.pressure.values
    w = np.empty((p.size, TROPICS.sum()), "f4")
    with dask.config.set(scheduler="threads", num_workers=8):
        if sim["var"] != "w":
            x = ds[sim["var"]].values  # hsc0021 chunks hold all levels
            for k in range(p.size):
                w[k] = x[k][TROPICS]
        else:  # IFS omega, level by level
            for k, pk in enumerate(p):
                lev = ds.isel(pressure=k)
                om, t, q = (lev[v].values[TROPICS].astype("f8") for v in (sim["var"], sim["t"], sim["q"]))
                w[k] = -om / (air_density(pk, t, q) * G)
    return w, p


def snapshot(task):
    """Bin sums of w on all levels and of the dynamics at the core level, for each P_CORE."""
    name, time = task
    nside = hp.order2nside(ZOOM)
    trop = np.flatnonzero(TROPICS)
    w, p = w_tropics(name, time)
    ds = open_3d(name).sel(time=time)
    nbin = EDGES.size - 1
    levels, dynamics = [], []
    for pc in P_CORES:
        up = grow_objects(w[np.flatnonzero(p == pc)[0]] > W_UP, NB)
        core, other = trop[up], trop[~up]
        chord, nearest = cKDTree(np.array(hp.pix2vec(nside, core, nest=True)).T).query(
            np.array(hp.pix2vec(nside, other, nest=True)).T,
            distance_upper_bound=2 * np.sin(D_MAX / (2 * EARTH_RADIUS / 1e3)))
        near = np.isfinite(chord)
        b = np.digitize(2 * EARTH_RADIUS / 1e3 * np.arcsin(chord[near] / 2), EDGES) - 1
        i_other = np.flatnonzero(~up)[near]  # positions in the tropical cells
        for k, pk in enumerate(p):
            wk = w[k, i_other].astype("f8")
            ok = np.isfinite(wk)
            levels.append(pd.DataFrame(dict(p_core=pc, pressure=pk, bin=np.arange(nbin),
                                            n=np.bincount(b[ok], minlength=nbin),
                                            w=np.bincount(b[ok], wk[ok], nbin))))
        # divergence and vorticity at the core level, at the near cells and the cores
        at_other = other[near]
        at = np.union1d(at_other, core)
        nb = hp.get_all_neighbours(nside, at, nest=True)
        cells = np.union1d(at, nb[nb >= 0])
        with dask.config.set(scheduler="threads", num_workers=8):
            u, v = (ds[x].sel(pressure=pc).values[cells].astype("f8") for x in WIND[name])
        zeta = vorticity(u, v, cells, ZOOM, at)
        delta = divergence(u, v, cells, ZOOM, at)
        j_other, j_core = np.searchsorted(at, at_other), np.searchsorted(at, core)
        sign = np.sign(zeta[j_core])[nearest[near]]
        k_core = np.flatnonzero(p == pc)[0]
        out = dict(p_core=pc, bin=np.arange(nbin), n=np.bincount(b, minlength=nbin))
        for key, x in (("w", w[k_core, i_other].astype("f8")), ("div", delta[j_other]),
                       ("zeta_signed", zeta[j_other] * sign), ("zeta2", zeta[j_other] ** 2)):
            out[key] = np.bincount(b, x, nbin)
        out["zeta_core_rms"] = np.sqrt(np.mean(zeta[j_core] ** 2))
        out["core_fraction"] = up.mean()
        dynamics.append(pd.DataFrame(out))
    f_lev, f_dyn = cache_files(name, time)
    pd.concat(levels).to_csv(f_lev, index=False)
    pd.concat(dynamics).to_csv(f_dyn, index=False)
    return task


os.makedirs(CACHE_DIR, exist_ok=True)
todo = [(n, t) for n in RUNS for t in SNAPSHOTS
        if RECOMPUTE or not all(os.path.exists(f) for f in cache_files(n, t))]
if todo:
    NB = edge_neighbours(np.flatnonzero(TROPICS), ZOOM)  # ~2 GB, inherited by the workers
    fork = mp.get_context("fork")
    for name in RUNS:
        tasks = [x for x in todo if x[0] == name]
        if not tasks:
            continue
        t0 = timer.time()
        with ProcessPoolExecutor(len(tasks), mp_context=fork, initializer=reset_after_fork) as ex:
            list(ex.map(snapshot, tasks))
        print(f"{name}: {len(tasks)} snapshots in {timer.time() - t0:.0f} s", flush=True)
    NB = None


def load(kind):
    i = 0 if kind == "levels" else 1
    return pd.concat([pd.read_csv(cache_files(n, t)[i]).assign(run=n, time=t)
                      for n in RUNS for t in SNAPSHOTS])


LEVELS, DYNAMICS = load("levels"), load("dynamics")
print("core fraction of the tropical cells / %:")
print((100 * DYNAMICS.groupby(["run", "p_core"]).core_fraction.first().unstack()).round(2))


# %% ring statistics
def rings(profile):
    """``profile`` (per bin, NaN where empty) minus its running mean over SMOOTH km."""
    x = np.asarray(profile, float)
    ok = np.isfinite(x)
    x = np.interp(MID, MID[ok], x[ok])
    return x - uniform_filter1d(x, round(SMOOTH / BIN) | 1, mode="nearest")


IN_RANGE = (MID >= RING_RANGE[0]) & (MID <= RING_RANGE[1])


def period(anomaly):
    """Lag (km) and value of the largest autocorrelation beyond 2.5 km within RING_RANGE."""
    a = anomaly[IN_RANGE]
    lags = np.arange(round(2.5 / BIN), a.size // 2)
    ac = np.array([np.corrcoef(a[:-L], a[L:])[0, 1] for L in lags])
    return lags[ac.argmax()] * BIN, ac.max()


def pooled(df, keys, cols):
    s = df.groupby(keys + ["bin"])[["n"] + cols].sum()
    for c in cols:
        s[c] = s[c] / s.n.where(s.n > 0)
    return s.drop(columns="n").reindex(pd.MultiIndex.from_product(
        [*(s.index.levels[i] for i in range(len(keys))), range(MID.size)], names=keys + ["bin"]))


stats = []
for (name, pc), s in pooled(DYNAMICS, ["run", "p_core"], ["w", "div", "zeta_signed", "zeta2"]).groupby(level=[0, 1]):
    s = s.assign(zeta_rms=np.sqrt(s.zeta2))
    a = {c: rings(s[c]) for c in ("w", "div", "zeta_signed", "zeta_rms")}
    lag, ac = period(a["w"])
    stats.append(dict(run=SIMS[name]["label"], p_core=pc, period_km=lag, autocorr=ac,
                      amp_mm_s=1e3 * a["w"][IN_RANGE].std(),
                      **{f"corr_{c}": np.corrcoef(a["w"][IN_RANGE], a[c][IN_RANGE])[0, 1]
                         for c in ("div", "zeta_signed", "zeta_rms")}))
print(f"rings of w at the core level ({RING_RANGE[0]}-{RING_RANGE[1]} km) and their "
      "correlation with the rings of divergence and vorticity:")
print(pd.DataFrame(stats).round(2).to_string(index=False))


# %% plot 1: w, divergence and vorticity at the core level (cores at 500 hPa)
P_SHOW = 500
VARS = [("w", 1, "w / m s$^{-1}$", "w"),
        ("div", 1e4, "divergence / 10$^{-4}$ s$^{-1}$", "divergence"),
        ("zeta_signed", 1e4, "ζ · sign(ζ$_{core}$) / 10$^{-4}$ s$^{-1}$", "vorticity, sign of the nearest core"),
        ("zeta_rms", 1e4, "rms ζ / 10$^{-4}$ s$^{-1}$", "rms vorticity")]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), layout="constrained")
dyn = DYNAMICS[DYNAMICS.p_core == P_SHOW]
for name in RUNS:
    d = dyn[dyn.run == name]
    for keys, lw, alpha, label in [(["time"], 0.5, 0.5, None), ([], 1.8, 1, SIMS[name]["label"])]:
        s = pooled(d.assign(one=0), keys or ["one"], ["w", "div", "zeta_signed", "zeta2"])
        for _, g in s.groupby(level=0):
            g = g.droplevel(0)
            for ax, (v, f, _, _) in zip(axes, VARS):
                y = np.sqrt(g.zeta2) if v == "zeta_rms" else g[v]
                ax.plot(MID, y * f, color=COLORS[name], lw=lw, alpha=alpha, label=label)
            label = None
    axes[3].axhline(1e4 * d.groupby("time").zeta_core_rms.first().mean(), color=COLORS[name], ls=":", lw=1)
for ax, (_, _, ylabel, title) in zip(axes, VARS):
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set(xlabel=f"distance to the nearest $w_{{{P_SHOW}}}$ core / km", ylabel=ylabel, title=title, xlim=(2.5, 30))
    despine(ax)
axes[0].legend(frameon=False)
axes[3].text(0.98, 0.98, "dotted: rms ζ in the cores", transform=axes[3].transAxes, ha="right", va="top", fontsize=8)
fig.suptitle(f"Non-updraft tropical cells at {P_SHOW} hPa by distance to the nearest core (w > {W_UP} m s$^{{-1}}$ "
             f"plus enclosed cells), {BIN} km bins, {len(SNAPSHOTS)} snapshots (thin: each, thick: pooled)", fontsize=9)
savefig(fig, "updraft_contribution/test_ringing/test_w_ringing_dynamics.png")


# %% plot 2: rings of w on all levels, for cores defined at P_CORES
fig, axes = plt.subplots(len(P_CORES), 3, figsize=(15, 3.7 * len(P_CORES)), layout="constrained",
                         gridspec_kw=dict(width_ratios=[1, 1, 0.7]))
lev = pooled(LEVELS, ["run", "p_core", "pressure"], ["w"])
X0 = 12  # km, nearer bins: few discrete distances
for i, pc in enumerate(P_CORES):
    for j, name in enumerate(RUNS):
        W = lev.loc[(name, pc)].w.unstack("bin")
        p = W.index.values
        A = np.array([rings(r) for r in W.values])
        ax = axes[i, j]
        m = ax.pcolormesh(MID[MID >= X0], p, A[:, MID >= X0], cmap="RdBu_r", vmin=-0.012, vmax=0.012,
                          shading="nearest")
        ax.axhline(pc, color="k", ls="--", lw=1)
        ax.set(ylim=(1000, 100), title=f"{SIMS[name]['label']}, cores at {pc} hPa",
               xlabel=f"distance to the nearest $w_{{{pc}}}$ core / km", ylabel="pressure / hPa")
        axes[i, 2].plot(1e3 * A[:, IN_RANGE].std(1), p, color=COLORS[name], label=SIMS[name]["label"])
    axes[i, 2].axhline(pc, color="k", ls="--", lw=1)
    axes[i, 2].set(ylim=(1000, 100), ylabel="pressure / hPa", title=f"cores at {pc} hPa",
                   xlabel=f"ring amplitude (std over {RING_RANGE[0]}–{RING_RANGE[1]} km) / mm s$^{{-1}}$")
    axes[i, 2].legend(frameon=False, fontsize=8)
    despine(axes[i, 2])
fig.colorbar(m, ax=axes[:, :2], label=f"w minus its {SMOOTH} km running mean / m s$^{{-1}}$", shrink=0.5)
fig.suptitle(f"Rings of w around updraft cores defined at different levels (w > {W_UP} m s$^{{-1}}$ plus enclosed "
             f"cells), non-updraft tropical cells, {BIN} km bins, {len(SNAPSHOTS)} snapshots", fontsize=10)
savefig(fig, "updraft_contribution/test_ringing/test_w_ringing_levels.png")
