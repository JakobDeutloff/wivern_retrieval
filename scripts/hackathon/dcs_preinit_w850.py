# %% imports
# Minimal first look at the time before DCS initiation (step 2 of the analysis;
# step 1, the database of initiation points and sample times, is toocan_preinit.py).
# Hypothesis to test: DCS are preconditioned by large-scale ascent, or the
# area-mean ascent before initiation comes from the individual cores that form
# and cluster into the DCS, with subsidence between them.
#
# For ICON (hsc0021) and IFS at zoom 11, the 7 SNAPSHOTS of dcs_updraft_massflux.py:
# at each snapshot, every DCS initiated 0 .. 24 h later contributes the mean w at
# P (850 hPa) over a disc of RADIUS (100 km) around its initiation point (TOOCAN
# 235 K centre of mass at the first tracked hour), split into the part from
# updrafts (w850 > W_UP plus the cells they enclose, grow_objects; also catches
# shallow convection) and the rest. As in earlier studies, no DCS are filtered
# for convection already present in the disc. DCS: initiated within +-LAT_MAX,
# not touching the tracking-domain edge. The disc mean is a plain mean (equal-area
# cells), not mass weighted. IFS: w = -omega / (rho g), hydrostatic.
#
# Per run and snapshot, the disc means of all DCS are cached in CACHE_DIR (one
# forked process per snapshot, ~2 min in the VS Code session, hackathon3 env).
# Uncertainty: 16th-84th percentile of a bootstrap over the DCS in each 1 h lag bin.
import multiprocessing as mp
import os
import sys
import time as timer
from concurrent.futures import ProcessPoolExecutor, as_completed

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.constants import EARTH_RADIUS
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, reset_after_fork, w_snapshot
from src.healpix_tools import edge_neighbours, grow_objects, land_mask, lat_band
from src.plotting import PLOT_DIR, despine, savefig

RUNS = ["hsc0021", "ifs_tco3999_rcbmf"]
ZOOM = 11
SNAPSHOTS = TIMES[::11]  # as in dcs_updrafts.py / dcs_updraft_massflux.py
P = 850  # hPa
W_UP = 1.0  # m s-1, updraft threshold at P
RADIUS = 100.0  # km, initiation area
PREINIT_DIR = "/work/mh0731/m301049/hackathon/toocan_preinit"
CACHE_DIR = "/work/mh0731/m301049/hackathon/dcs_preinit_w850"
PLOT_SUB = "dcs_preinit/"  # subfolder of plots/
N_BOOT = 1000
RECOMPUTE = False

NSIDE = hp.order2nside(ZOOM)
# cells on which the updrafts are found: the tropics plus a margin for the discs
# (100 km = 0.9 deg), so that discs of DCS initiated near +-LAT_MAX lie inside
BAND_CELLS = np.flatnonzero(lat_band(ZOOM, LAT_MAX + 1.5))
TROP = lat_band(ZOOM, LAT_MAX)[BAND_CELLS]  # tropical cells among them
LAND = land_mask(ZOOM)[BAND_CELLS]  # Natural Earth 1:110m land
SURFACES = {"land": LAND, "ocean": ~LAND}


def cache_file(name, time):
    return f"{CACHE_DIR}/{name}_{time:%Y%m%dT%H}.nc"


def dcs_samples(name):
    """Samples of the pre-initiation database at SNAPSHOTS: DCS initiated within
    +-LAT_MAX and not touching the domain edge. DataFrame with dcs_number, lon,
    lat, land (initiation point on land), time (snapshot) and lag (h, <= 0)."""
    with xr.open_dataset(f"{PREINIT_DIR}/{name}_preinit.nc") as ds:
        ds = ds.load()
    i = ds.sample_dcs.values
    df = pd.DataFrame(dict(dcs_number=ds.dcs_number.values[i], lon=ds.lon_init.values[i],
                           lat=ds.lat_init.values[i], edge=ds.edge.values[i],
                           land=land_mask(9)[ds.cell_init_z9.values[i]],
                           time=ds.sample_time.values, lag=ds.sample_lag.values))
    keep = df.time.isin(SNAPSHOTS) & (df.lat.abs() <= LAT_MAX) & ~df.edge
    return df[keep].drop(columns="edge").reset_index(drop=True)


def snapshot_means(task):
    """Disc means of w at P (total, updraft part, rest) and the updraft area
    fraction for all DCS samples of one run and snapshot; tropical mean w (cached)."""
    name, time, df = task
    w = w_snapshot(name, time, P)[BAND_CELLS]
    up = grow_objects(w > W_UP, NB)
    vec = hp.ang2vec(df.lon.values, df.lat.values, lonlat=True)
    out = np.empty((len(df), 4))
    for j, v in enumerate(vec):
        pos = np.searchsorted(BAND_CELLS, hp.query_disc(NSIDE, v, RADIUS * 1e3 / EARTH_RADIUS,
                                                        nest=True))
        wd, ud = w[pos], up[pos]
        out[j] = wd.mean(), (wd * ud).mean(), (wd * ~ud).mean(), ud.mean()
    xr.Dataset(
        {"dcs_number": ("dcs", df.dcs_number.values),
         "lag": ("dcs", df.lag.values, {"units": "h"}),
         "w_mean": ("dcs", out[:, 0], {"units": "m s-1", "long_name": f"disc-mean w{P}"}),
         "w_up": ("dcs", out[:, 1], {"units": "m s-1",
                                     "long_name": "updraft contribution to the disc mean"}),
         "w_rest": ("dcs", out[:, 2], {"units": "m s-1",
                                       "long_name": "contribution of the other cells"}),
         "up_frac": ("dcs", out[:, 3], {"long_name": "updraft area fraction of the disc"}),
         "w_tropics": ((), w[TROP].mean(), {"units": "m s-1",
                                            "long_name": f"mean w{P} within +-{LAT_MAX} deg"}),
         "up_frac_tropics": ((), up[TROP].mean()),
         "land": ("dcs", df.land.values.astype("i1"), {"long_name": "initiation point on land"}),
         **{f"w_tropics_{k}": ((), w[TROP & m].mean(), {"units": "m s-1"}) for k, m in SURFACES.items()},
         **{f"up_frac_tropics_{k}": ((), up[TROP & m].mean()) for k, m in SURFACES.items()}},
        attrs={"simulation": name, "time": str(time), "radius_km": RADIUS,
               "updrafts": f"w{P} > {W_UP:g} m s-1 plus enclosed cells"},
    ).to_netcdf(cache_file(name, time))
    return time


# %% disc means per snapshot (cached)
os.makedirs(CACHE_DIR, exist_ok=True)
fork = mp.get_context("fork")
NB = None
for name in RUNS:
    todo = [t for t in SNAPSHOTS if RECOMPUTE or not os.path.exists(cache_file(name, t))
            or "land" not in xr.open_dataset(cache_file(name, t)).variables]
    if not todo:
        continue
    if NB is None:  # edge neighbours of the band cells (~2 GB), shared with the forked workers
        NB = edge_neighbours(BAND_CELLS, ZOOM)
    df = dcs_samples(name)
    t0 = timer.time()
    with ProcessPoolExecutor(len(todo), mp_context=fork, initializer=reset_after_fork) as ex:
        futs = [ex.submit(snapshot_means, (name, t, df[df.time == t])) for t in todo]
        for f in as_completed(futs):
            print(f"{SIMS[name]['label']} {f.result()}: {timer.time() - t0:.0f} s", flush=True)

# %% composites by lag with bootstrap over the DCS, for all initiation points and
# those on land / over the ocean; keys (run, surface)
LAGS = np.arange(-24, 1)
PARTS = ["w_mean", "w_up", "w_rest", "up_frac"]
SURF_KEYS = ["all", "land", "ocean"]
rng = np.random.default_rng(0)
comp, w_trop, up_trop, n_dcs = {}, {}, {}, {}
for name in RUNS:
    ds = [xr.open_dataset(cache_file(name, t)) for t in SNAPSHOTS]
    d = pd.concat([x[["lag", "land"] + PARTS].to_dataframe() for x in ds], ignore_index=True)
    for surf in SURF_KEYS:
        sfx = "" if surf == "all" else f"_{surf}"
        w_trop[name, surf] = np.mean([x[f"w_tropics{sfx}"].values for x in ds])
        up_trop[name, surf] = np.mean([x[f"up_frac_tropics{sfx}"].values for x in ds])
        ds_s = d if surf == "all" else d[d.land.astype(bool) == (surf == "land")]
        res = np.full((len(PARTS), 3, LAGS.size), np.nan)  # part, (mean, p16, p84), lag
        n = np.zeros(LAGS.size, int)
        for k, lag in enumerate(LAGS):
            x = ds_s.loc[ds_s.lag == lag, PARTS].values
            n[k] = len(x)
            boot = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)  # (N_BOOT, part)
            res[:, 0, k] = x.mean(0)
            res[:, 1:, k] = np.percentile(boot, [16, 84], axis=0).T
        comp[name, surf], n_dcs[name, surf] = res, n
        print(f"{SIMS[name]['label']} {surf}: {n.min()}..{n.max()} DCS per lag bin; tropical "
              f"mean w{P} {w_trop[name, surf] * 100:.2f} cm/s, updraft fraction "
              f"{up_trop[name, surf]:.4f}; disc updraft fraction {res[3, 0, 0]:.4f} (-24 h) .. "
              f"{res[3, 0, -1]:.4f} (0 h)")

# %% plot: disc-mean w at P before initiation, total and from updrafts / other cells
fig, axes = plt.subplots(1, len(RUNS), figsize=(5.5 * len(RUNS), 4), sharey=True,
                         layout="constrained")
styles = {"w_mean": ("k", "-", "total"), "w_up": (None, "-", "updrafts"),
          "w_rest": (None, "--", "other cells")}
for ax, name in zip(axes, RUNS):
    for i, part in enumerate(PARTS[:3]):
        c, ls, lab = styles[part]
        c = c or COLORS[name]
        m, lo, hi = comp[name, "all"][i] * 100  # cm s-1
        ax.plot(LAGS, m, color=c, ls=ls, lw=1.5, label=lab)
        ax.fill_between(LAGS, lo, hi, color=c, alpha=0.2, lw=0)
    ax.axhline(w_trop[name, "all"] * 100, color="0.5", lw=0.8, label="tropical mean")
    ax.axhline(0, color="k", lw=0.4, ls=":")
    ax.set(xlabel="time relative to DCS initiation / h", xlim=(LAGS[0], LAGS[-1]),
           xticks=np.arange(-24, 1, 6),
           title=f"{SIMS[name]['label']} ({n_dcs[name, "all"].min()}–{n_dcs[name, "all"].max()} DCS per hour)")
    despine(ax)
axes[0].set_ylabel(f"mean $w_{{{P}}}$ / cm s$^{{-1}}$")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"$w_{{{P}}}$ averaged over {RADIUS:.0f} km around the DCS initiation point; "
             f"updrafts: $w_{{{P}}}$ > {W_UP:g} m s$^{{-1}}$ plus enclosed cells; "
             f"{len(SNAPSHOTS)} snapshots, DCS initiated within {LAT_MAX}°S–{LAT_MAX}°N; "
             "shading: 16th–84th percentile (bootstrap over DCS)", fontsize=8)
os.makedirs(f"{PLOT_DIR}/{PLOT_SUB}", exist_ok=True)
savefig(fig, f"{PLOT_SUB}dcs_preinit_w{P}.png")

# %% plot: updraft area fraction of the disc before initiation
fig, ax = plt.subplots(figsize=(5.5, 4), layout="constrained")
for name in RUNS:
    c, lab = COLORS[name], SIMS[name]["label"]
    m, lo, hi = comp[name, "all"][3] * 100  # %
    ax.plot(LAGS, m, color=c, lw=1.5, label=f"{lab}, {RADIUS:.0f} km disc")
    ax.fill_between(LAGS, lo, hi, color=c, alpha=0.2, lw=0)
    ax.axhline(up_trop[name, "all"] * 100, color=c, lw=0.8, ls="--", label=f"{lab}, tropical mean")
ax.set(xlabel="time relative to DCS initiation / h", xlim=(LAGS[0], LAGS[-1]),
       xticks=np.arange(-24, 1, 6), ylim=(0, None), ylabel="updraft area fraction / %",
       title=f"Updrafts ($w_{{{P}}}$ > {W_UP:g} m s$^{{-1}}$ plus enclosed cells) within "
             f"{RADIUS:.0f} km\nof the DCS initiation point, {len(SNAPSHOTS)} snapshots; "
             "shading: 16th–84th percentile (bootstrap over DCS)")
ax.title.set_fontsize(8)
ax.legend(frameon=False, fontsize=8)
despine(ax)
savefig(fig, f"{PLOT_SUB}dcs_preinit_updraft_fraction_{P}.png")

# %% plot: as the first plot, split by the initiation point on land / over the ocean
fig, axes = plt.subplots(2, len(RUNS), figsize=(5.5 * len(RUNS), 7.5), sharex=True, sharey=True,
                         layout="constrained")
for j, name in enumerate(RUNS):
    for i, surf in enumerate(["land", "ocean"]):
        ax = axes[i, j]
        for k, part in enumerate(PARTS[:3]):
            c, ls, lab = styles[part]
            c = c or COLORS[name]
            m, lo, hi = comp[name, surf][k] * 100  # cm s-1
            ax.plot(LAGS, m, color=c, ls=ls, lw=1.5, label=lab)
            ax.fill_between(LAGS, lo, hi, color=c, alpha=0.2, lw=0)
        ax.axhline(w_trop[name, surf] * 100, color="0.5", lw=0.8, label=f"tropical mean ({surf})")
        ax.axhline(0, color="k", lw=0.4, ls=":")
        n = n_dcs[name, surf]
        ax.set(xlim=(LAGS[0], LAGS[-1]), xticks=np.arange(-24, 1, 6),
               title=f"{SIMS[name]['label']}, initiation over {surf} ({n.min()}–{n.max()} DCS per hour)")
        ax.title.set_fontsize(9)
        despine(ax)
        if j == 0:
            ax.set_ylabel(f"mean $w_{{{P}}}$ / cm s$^{{-1}}$")
            ax.legend(frameon=False, fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel("time relative to DCS initiation / h")
fig.suptitle(f"$w_{{{P}}}$ averaged over {RADIUS:.0f} km around the DCS initiation point; "
             f"updrafts: $w_{{{P}}}$ > {W_UP:g} m s$^{{-1}}$ plus enclosed cells; "
             f"{len(SNAPSHOTS)} snapshots; shading: 16th–84th percentile (bootstrap over DCS)",
             fontsize=8)
savefig(fig, f"{PLOT_SUB}dcs_preinit_w{P}_land_ocean.png")

# %% plot: updraft area fraction, split by land / ocean
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for ax, surf in zip(axes, ["land", "ocean"]):
    for name in RUNS:
        c, lab = COLORS[name], SIMS[name]["label"]
        m, lo, hi = comp[name, surf][3] * 100  # %
        ax.plot(LAGS, m, color=c, lw=1.5, label=f"{lab}, {RADIUS:.0f} km disc")
        ax.fill_between(LAGS, lo, hi, color=c, alpha=0.2, lw=0)
        ax.axhline(up_trop[name, surf] * 100, color=c, lw=0.8, ls="--",
                   label=f"{lab}, tropical mean ({surf})")
    ax.set(xlabel="time relative to DCS initiation / h", xlim=(LAGS[0], LAGS[-1]),
           xticks=np.arange(-24, 1, 6), ylim=(0, None), title=f"Initiation over {surf}")
    despine(ax)
axes[0].set_ylabel("updraft area fraction / %")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Updrafts ($w_{{{P}}}$ > {W_UP:g} m s$^{{-1}}$ plus enclosed cells) within "
             f"{RADIUS:.0f} km of the DCS initiation point, {len(SNAPSHOTS)} snapshots; "
             "shading: 16th–84th percentile (bootstrap over DCS)", fontsize=8)
savefig(fig, f"{PLOT_SUB}dcs_preinit_updraft_fraction_{P}_land_ocean.png")

# %%
