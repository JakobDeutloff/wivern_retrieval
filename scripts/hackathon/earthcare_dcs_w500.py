# %% imports
# EarthCARE counterpart of dcs_updraft_massflux.py: how much of the mean vertical
# velocity at ~500 hPa inside deep convective systems (DCS) is carried by convective
# cores, and how w decays away from them. Observations only (the models, sampled like
# EarthCARE, are a later step).
#
# Data (scripts/data_prep/): EarthCARE CPR C-CD (CPR_CD__2A) frames, 2024-12-04 ..
# 2026-12-18 (the Doppler velocities before 2024-12-04 are degraded), and the DCS
# tracked by TOOCAN in MERGIR Tb (scripts/toocan/run_toocan_mergir.sh: hourly, zoom 9,
# the settings of the model runs).
#
# w at ~500 hPa: the CPR profile level nearest Z_500 (5.85 km, ~500 hPa in the tropics,
# above the melting layer), w = sedimentation_velocity_best_estimate -
# doppler_velocity_best_estimate (C-CD counts velocities positive downward; both are
# integrated over 4 km along track x 500 m), only samples with quality_status = 0.
# No density: the mean w of the DCS samples replaces the net mass flux of the models.
#
# Collocation: each profile takes the TOOCAN label of the zoom-9 cell it lies in, at
# the nearest full hour (|dt| <= 30 min; MERGIR is not corrected for parallax, so cold
# cloud can be displaced by ~10-30 km). As in the models, only DCS lying entirely within
# +-LAT_MAX at that hour count.
#
# Cores: samples with w > W_UP (1 m s-1); EarthCARE only sees a curtain, so there is no
# "enclosed cells" step, and distances are along track, to the nearest core in the same
# continuous stretch of track (cores just off the track are not seen, unlike the 2D
# distances of the models).
#
# Steps: (1) per day, the samples of the tropical profiles with their DCS label (cached in
# CACHE_DIR, forked processes, ~10 min in the VS Code session); (2) per DCS overpass, the
# sums of w of its core and other samples, and the non-core DCS samples by distance to
# the nearest core; (3) plots, to plots/updraft_contribution/.
# hackathon3 env (the TOOCAN label store is read in the workers; the parent must not open
# it before the pool forks).
import glob
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.constants import EARTH_RADIUS
from src.hackathon import COLORS, LAT_MAX, SIMS
from src.plotting import despine, savefig

EC_DIR = "/work/mh0731/m301049/obs/earthcare/CPR_CD__2A"
LABELS = "/work/mh0731/m301049/obs/toocan/mergir/TOOCAN_mergir_2024_nside512.zarr"
CACHE_DIR = "/work/mh0731/m301049/hackathon/earthcare_dcs_w500"
PLOT_SUB = "updraft_contribution/"
DAYS = pd.date_range("2024-12-04", "2026-12-18")
Z_500 = 5850  # m, ~500 hPa in the tropics
W_UP = 1  # m s-1, core threshold (as in the models)
ZOOM = 9  # of the TOOCAN labels
GAP = 5  # km: larger gaps between consecutive profiles start a new stretch of track
N_WORKERS = 48
RECOMPUTE = False
os.makedirs(CACHE_DIR, exist_ok=True)


# %% (1) samples at ~500 hPa with their DCS label, per day (cached)
def read_frame(path):
    """Time, lat, lon and w (NaN where invalid) at the level nearest Z_500 of one frame,
    for the profiles within +-LAT_MAX."""
    with xr.open_dataset(path, group="ScienceData", engine="h5netcdf", phony_dims="sort") as ds:
        lat = ds.latitude.values
        keep = np.flatnonzero(np.abs(lat) <= LAT_MAX)
        if keep.size == 0:
            return None
        sl = slice(keep[0], keep[-1] + 1)
        h = ds.height.values[sl]
        k = np.nanargmin(np.abs(np.where(np.isfinite(h), h, np.inf) - Z_500), axis=1)
        i = np.arange(k.size)

        def at(v):
            return ds[v].values[sl][i, k]

        w = at("sedimentation_velocity_best_estimate") - at("doppler_velocity_best_estimate")
        w[at("quality_status") != 0] = np.nan
        return pd.DataFrame({"time": ds.time.values[sl], "lat": lat[sl],
                             "lon": ds.longitude.values[sl], "height": h[i, k], "w": w})


def day_file(day):
    return f"{CACHE_DIR}/samples_{day:%Y%m%d}.parquet"


def day_samples(day):
    """All tropical profiles of one day: time, lat, lon, w, the id of the TOOCAN DCS they
    lie in (0: none, or a DCS not entirely within +-LAT_MAX), stretch of track and
    along-track position (km)."""
    fname = day_file(day)
    if os.path.exists(fname) and not RECOMPUTE:
        return fname
    frames = [read_frame(f) for f in sorted(glob.glob(f"{EC_DIR}/{day:%Y/%m/%d}/*.h5"))]
    frames = [f for f in frames if f is not None]
    if not frames:
        pd.DataFrame(columns=["time", "lat", "lon", "height", "w", "dcs", "stretch", "x"]).to_parquet(fname)
        return fname
    df = pd.concat(frames).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    # along-track position; a jump > GAP km (another orbit) starts a new stretch
    xyz = np.array(hp.ang2vec(df.lon.values, df.lat.values, lonlat=True))
    step = 2 * EARTH_RADIUS / 1e3 * np.arcsin(np.linalg.norm(np.diff(xyz, axis=0), axis=1).clip(0, 2) / 2)
    new = np.append(True, step > GAP)
    df["stretch"] = np.cumsum(new) + day.day_of_year * 10000 + (day.year % 100) * 10_000_000
    df["x"] = np.append(0, np.where(new[1:], 0, step)).cumsum()
    df["x"] -= df.groupby("stretch").x.transform("min")
    # TOOCAN label at the nearest full hour
    cell = hp.ang2pix(2**ZOOM, df.lon.values, df.lat.values, nest=True, lonlat=True)
    hour = df.time.dt.round("h")
    lab = xr.open_zarr(LABELS)
    pos = np.full(12 * 4**ZOOM, -1)
    pos[lab.healpix_index.values] = np.arange(lab.sizes["healpix_index"])
    band = np.abs(lab.lat.values) <= LAT_MAX
    df["dcs"] = 0
    for t in hour.unique():
        if t not in lab.indexes["time"]:
            continue
        ids = lab.DCS_number.sel(time=t).values
        # DCS entirely within the band at that hour
        n_all = np.bincount(ids, minlength=ids.max() + 1)
        n_band = np.bincount(ids[band], minlength=ids.max() + 1)
        inside = n_band == n_all
        sel = (hour == t).values & (pos[cell] >= 0)
        d = ids[pos[cell[sel]]]
        df.loc[sel, "dcs"] = np.where(inside[d], d, 0)
    df.to_parquet(fname)
    return fname


if __name__ == "__main__" and (RECOMPUTE or not all(os.path.exists(day_file(d)) for d in DAYS)):
    todo = [d for d in DAYS if RECOMPUTE or not os.path.exists(day_file(d))]
    print(f"step 1: {len(todo)} days")
    with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("fork")) as ex:
        for n, _ in enumerate(ex.map(day_samples, todo), 1):
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} days", flush=True)

# only the samples with valid w (the cores and distances are defined on them)
n_prof, parts = 0, []
for d in DAYS:
    df = pd.read_parquet(day_file(d))
    n_prof += len(df)
    if len(df):  # days without frames have empty files
        parts.append(df[df.w.notna()])
valid = pd.concat(parts, ignore_index=True)
valid["month"] = valid.time.dt.to_period("M")
print(f"{n_prof} tropical profiles, {len(valid)} with valid w at ~500 hPa "
      f"(median height {valid.height.median():.0f} m), {(valid.dcs > 0).mean():.1%} of these in DCS")

# %% (2) cores, per DCS overpass sums and the distance of the other DCS samples to the cores
valid = valid.assign(core=valid.w > W_UP)


def distance_to_core(df):
    """Along-track distance (km) of each sample to the nearest core sample of the same
    stretch of track (inf if the stretch has no core)."""
    key = df.stretch.values * 1e5 + df.x.values  # x < 1e5 km: sorted positions per stretch
    core = df.core.values
    kc, sc = key[core], df.stretch.values[core]
    order = np.argsort(kc)
    kc, sc = kc[order], sc[order]
    d = np.full(key.size, np.inf)
    if kc.size:
        j = np.searchsorted(kc, key)
        for jj in (np.clip(j - 1, 0, kc.size - 1), np.clip(j, 0, kc.size - 1)):
            same = sc[jj] == df.stretch.values
            d = np.where(same, np.minimum(d, np.abs(key - kc[jj])), d)
    return d


valid["dist"] = distance_to_core(valid)
valid["w_core"] = valid.w.where(valid.core, 0.0)
in_dcs = valid[valid.dcs > 0]
# one overpass: the samples of one DCS in one stretch of track
over = in_dcs.groupby(["dcs", "stretch"]).agg(
    month=("month", "first"), n=("w", "size"), n_core=("core", "sum"), sum_w=("w", "sum"),
    sum_core=("w_core", "sum"))
over["sum_other"] = over.sum_w - over.sum_core
print(f"{len(over)} DCS overpasses ({over.index.get_level_values('dcs').nunique()} DCS), "
      f"{over.n.sum()} samples, cores {over.n_core.sum() / over.n.sum():.1%} of them")

# %% bootstrap of the ratio of sums (as in dcs_updraft_massflux.py)
N_BOOT = 1000
rng = np.random.default_rng(0)


def boot_ratio(num, den):
    """Ratio of sums and the 16th and 84th percentiles of its bootstrap distribution
    (resampling the overpasses with replacement)."""
    idx = rng.integers(0, num.size, (N_BOOT, num.size))
    return num.sum() / den.sum(), *np.percentile(num[idx].sum(1) / den[idx].sum(1), [16, 84])


C_EC = "k"
TITLE = (f"EarthCARE CPR (C-CD) in tropical TOOCAN DCS from MERGIR ({LAT_MAX}°S–{LAT_MAX}°N), "
         f"{DAYS[0]:%Y-%m-%d} – {DAYS[-1]:%Y-%m-%d}, w at {Z_500 / 1e3:.2f} km (~500 hPa, 4 km along-track "
         f"average); cores: w > {W_UP} m s$^{{-1}}$")

# %% plot: share of the mean DCS w from the cores and the rest
# Left: ratio of sums over all overpasses (bootstrap as above). Right: mean w of all DCS
# samples, and the contributions of the core and other samples to it (their sum of w over
# the number of all DCS samples), mean over the months with the std between months.
fig, (ax_s, ax_f) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for j, part in enumerate(("sum_core", "sum_other")):
    share, p16, p84 = boot_ratio(over[part].values, over.sum_w.values)
    ax_s.bar(j, share, 0.5, color=C_EC, alpha=1 if j == 0 else 0.5,
             yerr=[[share - p16], [p84 - share]], capsize=3)
    ax_s.text(j, max(share, 0) + 0.04, f"{share:.0%}", ha="center", fontsize=8)
monthly = over.groupby("month")[["sum_w", "sum_core", "sum_other"]].sum().div(over.groupby("month").n.sum(), axis=0)
for j, (part, lab) in enumerate((("sum_w", "all DCS"), ("sum_core", "cores"), ("sum_other", "rest of the DCS"))):
    ax_f.bar(j, monthly[part].mean(), 0.5, color=C_EC, alpha=[1, 1, 0.5][j], yerr=monthly[part].std(), capsize=3)
print("mean w of the DCS samples / m s-1 (mean, std over months): "
      + ", ".join(f"{c} {monthly[c].mean():.3f} ± {monthly[c].std():.3f}" for c in monthly))
for ax in (ax_s, ax_f):
    ax.axhline(0, color="0.4", lw=0.6)
    despine(ax)
ax_s.axhline(1, color="0.6", lw=0.6, ls=":")
ax_s.set(xticks=[0, 1], xticklabels=["cores", "rest of the DCS"], ylabel="share of the mean DCS w",
         title=f"Share of the mean w (cores: {over.n_core.sum() / over.n.sum():.1%} of the samples)")
ax_f.set(xticks=[0, 1, 2], xticklabels=["all DCS", "cores", "rest of the DCS"],
         ylabel="contribution to the mean DCS w / m s$^{-1}$", title="Mean w of the DCS samples")
fig.suptitle(TITLE + f".\n{len(over)} overpasses. Left: ratio of sums over all overpasses, error bars: "
             f"16th–84th percentile of {N_BOOT} bootstrap resamples. Right: mean ± std over the months", fontsize=8)
savefig(fig, f"{PLOT_SUB}earthcare_dcs_core_share_w500.png")

# %% plot: w of the non-core DCS samples against the distance to the nearest core
# Mean w per distance bin (band: std of the bin mean between months), with ICON and IFS.
MODEL_DIST = "/work/mh0731/m301049/hackathon/dcs_updraft_massflux/dcs_other_flux_by_distance_p500_w1_enclosed.csv"
DIST_EDGES = np.concatenate([np.arange(0, 20, 1), np.arange(20, 50, 2.5), np.arange(50, 201, 10)])
other = in_dcs[~in_dcs.core].copy()
other["bin"] = np.digitize(other.dist, DIST_EDGES) - 1  # last bin: beyond DIST_EDGES[-1] (incl. no core)
tot = other.groupby("bin").w.agg(["sum", "size"])
lo, hi = DIST_EDGES, np.append(DIST_EDGES[1:], np.inf)
mean_w = (tot["sum"] / tot["size"]).reindex(range(DIST_EDGES.size)).astype(float)
std_m = other.groupby(["bin", "month"]).w.mean().groupby("bin").std().reindex(range(DIST_EDGES.size)).astype(float)
finite = np.isfinite(hi)
mid = ((lo + hi) / 2)[finite]
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.plot(mid, mean_w[finite], "o-", color=C_EC, ms=3, lw=1.3, label="EarthCARE (along track, 4 km averages)")
ax.fill_between(mid, (mean_w - std_m)[finite], (mean_w + std_m)[finite], color=C_EC, alpha=0.15, lw=0)
# models (dcs_updraft_massflux.py, zoom 11, 7 snapshots): w500 of the non-updraft DCS cells
# by the 2D distance to the nearest updraft (w500 > 1 m s-1 plus enclosed cells; zoom-11
# cell centres are >= ~2.5 km apart, so the first model bin is empty); band: std between
# snapshots
model = pd.read_csv(MODEL_DIST)
for name, g in model.groupby("run", sort=False):
    tot_m = g.groupby("bin")[["n_cells", "sum_w"]].sum()
    d_lo, d_hi = g.groupby("bin").d_lo.first(), g.groupby("bin").d_hi.first()
    w_m = tot_m.sum_w / tot_m.n_cells
    std_s = (g.sum_w / g.n_cells).groupby(g.bin).std()
    fin = np.isfinite(d_hi)
    ax.plot(((d_lo + d_hi) / 2)[fin], w_m[fin], "o-", color=COLORS[name], ms=2.5, lw=1.2,
            label=f"{SIMS[name]['label']} (2D, zoom 11)")
    ax.fill_between(((d_lo + d_hi) / 2)[fin], (w_m - std_s)[fin], (w_m + std_s)[fin],
                    color=COLORS[name], alpha=0.15, lw=0)
ax.axhline(0, color="0.4", lw=0.6)
ax.set(xlabel="distance to the nearest core / km", ylabel="mean $w_{500}$ / m s$^{-1}$",
       title="DCS outside the cores: mean $w_{500}$", xlim=(0, DIST_EDGES[-1]))
ax.legend(frameon=False, fontsize=8)
despine(ax)
print(f"EarthCARE, beyond {DIST_EDGES[-1]:.0f} km or no core: {mean_w.iloc[-1]:.3f} m s-1")
fig.suptitle("EarthCARE CPR (C-CD) in tropical TOOCAN DCS from MERGIR "
             f"({LAT_MAX}°S–{LAT_MAX}°N), {DAYS[0]:%Y-%m-%d} – {DAYS[-1]:%Y-%m-%d}, w at {Z_500 / 1e3:.2f} km "
             f"(~500 hPa, 4 km along-track average);\ncores: w > {W_UP} m s$^{{-1}}$; DCS samples outside cores by "
             "the along-track distance to the nearest core (same stretch of track); band: std between months.\n"
             "ICON, IFS (dcs_updraft_massflux.py): zoom 11, 7 snapshots, 2D distance to updrafts "
             "(w500 > 1 m s$^{-1}$ plus enclosed cells); band: std between snapshots", fontsize=7)
savefig(fig, f"{PLOT_SUB}earthcare_dcs_w500_distance.png")

# %%
