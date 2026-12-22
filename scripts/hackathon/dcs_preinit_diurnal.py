# %% imports
# Diurnal sampling of the pre-initiation composites (dcs_preinit_w850.py), from the
# database of toocan_preinit.py; ICON (hsc0021) and IFS.
#   1. Diurnal cycle of DCS initiation in local solar time (UTC + lon / 15 h), over
#      land and ocean, all DCS initiated within +-LAT_MAX and not touching the
#      domain edge, 2020-03 .. 2021-02.
#   2. Local solar time of the composite samples (the 7 SNAPSHOTS) against the time
#      relative to initiation: each lag bin of the composite samples
#      local time = initiation local time + lag, so with a peaked initiation cycle
#      the lag axis is also a local-time axis.
# Land: src.healpix_tools.land_mask at the zoom-9 initiation cell. IFS initiation hours label an hourly-mean OLR (ending at the label).
# Seconds, hackathon3 env.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES
from src.healpix_tools import land_mask
from src.plotting import PLOT_DIR, despine, savefig

RUNS = ["hsc0021", "ifs_tco3999_rcbmf"]
SNAPSHOTS = TIMES[::11]  # as in dcs_preinit_w850.py
PREINIT_DIR = "/work/mh0731/m301049/hackathon/toocan_preinit"
PLOT_SUB = "dcs_preinit/"
os.makedirs(f"{PLOT_DIR}/{PLOT_SUB}", exist_ok=True)


def local_hour(hours_utc, lon):
    """Local solar time (h, 0 .. 24) from UTC (hours since any midnight) and longitude."""
    return (hours_utc + lon / 15) % 24


LAND = land_mask(9)
data = {}
for name in RUNS:
    with xr.open_dataset(f"{PREINIT_DIR}/{name}_preinit.nc") as ds:
        ds = ds.load()
    keep = (np.abs(ds.lat_init.values) <= LAT_MAX) & ~ds.edge.values
    lon = ds.lon_init.values.astype("f8")
    t_init = ds.time_init.values.astype("datetime64[h]").astype(np.int64)
    s_dcs = ds.sample_dcs.values
    s_in = np.isin(ds.sample_time.values, SNAPSHOTS.values) & keep[s_dcs]
    data[name] = dict(
        lt_init=local_hour(t_init[keep], lon[keep]), land=LAND[ds.cell_init_z9.values[keep]],
        s_lag=ds.sample_lag.values[s_in].astype(int),
        s_lt=local_hour(ds.sample_time.values[s_in].astype("datetime64[h]").astype(np.int64),
                        lon[s_dcs[s_in]]),
        s_land=LAND[ds.cell_init_z9.values[s_dcs[s_in]]])
    d = data[name]
    print(f"{SIMS[name]['label']}: {d['land'].size} DCS, {d['land'].mean():.0%} over land; "
          f"composite samples {d['s_lag'].size}, {d['s_land'].mean():.0%} over land")

# %% plot 1: diurnal cycle of DCS initiation (local solar time), land and ocean
EDGES = np.arange(25)
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
for name in RUNS:
    d, c, lab = data[name], COLORS[name], SIMS[name]["label"]
    for sel, ls, where in ((d["land"], "-", "land"), (~d["land"], "--", "ocean")):
        h = np.histogram(d["lt_init"][sel], EDGES)[0]
        ax.stairs(h / h.sum() * 100, EDGES, color=c, ls=ls, lw=1.5,
                  label=f"{lab}, {where} ({sel.mean():.0%})")
ax.set(xlim=(0, 24), xticks=range(0, 25, 3), xlabel="local solar time of initiation / h",
       ylabel="DCS initiations / % per hour", ylim=(0, None),
       title=f"Diurnal cycle of TOOCAN DCS initiation, {LAT_MAX}°S–{LAT_MAX}°N, "
             "2020-03 – 2021-02\n(each curve normalised; share of the DCS in brackets)")
ax.title.set_fontsize(9)
ax.legend(frameon=False, fontsize=8)
despine(ax)
savefig(fig, f"{PLOT_SUB}dcs_initiation_diurnal_cycle.png")

# %% plot 2: local time of the composite samples against the time relative to initiation
LAG_EDGES = np.arange(-24.5, 1)
fig, axes = plt.subplots(2, len(RUNS), figsize=(5 * len(RUNS), 7), sharex=True, sharey=True,
                         layout="constrained")
for j, name in enumerate(RUNS):
    d = data[name]
    for i, (sel, where) in enumerate(((d["s_land"], "land"), (~d["s_land"], "ocean"))):
        ax = axes[i, j]
        h = np.histogram2d(d["s_lag"][sel], d["s_lt"][sel], (LAG_EDGES, EDGES))[0]
        h = h / h.sum(1, keepdims=True) * 100  # % of each lag bin per local hour
        pc = ax.pcolormesh(LAG_EDGES, EDGES, h.T, cmap="Greys", vmin=0, vmax=15)
        ax.set(title=f"{SIMS[name]['label']}, {where} ({sel.sum()} samples)",
               yticks=range(0, 25, 6), xticks=range(-24, 1, 6))
        ax.title.set_fontsize(9)
for ax in axes[-1]:
    ax.set_xlabel("time relative to DCS initiation / h")
for ax in axes[:, 0]:
    ax.set_ylabel("local solar time of the sample / h")
fig.colorbar(pc, ax=axes, label="share of the lag bin / % per hour", shrink=0.6)
fig.suptitle(f"Composite samples of dcs_preinit_w850 ({len(SNAPSHOTS)} snapshots at fixed UTC "
             "hours): local time at the initiation point", fontsize=9)
savefig(fig, f"{PLOT_SUB}dcs_preinit_local_time.png")

# %%
