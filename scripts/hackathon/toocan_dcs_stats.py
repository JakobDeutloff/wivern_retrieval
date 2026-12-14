# %% imports
# Distributions of the lifetime maximum cold-cloud area (235 K) and of the
# lifetime of the DCS tracked by TOOCAN, for TOOCAN_RUNS (ICON = hsc0021, IFS,
# NICAM), 2020-03-01 .. 2021-03-01, from the TOOCAN tracking files.
#
# DCS: initiated within +-LAT_MAX (TOOCAN tracks 40S-40N) and not touching the
# tracking domain boundary (quality flag, third digit 2), whose area and
# lifetime are cut. TOOCAN keeps DCS of >= 2 time steps (2 h) whose seed is
# >= 625 km2 (minAreaSeed). IFS OLR is an hourly mean, ICON and NICAM OLR
# are snapshots.
#
# Needs the "hackathon3" env; reading the tracking files takes a few minutes
# (cached in TRACK_FILE).
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import toocan_tracks
from src.hackathon import COLORS, LAT_MAX, SIMS, TOOCAN_RUNS
from src.plotting import despine, savefig

TRACK_FILE = "/work/mh0731/m301049/hackathon/toocan_dcs_stats.nc"
RECOMPUTE = False

# %% lifetime properties of the selected DCS (cached in TRACK_FILE)
if RECOMPUTE or not os.path.exists(TRACK_FILE):
    out = {}
    for name in TOOCAN_RUNS:
        tr = toocan_tracks(name)
        edge = (tr.INT_DCS_qualitycontrol.values // 100) % 10 == 2
        keep = (np.abs(tr.INT_latInit.values) <= LAT_MAX) & ~edge
        out[name] = (tr.INT_surfmaxkm2_235K.values[keep], tr.INT_duration.values[keep])
        print(f"{SIMS[name]['label']}: {keep.sum()} of {keep.size} DCS kept ({edge.sum()} at the "
              "domain edge)", flush=True)
    stats = xr.Dataset(
        {f"{v}_{name}": (f"dcs_{name}", out[name][k], {"units": u})
         for name in TOOCAN_RUNS
         for k, (v, u) in enumerate([("max_area", "km2"), ("lifetime", "h")])},
        attrs={"description": f"TOOCAN DCS initiated within |lat| <= {LAT_MAX}, not touching the "
                              "domain boundary: INT_surfmaxkm2_235K and INT_duration"},
    )
    stats.to_netcdf(TRACK_FILE)
stats = xr.open_dataset(TRACK_FILE)

# %% plot: number of DCS, distributions of maximum area (log bins) and lifetime (1 h bins)
area_edges = np.logspace(np.log10(600), np.log10(2e6), 36)  # 10 bins per decade
fig, (ax_n, ax_a, ax_l) = plt.subplots(1, 3, figsize=(12.5, 4), width_ratios=[1, 2.4, 2.4],
                                      layout="constrained")
for i, name in enumerate(TOOCAN_RUNS):
    area, life = stats[f"max_area_{name}"].values, stats[f"lifetime_{name}"].values
    c = COLORS[name]
    lab = SIMS[name]["label"]
    ax_n.bar(i, area.size / 1e6, 0.6, color=c)
    ax_n.text(i, area.size / 1e6, f"{area.size / 1e6:.2f}", ha="center", va="bottom", fontsize=9)
    ax_a.stairs(np.histogram(area, area_edges)[0] / area.size, area_edges, color=c, lw=1.5,
                label=lab + f", median {np.median(area):.0f} km²")
    life_edges = np.arange(1.5, life.max() + 1.5)
    ax_l.stairs(np.histogram(life, life_edges)[0] / life.size, life_edges, color=c, lw=1.5,
                label=lab + f", median {np.median(life):.0f} h")
ax_n.set(xticks=range(len(TOOCAN_RUNS)), xticklabels=[SIMS[n]["label"] for n in TOOCAN_RUNS],
         ylabel="number of DCS (millions)", title="Number of DCS")
despine(ax_n)
ax_a.set(xscale="log", yscale="log", xlabel="maximum 235 K cold-cloud area (km²)",
         ylabel="fraction of DCS per bin", title="Maximum area (10 bins per decade)")
ax_l.set(yscale="log", xlabel="lifetime (h)", ylabel="fraction of DCS per bin",
         title="Lifetime (1 h bins)", xlim=(0, 60))
for ax in (ax_a, ax_l):
    ax.legend(frameon=False, fontsize=8)
    despine(ax)
fig.suptitle(f"DCS tracked by TOOCAN, initiated within {LAT_MAX}°S–{LAT_MAX}°N, "
             "2020-03-01 – 2021-03-01", fontsize=10)
savefig(fig, "toocan_dcs_area_lifetime.png")

# %%
