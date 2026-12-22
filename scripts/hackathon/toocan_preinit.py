# %% imports
# Pre-initiation database of the DCS tracked by TOOCAN (step 1 of the analysis
# of the time before DCS initiation; the composites from the model fields are
# step 2). For ICON (hsc0021) and IFS, all DCS of the tracking files are kept.
# The selection (latitude, domain edge, lifetime, size) is made in step 2.
#
# Per run, one netCDF file in OUT_DIR, separate from the TOOCAN output, with
#   dimension dcs: one entry per DCS, identified by dcs_number (= TOOCAN
#     INT_DCSnumber, the label in the TOOCAN label Zarr, unique within a run):
#     initiation time and point (INT_UTC_timeInit, INT_lonInit/INT_latInit =
#     centre of mass of the 235 K cloud at the first tracked hour), the HEALPix
#     cells of that point (zoom 11 and 9, nested), lifetime, maximum 235 K area
#     and whether the DCS touches the tracking-domain edge.
#   dimension sample: one entry per (DCS, time) at which the fields are read
#     at the initiation point: all 3D output steps (every SAMPLE_FREQ, the
#     6-hourly hsc0021 steps, also used for IFS so that both runs are sampled
#     alike) from LAG_MIN to LAG_MAX hours relative to the initiation.
#     sample_dcs is the index along dcs, so each sample belongs to exactly one DCS.
#
# The point is a fixed location: the composite discs are centred on it at all
# lags. TOOCAN times are full hours (IFS: OLR is the mean over the hour ending
# at the label). Takes ~2 min (reading the tracking files), "hackathon3" env.
import os
import sys

import healpy as hp
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import toocan_tracks
from src.hackathon import SIMS

RUNS = ["hsc0021", "ifs_tco3999_rcbmf"]
OUT_DIR = "/work/mh0731/m301049/hackathon/toocan_preinit"
LAG_MIN, LAG_MAX = -24, 0  # h, relative to the initiation
SAMPLE_FREQ = 6  # h, 3D output steps of hsc0021 (00, 06, 12, 18 UTC)
RECOMPUTE = False

TRACK_VARS = ("INT_DCSnumber", "INT_UTC_timeInit", "INT_lonInit", "INT_latInit",
              "INT_duration", "INT_surfmaxkm2_235K", "INT_DCS_qualitycontrol")


def out_file(name):
    return f"{OUT_DIR}/{name}_preinit.nc"


def samples(t_init):
    """Indices of the DCS and times of all SAMPLE_FREQ steps within
    [t_init + LAG_MIN, t_init + LAG_MAX] (t_init in whole hours since 1970)."""
    first = -((-(t_init + LAG_MIN)) // SAMPLE_FREQ) * SAMPLE_FREQ  # ceil to a step
    n_max = (LAG_MAX - LAG_MIN) // SAMPLE_FREQ + 1
    t = first[:, None] + SAMPLE_FREQ * np.arange(n_max)[None, :]
    ok = t <= (t_init + LAG_MAX)[:, None]
    idx = np.broadcast_to(np.arange(t_init.size)[:, None], t.shape)
    return idx[ok], t[ok]


def build(name):
    tr = toocan_tracks(name, TRACK_VARS)
    order = np.argsort(tr.INT_DCSnumber.values)
    tr = tr.isel(DCS=order)
    lon, lat = tr.INT_lonInit.values, tr.INT_latInit.values
    t_init = tr.INT_UTC_timeInit.values.astype("datetime64[h]").astype(np.int64)
    idx, t = samples(t_init)
    lag = (t - t_init[idx]).astype(np.int8)
    hours = "hours since 1970-01-01"
    ds = xr.Dataset(
        {
            "dcs_number": ("dcs", tr.INT_DCSnumber.values.astype(np.int32),
                           {"long_name": "TOOCAN INT_DCSnumber (label in the TOOCAN label Zarr)"}),
            "time_init": ("dcs", t_init.astype(np.int32),
                          {"units": hours, "long_name": "INT_UTC_timeInit"}),
            "lon_init": ("dcs", lon.astype(np.float32), {"units": "degrees_east",
                         "long_name": "INT_lonInit (235 K centre of mass at initiation)"}),
            "lat_init": ("dcs", lat.astype(np.float32), {"units": "degrees_north",
                         "long_name": "INT_latInit (235 K centre of mass at initiation)"}),
            "cell_init_z11": ("dcs", hp.ang2pix(hp.order2nside(11), lon, lat, nest=True,
                                                 lonlat=True).astype(np.int32),
                              {"long_name": "HEALPix zoom-11 cell (nested) of the initiation point"}),
            "cell_init_z9": ("dcs", hp.ang2pix(hp.order2nside(9), lon, lat, nest=True,
                                                lonlat=True).astype(np.int32),
                             {"long_name": "HEALPix zoom-9 cell (nested) of the initiation point"}),
            "lifetime": ("dcs", tr.INT_duration.values.astype(np.float32),
                         {"units": "h", "long_name": "INT_duration"}),
            "max_area": ("dcs", tr.INT_surfmaxkm2_235K.values.astype(np.float32),
                         {"units": "km2", "long_name": "INT_surfmaxkm2_235K"}),
            "edge": ("dcs", (tr.INT_DCS_qualitycontrol.values // 100) % 10 == 2,
                     {"long_name": "DCS touches the tracking-domain edge (lifetime and area cut)"}),
            "sample_dcs": ("sample", idx.astype(np.int32),
                           {"long_name": "index of the DCS along dimension dcs"}),
            "sample_time": ("sample", t.astype(np.int32), {"units": hours}),
            "sample_lag": ("sample", lag, {"units": "h",
                           "long_name": "sample_time minus time_init of the DCS"}),
        },
        attrs={"simulation": name, "label": SIMS[name]["label"],
               "description": "Initiation points of the TOOCAN DCS and the 3D output times "
                              f"from {LAG_MIN} to {LAG_MAX} h relative to the initiation "
                              f"(every {SAMPLE_FREQ} h), made by scripts/hackathon/toocan_preinit.py"},
    )
    for v in ("time_init", "sample_time"):  # keep int32 hours on disk
        ds[v].encoding.update(dtype="int32")
    return xr.decode_cf(ds)


# %% build the files
os.makedirs(OUT_DIR, exist_ok=True)
for name in RUNS:
    if RECOMPUTE or not os.path.exists(out_file(name)):
        ds = build(name)
        ds.to_netcdf(out_file(name), encoding={v: {"zlib": True, "complevel": 4}
                                               for v in ds.data_vars})
        print(f"{name}: {ds.sizes['dcs']} DCS, {ds.sizes['sample']} samples", flush=True)

# %% checks: samples per lag, consistency with the TOOCAN labels at initiation
from src.dcs import toocan_labels  # noqa: E402

for name in RUNS:
    ds = xr.open_dataset(out_file(name))
    lags, n = np.unique(ds.sample_lag.values, return_counts=True)
    print(SIMS[name]["label"], dict(zip(lags.tolist(), n.tolist())))
    # the label at the initiation cell should mostly be the DCS itself
    lab = toocan_labels(name)
    pos = pd.Index(lab.healpix_index.values)
    sub = ds.isel(dcs=slice(0, None, 10007))
    hits = 0
    for num, t, cell in zip(sub.dcs_number.values, sub.time_init.values, sub.cell_init_z9.values):
        i = pos.get_indexer([cell])[0]
        hits += i >= 0 and lab.sel(time=t).isel({lab.dims[-1]: i}).values == num
    print(f"  label at the initiation cell = DCS: {hits} of {sub.sizes['dcs']}")

# %%
