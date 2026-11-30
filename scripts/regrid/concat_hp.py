# %%
"""Merge all HEALPix files written by the regrid routines into merged_hp.nc.

Run on a compute node, e.g.
    sbatch --account=bu1562 --partition=compute --mem=256G --time=02:00:00 \
        --wrap="/home/m/m301049/.conda/envs/main/bin/python scripts/regrid/concat_hp.py"
"""
import os
import re
from collections import defaultdict
from glob import glob

import xarray as xr
from dask.diagnostics import ProgressBar

path = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
out_name = "merged_hp.nc"

# %% open all regridded files
files = sorted(f for f in glob(path + "*_hp.nc") if os.path.basename(f) != out_name)
print("merging:\n  " + "\n  ".join(os.path.basename(f) for f in files))

streams = defaultdict(list)
for f in files:
    # files are stored contiguously, so chunks={} would give one dask chunk per
    # variable (tens of GB). Read one timestep / level at a time instead.
    with xr.open_dataset(f) as probe:
        dims = probe.dims
    ds = xr.open_dataset(
        f, chunks={d: 1 for d in ("time", "height", "height_2") if d in dims}
    )
    # The vertical grid file names its dims the other way round:
    # there `height` are the 91 half levels and `height_2` the 90 full levels,
    # while in the output files `height` = full (90) and `height_2` = half (91).
    if "zghalf" in ds:
        ds = (
            ds.rename({"height": "tmp"})
            .rename({"height_2": "height"})
            .rename({"tmp": "height_2"})
        )
    # group files of the same output stream (e.g. atm_3d_wind) across days
    key = re.sub(r"_\d{8}T\d{6}Z_hp\.nc$", "", os.path.basename(f))
    streams[key].append(ds)

# concatenate each stream along time (files of one stream cover consecutive days)
datasets = []
for key, dss in streams.items():
    if len(dss) > 1:
        ds = xr.concat(dss, dim="time", data_vars="minimal", coords="minimal",
                       compat="override", combine_attrs="drop_conflicts")
    else:
        ds = dss[0]
    if "time" in ds.dims:
        ds = ds.sortby("time")
        ds = ds.isel(time=~ds.get_index("time").duplicated())
    # 2d output carries singleton height dims (2 m / 10 m) that would clash
    # with the model-level `height`/`height_2` of the 3d output -> squeeze them
    singleton = [d for d in ("height", "height_2") if ds.sizes.get(d) == 1]
    if singleton:
        ds = ds.squeeze(singleton, drop=True)
    datasets.append(ds)

# %% merge and save
# 2d output is half-hourly, 3d output 3-hourly: keep only the common timesteps
# (an outer join on time would pad all 3d fields with NaN at every half hour).
# Select them explicitly instead of join="inner", which would also intersect
# the vertical coordinates. The full-resolution 2d data stays in *_2d_all_*_hp.nc.
common_time = None
for d in datasets:
    if "time" in d.dims:
        t = d.get_index("time")
        common_time = t if common_time is None else common_time.intersection(t)
datasets = [d.sel(time=common_time) if "time" in d.dims else d for d in datasets]
ds = xr.merge(datasets, compat="override", combine_attrs="drop_conflicts")
# one timestep / one level per chunk (~50 MB) to keep memory bounded
ds = ds.chunk({d: 1 for d in ("time", "height", "height_2") if d in ds.dims})
print(ds)

tmp_path = path + out_name + ".tmp"
with ProgressBar():
    ds.to_netcdf(tmp_path)
os.replace(tmp_path, path + out_name)
