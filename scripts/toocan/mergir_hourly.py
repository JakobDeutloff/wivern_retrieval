"""Hourly view of the half-hourly MERGIR Tb store, for TOOCAN with the settings of the model runs.

    python mergir_hourly.py <out.zarr> [--allow-incomplete]

TOOCAN counts its settings in time steps (minLifetime, VolumeImage, overlap) and
takes every step of a store, while the model OLR it tracked is hourly. This builds a
Zarr store of only the full hours of scripts/data_prep/mergir_to_healpix.py's store,
whose chunk files (one per time step) are hard links to the original ones: no data
is copied and no extra space is used. The store is rebuilt from scratch on every
call (a few minutes for ~22 000 links).

Without --allow-incomplete it stops unless every day of the MERGIR period is marked
done, so that the tracking job does not start on a partial store. Hours without data
(slots missing in the archive, or unwritten) are NaN; their number is printed.

Environment: hackathon3 (/home/m/m301049/.conda/envs/hackathon3/bin/python).
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
import xarray as xr

SRC = "/work/mh0731/m301049/obs/mergir/mergir_Tb_PT30M_z9.zarr"
DONE_DIR = "/work/mh0731/m301049/obs/mergir/done"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="hourly store to (re)build")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="build it even if not all days are downloaded (tests)")
    args = ap.parse_args()

    ds = xr.open_zarr(SRC, consolidated=False)
    times = pd.DatetimeIndex(ds.time.values)
    days = pd.date_range(times[0], times[-1], freq="D").normalize()
    done = {f for f in os.listdir(DONE_DIR)}
    missing_days = [d for d in days if f"{d:%Y%m%d}" not in done]
    print(f"{SRC}: {len(times)} slots, {len(days) - len(missing_days)}/{len(days)} days done")
    if missing_days and not args.allow_incomplete:
        raise SystemExit(f"{len(missing_days)} days not downloaded yet, first {missing_days[0].date()}")

    idx = np.flatnonzero(times.minute == 0)
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    # metadata (and the small time and crs arrays) through xarray, Tb chunks as links
    hourly = ds.isel(time=idx)
    hourly.attrs["history"] = hourly.attrs.get("history", "") + \
        "; full hours only, chunks hard-linked (scripts/toocan/mergir_hourly.py)"
    for v in hourly.variables.values():
        v.encoding.pop("chunks", None)
        v.encoding.pop("preferred_chunks", None)
    hourly.to_zarr(args.out, compute=False, consolidated=False, zarr_format=2,
                   encoding={"Tb": {"chunks": (1, ds.sizes["cell"])}})
    # Tb array metadata identical to the source except for the length
    with open(os.path.join(SRC, "Tb", ".zarray")) as f:
        zarray = json.load(f)
    zarray["shape"][0] = len(idx)
    with open(os.path.join(args.out, "Tb", ".zarray"), "w") as f:
        json.dump(zarray, f, indent=2)
    n_link = 0
    for k, i in enumerate(idx):
        src = os.path.join(SRC, "Tb", f"{i}.0")
        if os.path.exists(src):  # all-NaN slots have no chunk file
            os.link(src, os.path.join(args.out, "Tb", f"{k}.0"))
            n_link += 1

    check = xr.open_zarr(args.out, consolidated=False)
    t = pd.DatetimeIndex(check.time.values)
    assert (t.minute == 0).all() and (np.diff(t) == np.timedelta64(1, "h")).all()
    k = len(idx) // 2
    assert np.array_equal(check.Tb.isel(time=k).values, ds.Tb.isel(time=idx[k]).values,
                          equal_nan=True)
    print(f"{args.out}: {len(idx)} hours {t[0]} .. {t[-1]}, {n_link} with data, "
          f"{len(idx) - n_link} without")


if __name__ == "__main__":
    main()
