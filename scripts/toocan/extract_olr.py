"""Hourly OLR of a global hackathon run -> local Zarr (zoom 9) that TOOCAN reads (zarr_url).

    python extract_olr.py <model> <out.zarr> [start] [end]

model: icon | ifs | nicam. start / end default to the common period
2020-03-01T01 .. 2021-03-01T00 (NICAM starts 2020-03-01 00:30).

  ICON  icon_d3hp003       rlut, instantaneous, hourly, zoom 9
  NICAM nicam_gl11         rlut, instantaneous, 30 min (entry "PT1H"), zoom 9:
                           only the full hours are kept
  IFS   ifs_tco3999_rcbmf  ttr (J m-2) accumulated over the hour ending at the
                           time stamp: OLR = -ttr / 3600 is an HOURLY MEAN;
                           zoom 11 averaged over the 16 children -> zoom 9

The store is written in blocks of `block` hours (per model; NICAM chunks hold
20 h, IFS reads 5 GB per 24 h at zoom 11) (time chunks of 1 step, all cells
in one chunk). An existing store is continued after its last time step, so a
killed job can simply be resubmitted.

Needs the "hackathon" env (intake 0.7): /home/m/m301049/.conda/envs/hackathon/bin/python
"""
import os
import sys
import time as clock

import intake
import numpy as np
import pandas as pd
import xarray as xr

CAT_URL = "https://digital-earths-global-hackathon.github.io/catalog/catalog.yaml"
ZOOM = 9
NPIX = 12 * 4**ZOOM

MODELS = {
    "icon": dict(entry="icon_d3hp003", kwargs=dict(time="PT1H", time_method="inst"),
                 var="rlut", zoom=9, factor=1.0, note="instantaneous", block=120),
    "nicam": dict(entry="nicam_gl11", kwargs=dict(time="PT1H"),
                  var="rlut", zoom=9, factor=1.0, note="instantaneous (30-min output, full hours kept)",
                  block=200),
    "ifs": dict(entry="ifs_tco3999_rcbmf", kwargs=dict(time="PT1H"),
                var="ttr", zoom=11, factor=-1 / 3600,
                note="hourly mean over the hour ending at the time stamp, -ttr/3600",
                block=24),
}


def open_olr(model):
    m = MODELS[model]
    cat = intake.open_catalog(CAT_URL)["EU"]
    ds = cat[m["entry"]](**m["kwargs"], zoom=m["zoom"]).to_dask()
    da = ds[m["var"]]
    hdim = next(d for d in da.dims if d != "time")
    assert da.sizes[hdim] == 12 * 4 ** m["zoom"], da.sizes
    return da  # not dask-backed for these entries: index first, then load


def load_block(model, da, times):
    """OLR (W m-2, float32, zoom 9) of the hours ``times``, shape (time, cell)."""
    m = MODELS[model]
    x = da.sel(time=times).values
    if m["zoom"] > ZOOM:  # nested: the children of a pixel are consecutive
        x = x.reshape(len(times), NPIX, 4 ** (m["zoom"] - ZOOM)).mean(-1, dtype="f8")
    return (x * m["factor"]).astype("f4")


def main():
    model, out = sys.argv[1], sys.argv[2]
    start = pd.Timestamp(sys.argv[3] if len(sys.argv) > 3 else "2020-03-01T01")
    end = pd.Timestamp(sys.argv[4] if len(sys.argv) > 4 else "2021-03-01T00")
    times = pd.date_range(start, end, freq="h")
    m = MODELS[model]

    olr = open_olr(model)
    missing = times.difference(pd.DatetimeIndex(olr.time.values))
    assert missing.empty, f"{len(missing)} hours missing in {model}, first {missing[:3]}"

    done = 0
    if os.path.exists(out):
        written = pd.DatetimeIndex(xr.open_zarr(out).time.values)
        assert (written == times[: len(written)]).all(), "store does not match the period"
        done = len(written)
        print(f"{out}: {done} steps already written, continuing at {times[done]}" if done < len(times)
              else f"{out}: complete")

    for i in range(done, len(times), m["block"]):
        t0 = clock.time()
        tb = times[i : i + m["block"]]
        x = load_block(model, olr, tb)
        bad = ~np.isfinite(x)
        assert not bad.any(), f"{bad.sum()} non-finite values in {tb[0]} .. {tb[-1]}"
        assert 40 < x.min() and x.max() < 450, f"OLR range {x.min()} .. {x.max()} W m-2"
        ds = xr.Dataset({"rlut": (("time", "cell"), x)}, coords={"time": tb})
        ds["rlut"].attrs = {"units": "W m-2", "long_name": "TOA outgoing longwave flux",
                            "grid_mapping": "crs", "note": m["note"]}
        if i == 0:
            ds["crs"] = xr.DataArray(0, attrs={"grid_mapping_name": "healpix",
                                               "healpix_nside": 2**ZOOM, "healpix_order": "nest"})
            ds.attrs = {"source": f"{CAT_URL} EU/{m['entry']} {m['kwargs']} zoom={m['zoom']} "
                                  f"var={m['var']}",
                        "history": f"scripts/toocan/extract_olr.py, zoom {ZOOM}"}
            enc = {"rlut": {"chunks": (1, NPIX)}, "time": {"units": "hours since 2020-01-01",
                                                          "dtype": "i8"}}
            ds.to_zarr(out, mode="w", encoding=enc)
        else:
            ds.to_zarr(out, append_dim="time")
        print(f"{tb[0]} .. {tb[-1]}: OLR {x.min():.1f} .. {x.max():.1f} W m-2, "
              f"{clock.time() - t0:.0f} s", flush=True)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
