"""Download the NCEP/CPC merged geostationary IR Tb (GPM_MERGIR) and regrid it to HEALPix zoom 9.

    python mergir_to_healpix.py init                      create the empty store (once)
    python mergir_to_healpix.py run <start> <end> [--keep-raw] [--workers N]
                                                          fill the days start .. end (exclusive)

GPM_MERGIR v1 (NASA GES DISC, https://disc.gsfc.nasa.gov/datasets/GPM_MERGIR_1/summary):
window-channel (~11 um) Tb of the geostationary satellites, inter-calibrated and
corrected for the viewing angle, 4 km, half-hourly, 60S-60N. One file per hour holds
the :00 and :30 slots. This is the observational counterpart of the OLR -> Tb of the
models that TOOCAN tracks (scripts/toocan/), and the same product as IR_IMERG in the
hackathon catalog (which ends in 2022). PERIOD is the EarthCARE period (launch
2024-05-28) up to the last complete MERGIR day when this was written.

Regridding: each 4 km pixel is assigned to the zoom-9 cell (~13 km, nested) that
contains its centre, and the cell value is the mean Tb of its valid pixels (about 10
per cell at the equator). Cells with fewer than half of their pixels valid are NaN, as
are all cells poleward of 60 degrees.

Output: one Zarr store for PERIOD (variable Tb / K, dims time x cell, one chunk per
half-hourly slot, all 12 * 4**9 cells), like the OLR stores of
scripts/toocan/extract_olr.py, so TOOCAN reads it with variable = Tb (olr_to_bt = auto
does not convert, the units are K). `init` writes the full time axis; `run` writes
whole days into it (region writes, so several jobs can fill different periods at
the same time). Slots missing in the archive stay NaN. A finished day gets a marker
file in done/, so a killed job can simply be resubmitted. The raw hourly files
(32 MB each) are deleted after their day is written unless --keep-raw is given.

Authentication: an Earthdata login (https://urs.earthdata.nasa.gov) with the
"NASA GESDISC DATA ARCHIVE" application approved, given either as an entry
"machine urs.earthdata.nasa.gov login <user> password <pw>" in ~/.netrc
or as a token in the environment variable EARTHDATA_TOKEN. GES DISC refuses
connections for a while after too many parallel requests: keep jobs x workers small.

Environment: hackathon3 (/home/m/m301049/.conda/envs/hackathon3/bin/python).
One Slurm job per year on compute (8 h limit; ~75 s per day, so a year takes ~7.5 h:
resubmit if the limit stops it), from scripts/data_prep/:
    PY=/home/m/m301049/.conda/envs/hackathon3/bin/python
    $PY mergir_to_healpix.py init
    for p in "2024-06-01 2025-01-01" "2025-01-01 2026-01-01" "2026-01-01 2026-12-19"; do
        sbatch --job-name=mergir --partition=compute --account=mh0731 --time=08:00:00 \
            --mem=10G --output=logs/mergir_%j.log \
            --wrap="$PY mergir_to_healpix.py run $p"
    done
"""
import argparse
import netrc
import os
import shutil
import time as clock
from concurrent.futures import ThreadPoolExecutor

import healpy as hp
import numpy as np
import pandas as pd
import requests
import xarray as xr

URL = "https://disc2.gesdisc.eosdis.nasa.gov/data/MERGED_IR/GPM_MERGIR.1"
AUTH_HOST = "urs.earthdata.nasa.gov"
OUT_DIR = os.environ.get("MERGIR_DIR", "/work/mh0731/m301049/obs/mergir")
ZOOM = 9
NSIDE = 2**ZOOM
NPIX = hp.nside2npix(NSIDE)
MIN_VALID = 0.5  # minimum fraction of valid 4 km pixels in a cell
TB_RANGE = (150.0, 340.0)  # plausible Tb / K; pixels outside are set to NaN (e.g. a slot of 75 K)
PERIOD = ("2024-06-01", "2026-12-19")  # end exclusive
TIMES = pd.date_range(*PERIOD, freq="30min", inclusive="left")
STORE = os.path.join(OUT_DIR, f"mergir_Tb_PT30M_z{ZOOM}.zarr")
DONE_DIR = os.path.join(OUT_DIR, "done")
TROPICS = np.abs(hp.pix2ang(NSIDE, np.arange(NPIX), nest=True, lonlat=True)[1]) <= 40


# --------------------------------------------------------------------- download
class EarthdataSession(requests.Session):
    """Keeps the credentials on the redirect to and from the Earthdata login."""

    def __init__(self):
        super().__init__()
        token = os.environ.get("EARTHDATA_TOKEN")
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        else:
            creds = netrc.netrc().authenticators(AUTH_HOST)
            if creds is None:
                raise SystemExit(f"no {AUTH_HOST} entry in ~/.netrc and no EARTHDATA_TOKEN")
            self.auth = (creds[0], creds[2])

    def rebuild_auth(self, prepared_request, response):
        old = requests.utils.urlparse(response.request.url).hostname
        new = requests.utils.urlparse(prepared_request.url).hostname
        if old != new and AUTH_HOST not in (old, new):
            prepared_request.headers.pop("Authorization", None)


def raw_path(hour):
    return os.path.join(OUT_DIR, "raw", hour.strftime("%Y/%j"),
                        hour.strftime("merg_%Y%m%d%H_4km-pixel.nc4"))


def download(session, hour, retries=8):
    """Download the file of ``hour`` (skipped if present); returns its path."""
    path = raw_path(hour)
    if os.path.exists(path):
        return path
    url = f"{URL}/{hour:%Y/%j}/{os.path.basename(path)}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(retries):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                if r.status_code == 404:
                    return None  # missing hour in the archive
                r.raise_for_status()
                if "html" in r.headers.get("content-type", ""):
                    raise RuntimeError(f"got a web page instead of data for {url} "
                                       "(Earthdata login or GES DISC authorisation?)")
                with open(path + ".part", "wb") as f:
                    shutil.copyfileobj(r.raw, f, length=1 << 22)
            os.replace(path + ".part", path)
            return path
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            if isinstance(e, requests.HTTPError) and e.response.status_code == 401:
                raise RuntimeError(f"{e}: check the Earthdata login") from e
            wait = 60 * 2**attempt  # 1 min .. 2 h: GES DISC blocks for a while
            print(f"  {os.path.basename(path)}: {type(e).__name__}, retry {attempt + 1} "
                  f"in {wait // 60} min", flush=True)
            clock.sleep(wait)
    raise RuntimeError(f"download failed after {retries} attempts: {url}")


# --------------------------------------------------------------------- regrid
class Regridder:
    """Mean of the lat-lon pixels in each nested HEALPix cell (pixel centres)."""

    def __init__(self, lat, lon):
        self.lat, self.lon = lat, lon
        lon2, lat2 = np.meshgrid(lon, lat)
        self.pix = hp.ang2pix(NSIDE, lon2.ravel(), lat2.ravel(), nest=True, lonlat=True)
        self.n_all = np.bincount(self.pix, minlength=NPIX)

    def check(self, lat, lon):
        assert np.array_equal(lat, self.lat) and np.array_equal(lon, self.lon), \
            "MERGIR grid changed"

    def __call__(self, tb):
        tb = tb.ravel()
        ok = np.isfinite(tb)
        n = np.bincount(self.pix[ok], minlength=NPIX)
        s = np.bincount(self.pix[ok], weights=tb[ok], minlength=NPIX)
        out = np.full(NPIX, np.nan, "f4")
        good = (n > 0) & (n >= MIN_VALID * self.n_all)
        out[good] = s[good] / n[good]
        return out


def read_hour(path):
    """Tb (2, lat, lon) in K, the two times, lat and lon of one hourly file."""
    with xr.open_dataset(path) as ds:
        tb = ds["Tb"].transpose("time", "lat", "lon")
        return tb.values.astype("f4"), ds.time.values, ds.lat.values, ds.lon.values


# --------------------------------------------------------------------- main
def init():
    """Create the store with the full time axis; Tb is NaN until a day is written."""
    if os.path.exists(STORE):
        raise SystemExit(f"{STORE} exists")
    import dask.array as da
    tb = da.full((len(TIMES), NPIX), np.nan, dtype="f4", chunks=(1, NPIX))
    ds = xr.Dataset({"Tb": (("time", "cell"), tb)}, coords={"time": TIMES})
    ds["Tb"].attrs = {"units": "K", "long_name": "IR window brightness temperature",
                      "grid_mapping": "crs",
                      "note": f"mean of the 4 km pixels per cell, NaN if < {MIN_VALID:.0%} valid"}
    ds["crs"] = xr.DataArray(0, attrs={"grid_mapping_name": "healpix",
                                       "healpix_nside": NSIDE, "healpix_order": "nest"})
    ds.attrs = {"source": f"NASA GES DISC GPM_MERGIR v1 ({URL})",
                "history": f"scripts/data_prep/mergir_to_healpix.py, zoom {ZOOM}"}
    enc = {"Tb": {"chunks": (1, NPIX), "_FillValue": np.float32(np.nan)},
           "time": {"units": "minutes since 2024-01-01", "dtype": "i8"}}
    ds.to_zarr(STORE, mode="w", encoding=enc, zarr_format=2, consolidated=True, compute=False)
    os.makedirs(DONE_DIR, exist_ok=True)
    print(f"{STORE}: {len(TIMES)} slots, {TIMES[0]} .. {TIMES[-1]}")


def run(days, workers, keep_raw):
    session = EarthdataSession()
    regrid = None
    for day in days:
        marker = os.path.join(DONE_DIR, f"{day:%Y%m%d}")
        if os.path.exists(marker):
            continue
        t0 = clock.time()
        hours = pd.date_range(day, periods=24, freq="h")
        download(session, hours[0])  # log in once before the parallel requests
        with ThreadPoolExecutor(workers) as ex:
            paths = list(ex.map(lambda h: download(session, h), hours))
        t_dl = clock.time() - t0

        i0 = TIMES.get_loc(day)
        tb = np.full((48, NPIX), np.nan, "f4")
        n_bad = 0
        for path in paths:
            if path is None:
                continue
            x, t, lat, lon = read_hour(path)
            bad = (x < TB_RANGE[0]) | (x > TB_RANGE[1])
            n_bad += bad.sum()
            x[bad] = np.nan
            if regrid is None:
                regrid = Regridder(lat, lon)
            regrid.check(lat, lon)
            t = pd.DatetimeIndex(t).round("30min")  # some files are off by microseconds
            for i, ti in enumerate(TIMES.get_indexer(t) - i0):
                assert 0 <= ti < 48, f"{t[i]} not in {day.date()}"
                tb[ti] = regrid(x[i])
        n_slots = np.isfinite(tb).any(1).sum()
        if n_slots:
            lo, hi = np.nanmin(tb), np.nanmax(tb)
        ds = xr.Dataset({"Tb": (("time", "cell"), tb)})
        ds.to_zarr(STORE, region={"time": slice(i0, i0 + 48)}, consolidated=False)
        open(marker, "w").close()
        if not keep_raw:
            for p in paths:
                if p is not None:
                    os.remove(p)
        print(f"{day.date()}: {n_slots}/48 slots" + (f", Tb {lo:.1f} .. {hi:.1f} K, "
              f"NaN 40S-40N {np.isnan(tb[:, TROPICS]).mean():.2%}" if n_slots else "") +
              (f", {n_bad} pixels outside {TB_RANGE} K set to NaN" if n_bad else "") +
              f", download {t_dl:.0f} s, total {clock.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create the empty store")
    r = sub.add_parser("run", help="fill days start .. end (exclusive)")
    r.add_argument("start", help="first day, e.g. 2024-06-01")
    r.add_argument("end", help="end day (exclusive)")
    r.add_argument("--keep-raw", action="store_true", help="keep the hourly 4 km files")
    r.add_argument("--workers", type=int, default=2, help="parallel downloads")
    args = ap.parse_args()
    if args.cmd == "init":
        init()
    else:
        days = pd.date_range(args.start, args.end, freq="D", inclusive="left")
        assert days[0] >= TIMES[0] and days[-1] + pd.Timedelta("1D") <= TIMES[-1] + pd.Timedelta("30min"), \
            f"days outside PERIOD {PERIOD}"
        run(days, args.workers, args.keep_raw)


if __name__ == "__main__":
    main()
