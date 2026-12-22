"""Download EarthCARE L2 products (default CPR_CD__2A, the CPR Doppler velocities) between 60S and 60N.

    python earthcare_download.py <start> <end> [--product CPR_CD__2A] [--workers N] [--crop]

    e.g. python earthcare_download.py 2024-12-04 2025-01-01   (end exclusive)

Source: ESA MAAP, STAC collection EarthCAREL2Validated_MAAP
(https://catalog.maap.eo.esa.int/catalogue/), one HDF5 file per frame (1/8 orbit;
frames C and G are polar and never reach the tropics). The search is per day, for the
frames that intersect LAT_MAX S .. LAT_MAX N. A frame can be in the catalogue in
several processing baselines (version AC, BA, BC, ...); only the newest one is kept.

The HDF5 files are stored unchanged as OUT_DIR/<product>/<yyyy>/<mm>/<dd>/<name>.h5
(C-CD: 5-9 MB per frame, ~0.7 GB per day). With --crop, only the ScienceData group
where |latitude| <= LAT_MAX is written, as netCDF (<name>.nc); at LAT_MAX = 60 this
saves nothing (the ESA files are compressed better), so it is off by default.
Existing output is skipped, so a killed job can simply be resubmitted.

C-CD (https://earthcarehandbook.earth.esa.int/catalogue/cpr_cd__2a): Doppler velocity
corrected for platform motion, mispointing and NUBF, unfolded, at 1 km and integrated
over a variable window (typically 4 km along track x 500 m), plus the sedimentation
velocity estimate. C-CD counts velocities positive downward (ground perspective), C-NOM,
C-ECO and C-CLP positive upward. Before 2024-12-04 the CPR signal processing was
miscalibrated, which affects all Doppler velocities and cannot be corrected, so the
default period starts then.

Authentication: ESA MAAP offline token (90 days), generated with an ESA EO Sign-in
account at https://portal.maap.eo.esa.int/ini/services/auth/token/90dToken.php.
Put it into ~/.maap_credentials (chmod 600) as in the MAAP documentation:
    CLIENT_ID=offline-token
    CLIENT_SECRET=<the shared client secret from the MAAP data access example>
    OFFLINE_TOKEN=<your token>
The script exchanges it for short-lived access tokens.

Environment: hackathon3 (/home/m/m301049/.conda/envs/hackathon3/bin/python).
Slurm jobs on compute (8 h limit), 16 chunks of ~46 days (~5 min per day with
2 workers, from scripts/data_prep/):
    PY=/home/m/m301049/.conda/envs/hackathon3/bin/python
    for r in $($PY -c "import pandas as pd; d = pd.date_range('2024-12-04', '2026-12-19', periods=17).normalize(); print(' '.join(f'{a:%Y-%m-%d},{b:%Y-%m-%d}' for a, b in zip(d[:-1], d[1:])))"); do
        sbatch --job-name=earthcare --partition=compute --account=mh0731 --time=08:00:00 \
            --mem=8G --output=logs/earthcare_%j.log \
            --wrap="$PY earthcare_download.py ${r%,*} ${r#*,} --workers 2"
    done
"""
import argparse
import os
import shutil
import threading
import time as clock
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import xarray as xr

STAC = "https://catalog.maap.eo.esa.int/catalogue/collections/EarthCAREL2Validated_MAAP/items"
TOKEN_URL = "https://iam.maap.eo.esa.int/realms/esa-maap/protocol/openid-connect/token"
CREDENTIALS = os.path.expanduser("~/.maap_credentials")
OUT_DIR = os.environ.get("EARTHCARE_DIR", "/work/mh0731/m301049/obs/earthcare")
LAT_MAX = 60  # degrees, the MERGIR coverage


# --------------------------------------------------------------------- authentication
class Token:
    """Access token from the MAAP offline token, renewed before it expires."""

    def __init__(self):
        creds = {}
        with open(CREDENTIALS) as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    creds[k.strip()] = v.strip()
        missing = {"CLIENT_ID", "CLIENT_SECRET", "OFFLINE_TOKEN"} - set(creds)
        if missing:
            raise SystemExit(f"{CREDENTIALS}: missing {', '.join(sorted(missing))}")
        self.form = {"client_id": creds["CLIENT_ID"], "client_secret": creds["CLIENT_SECRET"],
                     "grant_type": "refresh_token", "refresh_token": creds["OFFLINE_TOKEN"],
                     "scope": "offline_access openid"}
        self.lock = threading.Lock()
        self.expires = 0.0

    def header(self):
        with self.lock:
            if clock.time() > self.expires - 60:
                r = requests.post(TOKEN_URL, data=self.form, timeout=60)
                if r.status_code in (400, 401):
                    raise SystemExit(f"token exchange failed ({r.status_code}: {r.text[:200]}): "
                                     "the offline token may have expired (90 days)")
                r.raise_for_status()
                d = r.json()
                self.access = d["access_token"]
                self.expires = clock.time() + d.get("expires_in", 300)
            return {"Authorization": f"Bearer {self.access}"}


# --------------------------------------------------------------------- search
def search(product, day):
    """Newest baseline of every frame of ``product`` that starts on ``day`` in the tropics."""
    params = {"limit": 1000, "bbox": f"-180,{-LAT_MAX},180,{LAT_MAX}",
              "datetime": f"{day:%Y-%m-%dT00:00:00Z}/{day + pd.Timedelta('1D'):%Y-%m-%dT00:00:00Z}",
              "filter": f"product:type='{product}'"}
    for attempt in range(5):
        try:
            r = requests.get(STAC, params=params, headers={"Accept": "application/geo+json"},
                             timeout=120)
            r.raise_for_status()
            d = r.json()
            break
        except (requests.RequestException, ValueError) as e:
            print(f"  search {day.date()}: {type(e).__name__}, retry {attempt + 1}", flush=True)
            clock.sleep(60 * 2**attempt)
    else:
        raise RuntimeError(f"search failed for {day.date()}")
    assert d["numberReturned"] == d["numberMatched"], "more items than one page"
    newest = {}
    for f in d["features"]:
        p = f["properties"]
        if not p["start_datetime"].startswith(f"{day:%Y-%m-%d}"):
            continue  # frames that started the day before are in that day's search
        frame = (p["sat:absolute_orbit"], p["title"][-1])  # e.g. (14570, "H")
        if frame not in newest or p["version"] > newest[frame]["properties"]["version"]:
            newest[frame] = f
    return [newest[k] for k in sorted(newest)]


# --------------------------------------------------------------------- download
def out_path(product, item, crop):
    p = item["properties"]
    day = pd.Timestamp(p["start_datetime"][:10])
    ext = ".nc" if crop else ".h5"
    return os.path.join(OUT_DIR, product, f"{day:%Y/%m/%d}", p["title"] + ext)


def download(url, path, token, retries=9):
    for attempt in range(retries):
        try:
            with requests.get(url, headers=token.header(), stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(path + ".part", "wb") as f:
                    shutil.copyfileobj(r.raw, f, length=1 << 23)
            os.replace(path + ".part", path)
            return
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if status == 403:
                raise SystemExit(f"{url}: 403, no access to the data (MAAP account?)")
            # MAAP often answers the first request for a file with 504 (gateway timeout)
            # and serves it on the next one: retry soon, then back off
            wait = 15 * 2**attempt
            print(f"  {os.path.basename(path)}: {type(e).__name__} {status or ''}, "
                  f"retry {attempt + 1} in {wait} s", flush=True)
            clock.sleep(wait)
    raise RuntimeError(f"download failed after {retries} attempts: {url}")


def crop(h5, nc, item):
    """ScienceData of ``h5`` where |latitude| <= LAT_MAX -> compressed netCDF ``nc``."""
    with xr.open_dataset(h5, group="ScienceData", engine="h5netcdf", phony_dims="sort") as ds:
        keep = np.flatnonzero(np.abs(ds["latitude"].values) <= LAT_MAX)
        ds = ds.isel(along_track=slice(keep[0], keep[-1] + 1)).load()
    p = item["properties"]
    ds.attrs.update({"product": p["title"], "baseline": p["version"],
                     "orbit_state": p["sat:orbit_state"], "doi": p.get("sci:doi", ""),
                     "history": f"scripts/data_prep/earthcare_download.py: cropped to "
                                f"|latitude| <= {LAT_MAX}"})
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars
           if ds[v].dtype.kind in "fiu" and ds[v].ndim > 0}
    ds.to_netcdf(nc + ".part", engine="h5netcdf", encoding=enc)
    os.replace(nc + ".part", nc)
    return len(keep)


def fetch(product, item, token, do_crop):
    """Download (and crop) one frame; returns its output size in MB."""
    out = out_path(product, item, do_crop)
    if os.path.exists(out):
        return 0.0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = item["assets"]["enclosure_h5"]["href"]
    h5 = out if not do_crop else os.path.join(os.path.dirname(out), item["properties"]["title"] + ".h5")
    download(url, h5, token)
    if do_crop:
        crop(h5, out, item)
        os.remove(h5)
    return os.path.getsize(out) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("start", help="first day, e.g. 2024-12-04")
    ap.add_argument("end", help="end day (exclusive)")
    ap.add_argument("--product", default="CPR_CD__2A", help="EarthCARE product type")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--crop", action="store_true", help=f"keep only |lat| <= {LAT_MAX}, as netCDF")
    args = ap.parse_args()
    token = Token()
    for day in pd.date_range(args.start, args.end, freq="D", inclusive="left"):
        t0 = clock.time()
        items = search(args.product, day)
        with ThreadPoolExecutor(args.workers) as ex:
            sizes = list(ex.map(lambda it: fetch(args.product, it, token, args.crop), items))
        new = sum(s > 0 for s in sizes)
        baselines = sorted({it["properties"]["version"] for it in items})
        print(f"{day.date()}: {len(items)} frames ({'/'.join(baselines) or '-'}), {new} new, "
              f"{sum(sizes):.0f} MB, {clock.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
