"""Access to the global hackathon (DYAMOND3, 2020) runs through the intake catalog.

Needs the "hackathon" env (intake 0.7, intake-xarray 0.7, zarr<3); the "main"
env has intake 2.x, which cannot read this catalog:
  /home/m/m301049/.conda/envs/hackathon/bin/python

All runs used here have 3D fields on pressure levels on a nested HEALPix grid.
``open_3d`` renames the dims to (time, pressure [hPa], cell).
"""
from functools import cache

import healpy as hp
import intake
import numpy as np
import pandas as pd

from src.constants import G
from src.healpix_tools import block_mean
from src.thermo import air_density

# "EU" is the node for Levante; it reads /work/bm1235, /work/bm1344 and the DKRZ
# S3 store directly.
CAT_URL = "https://digital-earths-global-hackathon.github.io/catalog/catalog.yaml"

# Runs with instantaneous 3D vertical velocity. Source of the "instantaneous"
# label: the metadata noted in "inst", checked 2026-12-04.
#   kwargs: catalog parameters of the 3D fields
#   var:    vertical velocity (IFS: omega in Pa s-1)
#   t, q:   temperature and specific humidity (None: not looked up)
#   level:  name of the vertical dim
#   zoom:   highest zoom available
#   olr:    catalog parameters (incl. zoom), variable and factor to W m-2 of OLR
#   label:  short name for plots
SIMS = {
    # ICON 2.5 km, non-hydrostatic, explicit convection, 30 levels, every 6 h;
    # OLR instantaneous, hourly
    "icon_d3hp003": dict(
        kwargs=dict(time="PT6H", time_method="inst"), var="wa", t="ta", q="hus",
        level="pressure", zoom=11, inst="attr hiopy::time_method = point",
        olr=dict(kwargs=dict(time="PT1H", time_method="inst", zoom=11), var="rlut", factor=1.0),
        label="ICON",
    ),
    # ARP-GEM 2.6 km, hydrostatic, deep convection scheme on, 19 levels, every 6 h
    "arp-gem-2p6km": dict(
        kwargs=dict(time="PT6H", time_method="inst"), var="wa", t=None, q=None,
        level="level", zoom=8, inst="cell_methods = 'time: point'", olr=None,
        label="ARP-GEM",
    ),
    # NICAM 3.5 km, non-hydrostatic, free run from 2011 (not the real 2020),
    # 25 levels, 2020-03-01 .. 2021-03-01, every 6 h; OLR instantaneous, every 30 min
    "nicam_gl11": dict(
        kwargs=dict(time="PT6H"), var="wa", t="ta", q="hus", level="lev", zoom=9,
        inst="catalog: 3d6h fields are instantaneous",
        olr=dict(kwargs=dict(time="PT1H", zoom=9), var="rlut", factor=1.0),
        label="NICAM",
    ),
    # IFS 2.8 km, prescribed SST, every hour; omega (Pa s-1), not w. No rlut:
    # ttr is accumulated over the hour ending at the time step (J m-2), so
    # OLR = -ttr / 3600 is an HOURLY MEAN, not a snapshot.
    "ifs_tco3999_rcbmf": dict(
        kwargs=dict(time="PT1H"), var="w", t="t", q="q", level="level", zoom=11,
        inst="GRIB stepType = instant",
        olr=dict(kwargs=dict(time="PT1H", zoom=11), var="ttr", factor=-1 / 3600),
        label="IFS",
    ),
    # IFS-FESOM 2.8 km (coupled), every hour, omega (Pa s-1)
    "ifs_tco3999-ng5_rcbmf": dict(
        kwargs=dict(dim="3D", time="PT1H"), var="w", t="t", q="q", level="level", zoom=11,
        inst="GRIB stepType = instant", olr=None,
        label="IFS-FESOM",
    ),
}
# Also have 3D w, but time sampling NOT confirmed (no cell_methods / time_method
# in the metadata). Check before use:
#   um_glm_n2560_RAL3p3_tuned_hk26 (and other um_*): wa, PT3H, 25 levels, zoom<=10
#   casesm2_10km_nocumulus: wa, PT6H, 25 levels, zoom<=9
#   ifs_tco2559_rcbmf: w (omega), PT1H, 19 levels, instant, zoom 7/10 (4.4 km)

# Runs with OLR, used for the DCS analyses (in this order: index in the files)
DCS_RUNS = ["icon_d3hp003", "ifs_tco3999_rcbmf", "nicam_gl11"]

# Fixed per run: first five slots of the default categorical palette
COLORS = {"icon_d3hp003": "#257de0", "arp-gem-2p6km": "#f47230", "nicam_gl11": "#00b894",
          "ifs_tco3999_rcbmf": "#f2a600", "ifs_tco3999-ng5_rcbmf": "#ee7fac"}

# 6-hourly times present in all runs (NICAM starts 2020-03-01T06). A step of
# 5 days 6 h cycles through 00/06/12/18 UTC, sampling the diurnal cycle evenly.
TIMES = pd.date_range("2020-03-01T06", "2021-03-01T00", freq="126h")
LAT_MAX = 30  # deg, tropics


@cache
def catalog():
    return intake.open_catalog(CAT_URL)["EU"]


def open_sim(name, zoom=None, **kwargs):
    """3D dataset of one run with dims renamed to (time, pressure, cell).

    The vertical coordinate is renamed to ``pressure`` in hPa and the horizontal
    dim to ``cell`` (nested HEALPix index), whatever the model used. Extra
    kwargs override the catalog parameters in SIMS.
    """
    sim = SIMS[name]
    zoom = sim["zoom"] if zoom is None else zoom
    ds = catalog()[name](**{**sim["kwargs"], **kwargs}, zoom=zoom).to_dask()
    # horizontal dim: "cell" (most), "value" (IFS), "healpix_index" (UM hk26)
    hdim = next(d for d in ds[sim["var"]].dims if d in ("cell", "value", "healpix_index"))
    ds = ds.rename({hdim: "cell", sim["level"]: "pressure"})
    if hdim != "cell" or "cell" not in ds.coords:
        ds = ds.assign_coords(cell=np.arange(ds.sizes["cell"]))
    # pressure in hPa (ICON: Pa, mislabelled as generalized_height)
    p = ds["pressure"]
    if p.attrs.get("units") == "Pa" or p.max() > 2000:
        ds = ds.assign_coords(pressure=p / 100)
    ds["pressure"].attrs = {"units": "hPa", "long_name": "pressure"}
    ds.attrs.update(simulation=name, zoom=zoom, nside=hp.order2nside(zoom))
    return ds.sortby("pressure")


@cache
def open_3d(name):
    """``open_sim`` at the highest zoom, opened once (lazy)."""
    return open_sim(name)


@cache
def open_olr(name):
    """OLR variable of one run as in the catalog (lazy; see ``olr_snapshot``)."""
    olr = SIMS[name]["olr"]
    return catalog()[name](**olr["kwargs"]).to_dask()[olr["var"]]


def level_snapshot(name, time, p, variables=("t", "q")):
    """Global fields at pressure ``p`` (hPa) and one time, at the highest zoom.

    ``variables`` are keys of SIMS ("var", "t", "q"); returns float64 arrays
    in that order.
    """
    sim = SIMS[name]
    ds = open_3d(name).sel(time=time, pressure=p)
    return [ds[sim[v]].values.astype("f8") for v in variables]


def w_snapshot(name, time, p, with_rho=False):
    """Global w (m s-1) at pressure ``p`` (hPa) and one time, at the highest zoom.

    IFS omega is converted with the hydrostatic w = -omega / (rho g) and the
    moist density from its own T and q. ``with_rho``: return (w, rho), rho in
    kg m-3.
    """
    sim = SIMS[name]
    is_omega = sim["var"] == "w"
    if with_rho or is_omega:
        w, t, q = level_snapshot(name, time, p, ("var", "t", "q"))
        rho = air_density(p, t, q)
    else:
        (w,) = level_snapshot(name, time, p, ("var",))
        rho = None
    if is_omega:
        w = -w / (rho * G)
    return (w, rho) if with_rho else w


def olr_snapshot(name, time, zoom):
    """Global OLR (W m-2) at one time, block mean from the OLR zoom to ``zoom``."""
    olr = SIMS[name]["olr"]
    x = open_olr(name).sel(time=time).values.astype("f8") * olr["factor"]
    return block_mean(x, olr["kwargs"]["zoom"], zoom)
