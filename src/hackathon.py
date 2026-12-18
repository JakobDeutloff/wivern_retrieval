"""Access to the global hackathon (DYAMOND3, 2020) runs through the intake catalog.

Needs intake 0.7 (the "main" env has intake 2.x, which cannot read this
catalog): the "hackathon" env (zarr 2) or "hackathon3" (zarr 3, also reads the
Zarr v3 stores of hsc0021 and of the TOOCAN labels):
  /home/m/m301049/.conda/envs/hackathon3/bin/python

All runs used here have 3D fields on pressure levels on a nested HEALPix grid.
``open_3d`` renames the dims to (time, pressure [hPa], cell).
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache

import healpy as hp
import numpy as np
import pandas as pd
import xarray as xr

from src.constants import G
from src.healpix_tools import block_mean
from src.thermo import air_density

# "EU" is the node for Levante; it reads /work/bm1235, /work/bm1344 and the DKRZ
# S3 store directly.
CAT_URL = "https://digital-earths-global-hackathon.github.io/catalog/catalog.yaml"

# Runs with instantaneous 3D vertical velocity. Source of the "instantaneous"
# label: the metadata noted in "inst", checked 2026-12-04.
#   kwargs: catalog parameters of the 3D fields
#   path, group: instead of kwargs, a local Zarr store (group per zoom)
#   flip_levels: the pressure coordinate is stored in the reverse order of the
#               data (hsc0021: first level labelled 1000 hPa has zg ~ 47 km)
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
        label="ICON gh",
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
    # ICON hsc0021 2.5 km, the main ICON run ("ICON"; not in the catalog), 25 levels, every 6 h, instantaneous.
    # Local Zarr v3 store: needs zarr >= 3 ("hackathon3" env).
    "hsc0021": dict(
        path="/work/mh1498/m300876/icon_ver13052026/icon-mpim/experiments/hsc0021/outdata/"
             "hsc0021.zarr", group="PT6H_point_z{zoom}",
        var="wa_phy", t="ta", q="hus", level="pressure", zoom=11, flip_levels=True,
        inst="Zarr group PT6H_point", olr=None, label="ICON",
    ),
}
# Also have 3D w, but time sampling NOT confirmed (no cell_methods / time_method
# in the metadata). Check before use:
#   um_glm_n2560_RAL3p3_tuned_hk26 (and other um_*): wa, PT3H, 25 levels, zoom<=10
#   casesm2_10km_nocumulus: wa, PT6H, 25 levels, zoom<=9
#   ifs_tco2559_rcbmf: w (omega), PT1H, 19 levels, instant, zoom 7/10 (4.4 km)

# Runs with OLR, used for the DCS analyses (in this order: index in the files)
DCS_RUNS = ["icon_d3hp003", "ifs_tco3999_rcbmf", "nicam_gl11"]

# Fixed per run: default categorical palette. "ICON" (blue) is hsc0021, the main
# ICON run; the hackathon ICON run (icon_d3hp003) is "ICON gh" (purple).
COLORS = {"icon_d3hp003": "#7b5cd6", "arp-gem-2p6km": "#f47230", "nicam_gl11": "#00b894",
          "ifs_tco3999_rcbmf": "#f2a600", "ifs_tco3999-ng5_rcbmf": "#ee7fac",
          "hsc0021": "#257de0"}

# Runs with TOOCAN DCS tracking (scripts/toocan), output in TOOCAN_DIR/<run>/
TOOCAN_RUNS = ["hsc0021", "ifs_tco3999_rcbmf", "nicam_gl11"]
TOOCAN_DIR = "/work/mh0731/m301049/hackathon/toocan"

# 6-hourly times present in all runs (NICAM starts 2020-03-01T06). A step of
# 5 days 6 h cycles through 00/06/12/18 UTC, sampling the diurnal cycle evenly.
TIMES = pd.date_range("2020-03-01T06", "2021-03-01T00", freq="126h")
# All 6-hourly times present in all runs (1460), for statistics that need many
# samples (w PDFs at coarse zooms).
TIMES_ALL = pd.date_range("2020-03-01T06", "2021-03-01T00", freq="6h")
LAT_MAX = 30  # deg, tropics


@cache
def catalog():
    import intake  # only the catalog runs need intake 0.7

    return intake.open_catalog(CAT_URL)["EU"]


def open_sim(name, zoom=None, **kwargs):
    """3D dataset of one run with dims renamed to (time, pressure, cell).

    The vertical coordinate is renamed to ``pressure`` in hPa and the horizontal
    dim to ``cell`` (nested HEALPix index), whatever the model used. Extra
    kwargs override the catalog parameters in SIMS (catalog runs only).
    """
    sim = SIMS[name]
    zoom = sim["zoom"] if zoom is None else zoom
    if "path" in sim:
        ds = xr.open_zarr(f"{sim['path']}/{sim['group'].format(zoom=zoom)}", consolidated=False)
    else:
        ds = catalog()[name](**{**sim["kwargs"], **kwargs}, zoom=zoom).to_dask()
    # horizontal dim: "cell" (most), "value" (IFS), "healpix_index" (UM hk26)
    hdim = next(d for d in ds[sim["var"]].dims if d in ("cell", "value", "healpix_index"))
    ds = ds.rename({hdim: "cell", sim["level"]: "pressure"})
    if sim.get("flip_levels"):
        ds = ds.assign_coords(pressure=ds["pressure"].values[::-1])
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
def open_zoom(name, zoom):
    """``open_sim`` at ``zoom``, opened once (lazy)."""
    return open_sim(name, zoom)


def reset_after_fork():
    """Drop the stores opened before a fork (initializer of forked worker processes).

    Their HTTP sessions and zarr event loops belong to the parent and fail in a
    child; each worker reopens what it needs.
    """
    for f in (catalog, open_3d, open_zoom, open_olr, open_precip, open_water_path):
        f.cache_clear()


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


# Precipitation, as the mean rate over the hour ending at the time step:
#   hsc0021: pr, hourly mean (group PT1H_mean), labelled at the end of the hour
#   IFS:     tp (m), accumulated over the hour ending at the time step (stepRange 0-1)
#   NICAM:   pr, hourly means (sa_tppn) labelled at the middle of the hour (:30);
#            the full hours in between are all NaN
#   zoom: of the field read; factor: to kg m-2 s-1; offset: of the label from the hour's end
PRECIP = {
    "hsc0021": dict(group="PT1H_mean_z9", var="pr", zoom=9, factor=1.0, offset="0min"),
    "ifs_tco3999_rcbmf": dict(kwargs=dict(time="PT1H", zoom=11), var="tp", zoom=11,
                              factor=1000 / 3600, offset="0min"),
    "nicam_gl11": dict(kwargs=dict(time="PT1H", zoom=9), var="pr", zoom=9, factor=1.0,
                       offset="-30min"),
}


@cache
def open_precip(name):
    """Precipitation variable of one run (lazy; see ``precip_snapshot``)."""
    pr = PRECIP[name]
    if "group" in pr:
        ds = xr.open_zarr(f"{SIMS[name]['path']}/{pr['group']}", consolidated=False)
    else:
        ds = catalog()[name](**pr["kwargs"]).to_dask()
    return ds[pr["var"]]


def precip_snapshot(name, time, zoom):
    """Global precipitation (kg m-2 s-1), mean over the hour ending at ``time``,
    block mean to ``zoom``."""
    pr = PRECIP[name]
    x = open_precip(name).sel(time=pd.Timestamp(time) + pd.Timedelta(pr["offset"]))
    x = x.values.astype("f8")
    return block_mean(x * pr["factor"], pr["zoom"], zoom)


# Total hydrometeor water path (kg m-2) of the TOOCAN runs at the 6-hourly
# snapshots: the sum of ``vars`` (``factor`` to kg m-2), averaged over the steps at
# time + ``offsets``. hsc0021: hourly means over the hour ending at the label
# (cloud liquid, ice, rain, snow, graupel). IFS: instantaneous (cloud liquid,
# ice, rain, snow). NICAM: liquid and ice water path (clwvi, clivi), which include
# precipitation (their sum equals the column integral of the 3D qall, which holds
# rain below cloud base; clivi equals the integral of qall where T < 0 C, so it holds
# all frozen hydrometeors), 3-hourly MEANS labelled at :30 (01:30, 04:30, ...), so
# averaging the two steps 1.5 h before and after gives the 6-h mean centred on the snapshot.
WATER_PATH = {
    "hsc0021": dict(group="PT1H_mean_z9", vars=("clwvi", "clivi", "qrvi", "qsvi", "qgvi"),
                    zoom=9, offsets=("0min",)),
    "ifs_tco3999_rcbmf": dict(kwargs=dict(time="PT1H", zoom=11),
                              vars=("tclw", "tciw", "tcrw", "tcsw"), zoom=11, offsets=("0min",)),
    "nicam_gl11": dict(kwargs=dict(time="PT3H", zoom=9), vars=("clwvi", "clivi"), zoom=9,
                       offsets=("-90min", "90min")),
}
# Frozen hydrometeors only (subset of WATER_PATH vars): ice water path incl. snow
# and graupel. hsc0021 has no hail, IFS no graupel. NICAM clivi includes the frozen
# precipitation (tropical mean within 1 % of the integral of qall where T < 0 C).
ICE_WATER_PATH = {"hsc0021": ("clivi", "qsvi", "qgvi"), "ifs_tco3999_rcbmf": ("tciw", "tcsw"),
                  "nicam_gl11": ("clivi",)}


@cache
def open_water_path(name):
    """Water-path variables of one run (lazy; see ``water_path_snapshot``)."""
    wp = WATER_PATH[name]
    if "group" in wp:
        ds = xr.open_zarr(f"{SIMS[name]['path']}/{wp['group']}", consolidated=False)
    else:
        ds = catalog()[name](**wp["kwargs"]).to_dask()
    return ds[list(wp["vars"])]


def water_path_snapshot(name, time, zoom, variables=None):
    """Global total hydrometeor water path (kg m-2) at one 6-hourly time, block
    mean to ``zoom`` (see WATER_PATH). Steps missing at the end of the run are
    skipped. ``variables`` (a subset of the WATER_PATH vars, e.g.
    ICE_WATER_PATH[name]) sums only those."""
    wp = WATER_PATH[name]
    ds = open_water_path(name)
    steps = [pd.Timestamp(time) + pd.Timedelta(o) for o in wp["offsets"]]
    steps = [s for s in steps if s in ds.indexes["time"]]
    x = sum(ds[v].sel(time=steps).values.astype("f8").mean(0) for v in variables or wp["vars"])
    return block_mean(x, wp["zoom"], zoom)


def time_blocks(name, times):
    """Split ``times`` into groups that lie in the same time chunk of the run's w.

    Reading one time reads its whole chunk (ICON 4, NICAM 4, ARP-GEM 28 time
    steps), so a group costs about as much as one of its times.
    """
    da = open_3d(name)[SIMS[name]["var"]]
    n = da.encoding.get("chunks", (1,))[0]
    chunk = da.get_index("time").get_indexer(times) // n
    _, start = np.unique(chunk, return_index=True)
    return np.split(np.asarray(times), np.sort(start)[1:])


def w_block(name, times, p, rho_zoom=None):
    """Global w (m s-1), shape (time, cell), at pressure ``p`` (hPa) and the
    highest zoom, for several times read at once (see ``time_blocks``).

    IFS omega is converted as in ``w_snapshot``. With ``rho_zoom``, the density
    comes from T and q of the catalog at that (coarser) zoom, each cell taking
    its parent's value: ~2x faster for IFS (zoom-11 omega dominates),
    rms error 0.5 % (max 3 %) at 300 hPa.
    """
    sim = SIMS[name]
    w = open_3d(name)[sim["var"]].sel(time=list(times), pressure=p).values.astype("f8")
    if sim["var"] != "w":
        return w
    if rho_zoom is None:
        t, q = (open_3d(name)[sim[v]].sel(time=list(times), pressure=p).values for v in "tq")
        rho = air_density(p, t.astype("f8"), q.astype("f8"))
    else:
        ds = open_zoom(name, rho_zoom)
        t, q = (ds[sim[v]].sel(time=list(times), pressure=p).values.astype("f8") for v in "tq")
        rho = np.repeat(air_density(p, t, q), 4 ** (sim["zoom"] - rho_zoom), axis=1)
    return -w / (rho * G)


def sum_over_blocks(name, times, fn, n_workers, initializer=None):
    """Sum of ``fn((name, block))`` over the time blocks of ``times`` (see
    ``time_blocks``), computed in a fresh pool of forked processes.

    One pool per run: opening a run costs up to ~5 GB per process (IFS GRIB
    index incl. zoom 7), so a worker must not hold several runs. The caller
    must not have opened any store (run as a fresh script): the blocks come
    from a throwaway process, so the workers inherit nothing. Threads barely
    speed up the reads (decompression and HTTP are serialised in a process).
    ProcessPoolExecutor fails when a worker dies (multiprocessing.Pool hangs).
    ``initializer`` defaults to ``reset_after_fork``.
    """
    fork = mp.get_context("fork")
    with ProcessPoolExecutor(1, mp_context=fork) as ex:
        blocks = ex.submit(time_blocks, name, times).result()
    total = 0
    with ProcessPoolExecutor(min(n_workers, len(blocks)), mp_context=fork,
                             initializer=initializer or reset_after_fork) as ex:
        futures = {ex.submit(fn, (name, b)): b for b in blocks}
        for i, f in enumerate(as_completed(futures)):
            total = total + f.result()
            print(f"{SIMS[name]['label']}: {i + 1}/{len(blocks)} {str(futures[f][0])[:16]} "
                  f"({len(futures[f])})", flush=True)
    return total
