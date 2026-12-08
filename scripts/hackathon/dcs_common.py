"""Shared pieces of the DCS analyses (dcs_vel.py, dcs_massflux.py).

ICON, IFS (uncoupled) and NICAM from the global hackathon catalog: 3D w, T, q
on pressure levels and OLR, and DCS objects at zoom 9:
  1. OLR at zoom 9 (block mean of the highest zoom) -> IR brightness
     temperature Tb with the TOOCAN 2.08 polynomial (toocan-python "poly").
  2. cold cells: Tb < 235 K (the warmest TOOCAN threshold, TabBT_Ts).
  3. objects: cold cells connected through their 8 HEALPix neighbours; objects
     smaller than 625 km2 (TOOCAN minAreaSeed, an area in km2) are dropped.
OLR at the time of the w snapshot:
  ICON  rlut, instantaneous, hourly
  NICAM rlut, instantaneous, every 30 min
  IFS   no rlut: ttr accumulated over the hour ending at the w time (J m-2),
        OLR = -ttr / 3600 is an HOURLY MEAN, not a snapshot.

Needs the "hackathon" env: /home/m/m301049/.conda/envs/hackathon/bin/python
"""
import sys

import healpy as hp
import intake
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.circle import EARTH_RADIUS, RD, w_from_omega  # noqa: E402

CAT_URL = "https://digital-earths-global-hackathon.github.io/catalog/catalog.yaml"
cat = intake.open_catalog(CAT_URL)["EU"]

# w: catalog kwargs, variables (w, T, q), vertical dim, highest zoom
# olr: catalog kwargs (incl. zoom), variable, factor to W m-2
SIMS = {
    "icon_d3hp003": dict(
        w_kwargs=dict(time="PT6H", time_method="inst"), var="wa", t="ta", q="hus",
        level="pressure", zoom=11,
        olr_kwargs=dict(time="PT1H", time_method="inst", zoom=11), olr_var="rlut", olr_factor=1.0,
        label="ICON",
    ),
    "ifs_tco3999_rcbmf": dict(
        w_kwargs=dict(time="PT1H"), var="w", t="t", q="q", level="level", zoom=11,
        olr_kwargs=dict(time="PT1H", zoom=11), olr_var="ttr", olr_factor=-1 / 3600,
        label="IFS",
    ),
    "nicam_gl11": dict(
        w_kwargs=dict(time="PT6H"), var="wa", t="ta", q="hus", level="lev", zoom=9,
        olr_kwargs=dict(time="PT1H", zoom=9), olr_var="rlut", olr_factor=1.0,
        label="NICAM",
    ),
}
COLORS = {"icon_d3hp003": "#257de0", "ifs_tco3999_rcbmf": "#f2a600", "nicam_gl11": "#00b894"}

# 6-hourly times in all runs (NICAM starts 2020-03-01T06); a step of 5 d 6 h
# cycles through 00/06/12/18 UTC
TIMES = pd.date_range("2020-03-01T06", "2021-03-01T00", freq="126h")
P_W = 500  # hPa
LAT_MAX = 30  # deg

Z_MASK = 9
TB_MAX = 235.0  # K
MIN_AREA = 625.0  # km2
NSIDE_MASK = hp.order2nside(Z_MASK)
CELL_AREA = hp.nside2pixarea(NSIDE_MASK) * (EARTH_RADIUS / 1e3) ** 2  # km2, zoom 9


def open_w(name):
    """3D dataset with dims (time, pressure [hPa], cell)."""
    sim = SIMS[name]
    ds = cat[name](**sim["w_kwargs"], zoom=sim["zoom"]).to_dask()
    hdim = next(d for d in ds[sim["var"]].dims if d in ("cell", "value"))
    ds = ds.rename({hdim: "cell", sim["level"]: "pressure"})
    if ds["pressure"].max() > 2000:  # Pa -> hPa
        ds = ds.assign_coords(pressure=ds["pressure"] / 100)
    return ds


def open_olr(name):
    sim = SIMS[name]
    return cat[name](**sim["olr_kwargs"]).to_dask()[sim["olr_var"]]


w_dss = {name: open_w(name) for name in SIMS}
olrs = {name: open_olr(name) for name in SIMS}


def block_mean(x, zoom_from, zoom_to):
    """Mean over the nested children of each cell at zoom_to."""
    return x.reshape(-1, 4 ** (zoom_from - zoom_to)).mean(1)


def coarsen_all(w, zoom):
    """NaN-aware block means of a nested HEALPix field at ``zoom`` and all coarser zooms."""
    ok = np.isfinite(w)
    s, n = np.where(ok, w, 0.0), ok.astype("f8")
    out = {}
    for z in range(zoom, -1, -1):
        with np.errstate(invalid="ignore"):
            out[z] = s / n
        s, n = s.reshape(-1, 4).sum(1), n.reshape(-1, 4).sum(1)
    return out


def tropics_mask(zoom):
    nside = hp.order2nside(zoom)
    _, lat = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=True, lonlat=True)
    return np.abs(lat) <= LAT_MAX


def w_snapshot(name, time, p=P_W, with_rho=False):
    """Global w (m s-1) at pressure p (hPa), highest zoom; IFS from omega.

    with_rho: also return the moist air density (kg m-3) from T and q.
    """
    sim = SIMS[name]
    ds = w_dss[name].sel(time=time, pressure=p)
    rho = None
    if with_rho or sim["var"] == "w":
        rho = p * 100 / (RD * ds[sim["t"]].values * (1 + 0.608 * ds[sim["q"]].values))
    w = ds["wa"].values.astype("f8") if sim["var"] == "wa" else w_from_omega(ds["w"].values, rho)
    return (w, rho) if with_rho else w


def olr_to_tb(olr):
    """TOOCAN 2.08: Tb = 0.00443828 Tf^2 - 0.543846 Tf + 129.544, Tf = (OLR/sigma)^0.25."""
    tf = (olr / 5.670374419e-8) ** 0.25
    return 0.00443828 * tf**2 - 0.543846 * tf + 129.544


# 8 neighbours of every zoom-9 cell (-1 where a cell has only 7)
NEIGHBOURS = hp.get_all_neighbours(NSIDE_MASK, np.arange(hp.nside2npix(NSIDE_MASK)), nest=True)


def dcs_objects(name, time):
    """DCS objects at Z_MASK (global).

    Returns ``labels`` (int per zoom-9 cell: -1 outside DCS, else object index
    0 .. n-1) and ``area`` (km2 per object).
    """
    sim = SIMS[name]
    olr = olrs[name].sel(time=time).values.astype("f8") * sim["olr_factor"]
    olr = block_mean(olr, sim["olr_kwargs"]["zoom"], Z_MASK)
    cold = olr_to_tb(olr) < TB_MAX
    idx = np.flatnonzero(cold)
    pos = np.full(cold.size, -1)
    pos[idx] = np.arange(idx.size)
    nb = NEIGHBOURS[:, idx]
    ok = (nb >= 0) & cold[np.where(nb >= 0, nb, 0)]
    rows = np.broadcast_to(np.arange(idx.size), nb.shape)[ok]
    graph = coo_matrix((np.ones(rows.size, bool), (rows, pos[nb[ok]])),
                       shape=(idx.size, idx.size))
    _, lab = connected_components(graph, directed=False)
    area = np.bincount(lab) * CELL_AREA
    keep = area >= MIN_AREA
    new = np.cumsum(keep) - 1  # renumber the kept objects 0 .. n-1
    labels = np.full(cold.size, -1)
    labels[idx[keep[lab]]] = new[lab[keep[lab]]]
    return labels, area[keep]


def dcs_mask(name, time):
    """Boolean DCS mask at Z_MASK (global)."""
    return dcs_objects(name, time)[0] >= 0
