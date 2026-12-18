# %% imports
# Example maps of the updrafts in a typical large deep convective system (DCS / MCS)
# for ICON (hsc0021) and IFS; the statistics are in dcs_updraft_massflux.py.
#
# One DCS per run: map of w at P_FLUX (500 hPa) at zoom 11 (~3 km), with the updrafts
# outlined: w500 > W_UP (1 m s-1) plus the cells they enclose
# (src.healpix_tools.grow_objects), the definition plotted in dcs_updraft_massflux.py.
# The cache also holds w_max, the column maximum of w between P_BOT (850 hPa) and
# P_TOP (100 hPa) (the earlier definition, not plotted). Both maps have the same size in km, set by the
# larger example; the map centre can be shifted from the DCS (MAP_SHIFT). The cache
# also holds the zoom-9 Tb and DCS mask (not plotted).
#
# Example selection, per run:
#   1. a_ref: the P_AREA (95th) percentile of the DCS area over all DCS whose
#      centroid lies within +-LAT_MAX in the 70 TIMES.
#   2. candidates: the DCS (same band) in the 7 SNAPSHOTS whose area is within
#      AREA_TOL of a_ref.
#   3. the candidate whose net mass transport across P_FLUX (500 hPa) within the DCS
#      area is closest to the mean over all candidates.
# DCS: tracked by TOOCAN, labels at the snapshot hour (zoom 9), area = TOOCAN 235 K
# area at that hour, as in dcs_toocan_isoflux.py. TOOCAN splits a connected cold
# cloud into several DCS (each grown from its own cold core), so a DCS edge follows
# the 235 K contour only where it borders warmer cloud or clear sky.
# Mass transport = sum over the DCS's zoom-9 cells of rho w x cell area (kg s-1).
# IFS: -omega / g of the zoom-11 block mean (exact). ICON: zoom-9 block mean of w
# times rho from the zoom-9 T and q (ICON's coarse zooms are block means). Tb is from the OLR that TOOCAN tracked (src.dcs.toocan_tb); IFS
# OLR is the mean over the hour ending at the snapshot, and its omega is converted
# with w = -omega / (rho g), rho from its own T and q, for the w maximum.
#
# The 500 hPa fields are read globally (ICON: a level read decompresses all 25
# levels), w on the levels P_BOT..P_TOP only for a disc around each example (both cached in
# CACHE_FILE). IFS stores whole levels (GRIB), so it reads 3 x 11 global fields
# for the w maximum. ~5 min in all; needs the "hackathon3" env (zarr 3), runs in
# the VS Code session.
import os
import sys

os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = "/home/m/m301049/.conda/envs/hackathon3/share/proj"
sys.path.insert(0, "/home/m/m301049/wivern_retrieval")

import cartopy.crs as ccrs
import dask
import healpy as hp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import xarray as xr

from src.constants import G
from src.dcs import CELL_AREA, Z_MASK, toocan_objects, toocan_tb
from src.hackathon import LAT_MAX, SIMS, TIMES, open_3d, open_zoom
from src.healpix_tools import coarsen, edge_neighbours, grow_objects
from src.plotting import savefig
from src.thermo import air_density

# ICON and IFS; NICAM (zoom 9, ~12 km) is too coarse for individual updrafts
RUNS = ["hsc0021", "ifs_tco3999_rcbmf"]
P_AREA = 95  # percentile of the DCS area for the examples
AREA_TOL = 0.1  # candidates: |area / a_ref - 1| <= AREA_TOL
SNAPSHOTS = TIMES[::11]  # 7 times, spread over the year and over 00/06/12/18 UTC
P_FLUX = 500  # hPa, level of the mass transport
P_TOP, P_BOT = 100, 850  # hPa, layer of the w maximum
MARGIN = 0.75  # deg, between the largest example and the map edge
# map centre = DCS centroid + (dlon, dlat) in deg (ICON: more updrafts to the north)
MAP_SHIFT = {"hsc0021": (0, 2), "ifs_tco3999_rcbmf": (0, 0)}
CACHE_FILE = "/work/mh0731/m301049/hackathon/dcs_updrafts_examples.nc"
RECOMPUTE = False


def centroids(labels, n):
    """lon, lat (deg) of the centroids of objects 0 .. n-1 of a zoom-9 label field:
    the mean of the unit vectors of their (equal-area) cells."""
    cells = np.flatnonzero(labels >= 0)
    vec = np.array(hp.pix2vec(hp.order2nside(Z_MASK), cells, nest=True))
    s = np.stack([np.bincount(labels[cells], v, n) for v in vec])
    return hp.vec2ang(s.T, lonlat=True)


def tropical_dcs(name, time):
    """TOOCAN DCS at ``time`` whose centroid is within +-LAT_MAX: global labels,
    and per kept DCS its label index, area (km2), id and centroid lon, lat."""
    labels, area, ids = toocan_objects(name, time)
    lon, lat = centroids(labels, area.size)
    keep = np.flatnonzero(np.abs(lat) <= LAT_MAX)
    return labels, keep, area[keep], ids[keep], lon[keep], lat[keep]


def radius(cells, lon0, lat0):
    """Distance (deg) of the zoom-9 cell farthest from (lon0, lat0)."""
    v = np.array(hp.pix2vec(hp.order2nside(Z_MASK), cells, nest=True))
    return np.rad2deg(np.arccos(np.clip(hp.ang2vec(lon0, lat0, lonlat=True) @ v, -1, 1)).max())


# %% mass transport of the candidates, example DCS and the w maximum around it (cached)
def mass_flux(name, time):
    """Net upward mass flux (kg s-1) across P_FLUX of every zoom-9 cell (global)."""
    sim = SIMS[name]
    with dask.config.set(scheduler="threads", num_workers=8):
        x = open_3d(name)[sim["var"]].sel(time=time, pressure=P_FLUX).values.astype("f8")
        if sim["var"] == "w":  # IFS omega (Pa s-1): rho w = -omega / g
            f = coarsen(-x / G, sim["zoom"], Z_MASK)
        else:
            t, q = (open_zoom(name, Z_MASK)[sim[v]].sel(time=time, pressure=P_FLUX).values.astype("f8")
                    for v in "tq")
            f = air_density(P_FLUX, t, q) * coarsen(x, sim["zoom"], Z_MASK)
    return f * CELL_AREA * 1e6


def w_disc(name, time, lon0, lat0, radius):
    """Column maximum of w (m s-1) between P_TOP and P_BOT and w at P_FLUX of the
    native cells within ``radius`` (deg) of (lon0, lat0), and those cells."""
    sim = SIMS[name]
    ds = open_3d(name).sel(time=time, pressure=slice(P_TOP, P_BOT))
    nside = hp.order2nside(sim["zoom"])
    cells = np.sort(hp.query_disc(nside, hp.ang2vec(lon0, lat0, lonlat=True), np.deg2rad(radius),
                                  nest=True))
    with dask.config.set(scheduler="threads", num_workers=8):
        w = ds[sim["var"]].isel(cell=cells).values.astype("f8")  # (pressure, cell)
        if sim["var"] == "w":  # IFS omega (Pa s-1) -> w
            t, q = (ds[sim[v]].isel(cell=cells).values.astype("f8") for v in "tq")
            w = -w / (air_density(ds.pressure.values[:, None], t, q) * G)
    return np.nanmax(w, axis=0), w[np.flatnonzero(ds.pressure.values == P_FLUX)[0]], cells


if RECOMPUTE or not os.path.exists(CACHE_FILE) or "w500_hsc0021" not in xr.open_dataset(CACHE_FILE):
    sel, parts = {}, []
    for name in RUNS:  # first the examples: the map size depends on all of them
        lab = SIMS[name]["label"]
        all_area = np.concatenate([tropical_dcs(name, t)[2] for t in TIMES])
        a_ref = np.percentile(all_area, P_AREA)
        cand = []
        for t in SNAPSHOTS:
            labels, keep, area, ids, lon, lat = tropical_dcs(name, t)
            near = np.abs(area / a_ref - 1) <= AREA_TOL
            f = mass_flux(name, t)
            inside = labels >= 0
            flux = np.bincount(labels[inside], np.nan_to_num(f[inside]), labels.max() + 1)
            cand.append(pd.DataFrame(dict(time=t, k=keep[near], id=ids[near], area=area[near],
                                          flux=flux[keep[near]], lon=lon[near], lat=lat[near])))
            print(f"{lab} {t}: {near.sum()} candidates", flush=True)
        cand = pd.concat(cand, ignore_index=True)
        mean_flux = cand.flux.mean()
        c = cand.loc[(cand.flux - mean_flux).abs().idxmin()]
        labels = toocan_objects(name, c.time)[0]
        sel[name] = dict(time=c.time, labels=labels, k=c.k, dcs_id=int(c.id), area=c.area,
                         area_ref=a_ref, flux=c.flux, mean_flux=mean_flux, n_cand=len(cand),
                         lon=c.lon, lat=c.lat,
                         radius=radius(np.flatnonzero(labels == c.k), c.lon, c.lat))
        print(f"{lab}: P{P_AREA} area {a_ref:.0f} km2 ({all_area.size} DCS), {len(cand)} candidates, "
              f"mean transport {mean_flux / 1e9:.2f}e9 kg/s (std {cand.flux.std() / 1e9:.2f}e9); "
              f"example DCS {c.id} at {c.time}: {c.area:.0f} km2, {c.flux / 1e9:.2f}e9 kg/s, "
              f"{c.lon:.2f}E {c.lat:.2f}N", flush=True)
        parts.append(xr.Dataset(
            {f"cand_{v}_{name}": (f"cand_{name}", cand[v].values) for v in ("area", "flux", "lon", "lat")}
            | {f"cand_time_{name}": (f"cand_{name}", cand.time.values)}))
    half = max(s["radius"] for s in sel.values()) + MARGIN  # deg, half width of all maps
    r_read = np.sqrt(2) * half + 0.1  # disc around the square map
    for name, s in sel.items():
        s["map_lon"], s["map_lat"] = s["lon"] + MAP_SHIFT[name][0], s["lat"] + MAP_SHIFT[name][1]
        wmax, wflux, cells = w_disc(name, s["time"], s["map_lon"], s["map_lat"], r_read)
        # zoom-9 Tb and the example mask on the same disc (for the contours)
        cells9 = np.sort(hp.query_disc(hp.order2nside(Z_MASK), hp.ang2vec(s["map_lon"], s["map_lat"], lonlat=True),
                                       np.deg2rad(r_read + 0.2), nest=True))
        parts.append(xr.Dataset(
            {f"w_max_{name}": (f"cell_{name}", wmax, {"units": "m s-1", "long_name":
                               f"maximum w between {P_TOP} and {P_BOT} hPa"}),
             f"w{P_FLUX}_{name}": (f"cell_{name}", wflux, {"units": "m s-1", "long_name": f"w at {P_FLUX} hPa"}),
             f"tb_{name}": (f"cell9_{name}", toocan_tb(name, s["time"])[cells9], {"units": "K"}),
             f"example_{name}": (f"cell9_{name}", (s["labels"][cells9] == s["k"]).astype("i1"),
                                 {"long_name": "cell of the example DCS"})},
            coords={f"cell_{name}": cells, f"cell9_{name}": cells9},
            attrs={f"{name}_{k}": s[k] for k in ("dcs_id", "area", "area_ref", "flux", "mean_flux",
                                                 "n_cand", "lon", "lat", "radius", "map_lon",
                                                 "map_lat")}
            | {f"{name}_zoom": SIMS[name]["zoom"], f"{name}_time": str(s["time"])}))
    out = xr.merge(parts, combine_attrs="no_conflicts")
    out.attrs.update(p_area=P_AREA, area_tol=AREA_TOL, p_flux=P_FLUX, lat_max=LAT_MAX,
                     half_width=half)
    out.to_netcdf(CACHE_FILE)
ex = xr.open_dataset(CACHE_FILE)


# %% plot: w at P_FLUX and the updrafts
def sample(values, cells, zoom, lon, lat):
    """Nearest-cell values of a field given on ``cells`` (sorted) on a lon/lat grid
    (NaN outside the cells)."""
    pix = hp.ang2pix(hp.order2nside(zoom), lon, lat, nest=True, lonlat=True)
    j = np.clip(np.searchsorted(cells, pix), 0, cells.size - 1)
    return np.where(cells[j] == pix, values[j], np.nan)


W_MAX = 5  # m s-1, top of the colour scale
W_UP = 1  # m s-1, updraft threshold on w at P_FLUX (as in dcs_updraft_massflux.py)
GRID = 0.02  # deg, sampling grid (< zoom-11 cell, ~3 km)
# white at 0, then magma_r without its pale yellow start
CMAP = LinearSegmentedColormap.from_list("white_magma", ["white", *plt.cm.magma_r(np.linspace(0.12, 1, 8))])
crs = ccrs.PlateCarree()
half = ex.attrs["half_width"]  # deg of latitude, the same in km for all maps
fig = plt.figure(figsize=(9.5, 5.6), layout="constrained", dpi=300)
for k, name in enumerate(RUNS):
    a = {key.removeprefix(f"{name}_"): v for key, v in ex.attrs.items() if key.startswith(name)}
    coslat = np.cos(np.deg2rad(a["map_lat"]))
    glon = a["map_lon"] + np.arange(-half / coslat, half / coslat, GRID / coslat)
    glat = np.arange(a["map_lat"] - half, a["map_lat"] + half, GRID)
    LON, LAT = np.meshgrid(glon, glat)
    w = sample(ex[f"w{P_FLUX}_{name}"].values, ex[f"cell_{name}"].values, a["zoom"], LON, LAT)
    # updrafts: w > W_UP at P_FLUX plus the cells they enclose
    cells = ex[f"cell_{name}"].values
    up = grow_objects(ex[f"w{P_FLUX}_{name}"].values > W_UP, edge_neighbours(cells, a["zoom"]))
    up = sample(up.astype("f8"), cells, a["zoom"], LON, LAT)

    ax = fig.add_subplot(1, len(RUNS), k + 1,
                         projection=ccrs.PlateCarree(central_longitude=a["map_lon"]))
    ax.set_extent([glon[0], glon[-1], glat[0], glat[-1]], crs=crs)
    im = ax.pcolormesh(LON, LAT, w, cmap=CMAP, vmin=0, vmax=W_MAX, transform=crs,
                       rasterized=True)
    ax.contour(LON, LAT, up, levels=[0.5], colors="k", linewidths=0.6, transform=crs)
    ax.coastlines(lw=0.6, color="0.3")
    gl = ax.gridlines(crs=crs, draw_labels=True, lw=0.3, color="0.5", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    ax.set_title(f"{SIMS[name]['label']}, {pd.Timestamp(a['time']):%Y-%m-%d %H} UTC: {a['area']:.0f} km², "
                 f"{a['flux'] / 1e9:.2f}·10$^9$ kg s$^{{-1}}$\n(P{P_AREA}: {a['area_ref']:.0f} km², "
                 f"mean of {a['n_cand']}: {a['mean_flux'] / 1e9:.2f}·10$^9$ kg s$^{{-1}}$)", fontsize=9)
handles = [plt.Line2D([], [], color="k", lw=0.6,
                      label=f"updrafts: $w_{{{P_FLUX}}}$ > {W_UP:g} m s$^{{-1}}$ plus the cells they enclose")]
fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=9)
fig.colorbar(im, ax=fig.axes, shrink=0.7, extend="max", pad=0.01,
             label=f"$w_{{{P_FLUX}}}$ / m s$^{{-1}}$")
fig.suptitle(f"Example TOOCAN DCS: area within {AREA_TOL:.0%} of the {P_AREA}th percentile "
             f"({LAT_MAX}°S–{LAT_MAX}°N, 70 snapshots),\nnet mass transport across {P_FLUX} hPa "
             f"closest to the mean of these DCS in {len(SNAPSHOTS)} snapshots. Maps {2 * half * 111:.0f} km "
             "wide; w at zoom 11 (~3 km)",
             fontsize=8)
savefig(fig, "updraft_contribution/dcs_updrafts_examples.png")

# %%
