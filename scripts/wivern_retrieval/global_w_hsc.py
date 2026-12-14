"""Global snapshots of w from ICON hsc0021 for the WIVERN presentation.

w at the highest zoom (11, ~3 km) next to w at zoom 3 (~800 km, exact block mean).
Once without and once with the DCS tracked by TOOCAN at the same hour overlaid on
the zoom-11 panel (one colour, each DCS outlined; TOOCAN covers 40S-40N only).
Both figures have the same layout, so slides can switch between them.
Then a zoom on the largest DCS of the snapshot: w at zoom 11 with its outline, once
without and once with the WIVERN circle (800 km diameter) centred on the DCS.
Finally the reference profiles over that circle: the area means of the horizontal
divergence (computed on every level from the zoom-11 winds) and of w.

Needs the hackathon3 env (Zarr v3):
  /home/m/m301049/.conda/envs/hackathon3/bin/python scripts/wivern_retrieval/global_w_hsc.py
"""
# %%
import os
import sys

os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = "/home/m/m301049/.conda/envs/hackathon3/share/proj"
sys.path.insert(0, "/home/m/m301049/wivern_retrieval")

import cartopy.crs as ccrs
import healpy as hp
import easygems.healpix as egh
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from src.dcs import Z_MASK, toocan_objects
from src.hackathon import open_zoom
from src.circle import get_circle, line_int_div
from src.constants import EARTH_RADIUS
from src.healpix_tools import divergence, resolution
from src.plotting import draw_objects, global_axes

NAME = "hsc0021"
TIME = "2020-03-17T00"
P = 300  # hPa
ZOOMS = (11, 3)
VMAX = {11: 1.0, 3: 0.05}  # m s-1
DPI = 300  # also the resolution at which healpix_show samples the fields
OUT = "/home/m/m301049/wivern_retrieval/plots/presentation_wivern_1"
os.makedirs(OUT, exist_ok=True)
CMAP = "RdBu_r"

# %% load
w = {z: open_zoom(NAME, z)["wa_phy"].sel(time=TIME, pressure=P).values.astype("f8")
     for z in ZOOMS}
labels, area, ids = toocan_objects(NAME, TIME)
print({z: (np.abs(w[z]).max(), np.percentile(np.abs(w[z]), 99)) for z in ZOOMS})
print(f"{area.size} DCS")


# %%
def show_w(ax, z):
    return egh.healpix_show(w[z], ax=ax, cmap=CMAP, vmin=-VMAX[z], vmax=VMAX[z],
                            interpolation="nearest")


# %% w at zoom 11 next to zoom 3, without and with the TOOCAN DCS on zoom 11
for with_dcs in (False, True):
    fig = plt.figure(figsize=(12, 3.6), layout="constrained", dpi=DPI)
    for i, z in enumerate(ZOOMS):
        ax = global_axes(fig, 1, 2, i + 1)
        im = show_w(ax, z)
        if with_dcs and z == ZOOMS[0]:
            draw_objects(ax, labels)
        ax.set_title(f"~{resolution(z):.0f} km")
        fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, extend="both",
                     label=f"$w_{{{P}}}$ / m s$^{{-1}}$")
    fig.savefig(f"{OUT}/w{P}_z11_z3{'_dcs' if with_dcs else ''}.png", dpi=DPI)

# %% zoom on the largest DCS: w at zoom 11 and the DCS outline
k = np.argmax(area)
cells = np.flatnonzero(labels == k)
lon, lat = hp.pix2ang(hp.order2nside(Z_MASK), cells, nest=True, lonlat=True)
lon = (lon - lon[0] + 180) % 360 + lon[0] - 180  # continuous across the dateline
MARGIN = 2.5  # deg
extent = [lon.min() - MARGIN, lon.max() + MARGIN, lat.min() - MARGIN, lat.max() + MARGIN]
# centroid: mean of the unit vectors of its (equal-area) cells
lon0, lat0 = hp.vec2ang(np.mean(hp.ang2vec(lon, lat, lonlat=True), axis=0), lonlat=True)
lon0, lat0 = lon0.item(), lat0.item()
print(f"TOOCAN DCS {ids[k]}: centroid {lon0:.2f}E {lat0:.2f}N")
print(f"TOOCAN DCS {ids[k]}: {area[k]:.0f} km2, extent {np.round(extent, 1)}")

# DCS mask on a fine lon/lat grid (0.02 deg << zoom-9 cell) for a smooth contour
glon = np.arange(extent[0], extent[1], 0.02)
glat = np.arange(extent[2], extent[3], 0.02)
LON, LAT = np.meshgrid(glon, glat)
in_dcs = labels[hp.ang2pix(hp.order2nside(Z_MASK), LON, LAT, nest=True, lonlat=True)] == k

# WIVERN circle: great circle distance RADIUS from the centroid (as in src.circle)
RADIUS = 400e3  # m
delta, az = RADIUS / EARTH_RADIUS, np.linspace(0, 2 * np.pi, 721)
phi0, lam0 = np.deg2rad(lat0), np.deg2rad(lon0)
c_lat = np.arcsin(np.sin(phi0) * np.cos(delta) + np.cos(phi0) * np.sin(delta) * np.cos(az))
c_lon = lam0 + np.arctan2(np.sin(az) * np.sin(delta) * np.cos(phi0),
                          np.cos(delta) - np.sin(phi0) * np.sin(c_lat))
c_lon, c_lat = np.rad2deg(c_lon), np.rad2deg(c_lat)

VMAX_ZOOM = 2.0  # m s-1
CIRCLE_COLOR = "#00c853"
crs = ccrs.PlateCarree()
for with_circle in (False, True):
    fig = plt.figure(figsize=(6, 5.6), layout="constrained", dpi=DPI)
    ax = fig.add_subplot(projection=ccrs.PlateCarree(central_longitude=np.mean(extent[:2])))
    ax.set_extent(extent, crs=crs)
    im = egh.healpix_show(w[11], ax=ax, cmap=CMAP, vmin=-VMAX_ZOOM, vmax=VMAX_ZOOM,
                          interpolation="nearest")
    ax.contour(glon, glat, in_dcs.astype(float), levels=[0.5], colors="k", linewidths=1.2,
               transform=crs)
    handles = [plt.Line2D([], [], color="k", lw=1.2, label="TOOCAN DCS")]
    if with_circle:
        handles += ax.plot(c_lon, c_lat, color=CIRCLE_COLOR, lw=2.5, transform=crs,
                           label="WIVERN")
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)
    ax.coastlines(lw=0.6, color="0.3")
    gl = ax.gridlines(crs=crs, draw_labels=True, lw=0.3, color="0.5", alpha=0.5,
                      xlocs=np.arange(-180, 181, 2), ylocs=np.arange(-90, 91, 2))
    gl.top_labels = gl.right_labels = False
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.7, extend="both",
                 label=f"$w_{{{P}}}$ / m s$^{{-1}}$")
    fig.savefig(f"{OUT}/w{P}_z11_largest_dcs{'_circle' if with_circle else ''}.png", dpi=DPI)

# %% reference profiles over the WIVERN circle: mean divergence and mean w
GREY = "#8C8C8C"
P_TOP = 100  # hPa
ds11 = open_zoom(NAME, 11).sel(time=TIME)
nside11 = hp.order2nside(11)
centre = hp.ang2vec(lon0, lat0, lonlat=True)
inside = np.sort(hp.query_disc(nside11, centre, RADIUS / EARTH_RADIUS, nest=True))
# winds on the cells inside plus a rim that holds all their neighbours
rim = hp.nside2resol(nside11) * 3
cells = np.sort(hp.query_disc(nside11, centre, RADIUS / EARTH_RADIUS + rim, nest=True))
uv = ds11[["ua", "va"]].isel(cell=cells).transpose("cell", "pressure").load()
div = divergence(uv.ua.values, uv.va.values, cells, 11, inside)  # (cell, pressure)
div_ref = xr.DataArray(div.mean(0), coords={"pressure": uv.pressure}, name="div")
w_ref = ds11["wa_phy"].isel(cell=inside).mean("cell").load()

# check: Gauss, the line integral of the winds around the circle (same area mean)
circ = get_circle(nside11, lon0, lat0, RADIUS)
on_circle = ds11[["ua", "va"]].sel(cell=circ.cell.values).load()
on_circle = on_circle.assign_coords(lon=("cell", circ.lon.values), lat=("cell", circ.lat.values))
div_li = line_int_div(on_circle, circ.weight.values, lon0, lat0, RADIUS)
print("p / hPa, div mean, div line integral / 1e-6 s-1, w / cm s-1")
print(np.c_[div_ref.pressure, div_ref * 1e6, div_li * 1e6, w_ref * 100].round(2))

div_ref, w_ref = (x.sel(pressure=slice(P_TOP, None)) for x in (div_ref, w_ref))
fig, (ax_d, ax_w) = plt.subplots(1, 2, figsize=(7, 4.5), sharey=True, layout="constrained", dpi=DPI)
ax_d.plot(div_ref * 1e6, div_ref.pressure, color=GREY, lw=4)
ax_w.plot(w_ref * 100, w_ref.pressure, color=GREY, lw=4)
ax_d.set(xlabel="Divergence / 10$^{-6}$ s$^{-1}$", ylabel="p / hPa", ylim=(1000, P_TOP))
ax_w.set(xlabel="w / cm s$^{-1}$")
for a in (ax_d, ax_w):
    a.axvline(0, color="k", lw=0.6)
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{OUT}/circle_div_w_ref.png", dpi=DPI)
