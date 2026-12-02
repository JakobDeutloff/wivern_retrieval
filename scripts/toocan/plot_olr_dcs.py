"""Map of OLR with the outlines of the TOOCAN systems (DCS) at one time step.

Usage (toocan env, it reads the Zarr v3 label store):
    /home/m/m301049/.conda/envs/toocan/bin/python scripts/toocan/plot_olr_dcs.py \
        --time 1979-01-02T21:00 --extent 140 190 -10 30

OLR is drawn in grey (cold, high clouds bright, as in IR imagery). Each DCS is
filled semi-transparently with its own colour (colours repeat: they only separate
adjacent systems, TOOCAN splits large cloud shields into many DCS) and outlined.
The --nlabel largest DCS inside the WIVERN circle are numbered with their DCS label
(INT_DCSnumber in the tracking file).
"""

import argparse
from pathlib import Path

import cartopy.crs as ccrs
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

OUTDATA = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
OLR_ZARR = OUTDATA + "jed0001_rlut_hp.zarr"
LABEL_ZARR = OUTDATA + "toocan/TOOCAN_jed0001_1979_nside1024.zarr"
NSIDE = 1024
LON0, LAT0, RADIUS_KM = 163, 9, 400  # WIVERN circle
EARTH_RADIUS_KM = 6371.0

parser = argparse.ArgumentParser()
parser.add_argument("--time", default="1979-01-02T21:00")
parser.add_argument("--extent", nargs=4, type=float, default=[155, 171, 1, 17],
                    metavar=("LONMIN", "LONMAX", "LATMIN", "LATMAX"),
                    help="lon may exceed 180 to cross the date line")
parser.add_argument("--res", type=float, default=0.02, help="plot grid spacing (deg)")
parser.add_argument("--nlabel", type=int, default=8, help="number of DCS in the circle to label")
parser.add_argument("--out", default=None)
args = parser.parse_args()
t = np.datetime64(args.time)

# --- data at one time step -------------------------------------------------
olr = xr.open_zarr(OLR_ZARR)["rlut"].sel(time=t).values  # (12582912,)
lab_ds = xr.open_zarr(LABEL_ZARR)
labels_dom = lab_ds["DCS_number"].sel(time=t).values
labels = np.zeros(hp.nside2npix(NSIDE), dtype=np.int32)  # outside 40S-40N: 0
labels[lab_ds["healpix_index"].values] = labels_dom

# --- nearest HEALPix pixel on a regular lon/lat grid -----------------------
lonmin, lonmax, latmin, latmax = args.extent
lon = np.arange(lonmin, lonmax + args.res / 2, args.res)
lat = np.arange(latmin, latmax + args.res / 2, args.res)
LON, LAT = np.meshgrid(lon, lat)
pix = hp.ang2pix(NSIDE, LON, LAT, nest=True, lonlat=True)
olr_g = olr[pix]
lab_g = labels[pix]

# outline: pixel of a DCS whose neighbour (right or up) has another label
edge = np.zeros_like(lab_g, dtype=bool)
dx = lab_g[:, 1:] != lab_g[:, :-1]
dy = lab_g[1:, :] != lab_g[:-1, :]
edge[:, 1:] |= dx & (lab_g[:, 1:] > 0)
edge[:, :-1] |= dx & (lab_g[:, :-1] > 0)
edge[1:, :] |= dy & (lab_g[1:, :] > 0)
edge[:-1, :] |= dy & (lab_g[:-1, :] > 0)

# DCS touching the circle
disc = hp.query_disc(NSIDE, hp.ang2vec(LON0, LAT0, lonlat=True),
                     RADIUS_KM / EARTH_RADIUS_KM, nest=True)
in_circle, n_in = np.unique(labels[disc], return_counts=True)
n_in, in_circle = n_in[in_circle > 0], in_circle[in_circle > 0]
to_label = in_circle[np.argsort(n_in)[::-1][: args.nlabel]]

# circle outline (great-circle distance RADIUS_KM from the centre)
az = np.linspace(0, 2 * np.pi, 361)
d = RADIUS_KM / EARTH_RADIUS_KM
la0, lo0 = np.deg2rad(LAT0), np.deg2rad(LON0)
c_lat = np.arcsin(np.sin(la0) * np.cos(d) + np.cos(la0) * np.sin(d) * np.cos(az))
c_lon = lo0 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la0),
                         np.cos(d) - np.sin(la0) * np.sin(c_lat))
c_lon, c_lat = np.rad2deg(c_lon), np.rad2deg(c_lat)

# --- plot ------------------------------------------------------------------
data_crs = ccrs.PlateCarree()
proj = ccrs.PlateCarree(central_longitude=0.5 * (lonmin + lonmax))
fig, ax = plt.subplots(figsize=(8, 6.5), subplot_kw={"projection": proj})
ax.set_extent(args.extent, crs=data_crs)

im = ax.pcolormesh(lon, lat, olr_g, cmap="gray_r", vmin=80, vmax=320,
                   transform=data_crs, shading="nearest", rasterized=True)
# fill: label -> one of 20 colours, shuffled so that neighbouring labels differ
shuffle = np.random.default_rng(0).permutation(int(labels.max()) + 1) % 20
ax.pcolormesh(lon, lat, np.ma.masked_where(lab_g == 0, shuffle[lab_g]), cmap="tab20",
              vmin=-0.5, vmax=19.5, alpha=0.45, transform=data_crs,
              shading="nearest", rasterized=True)
ax.pcolormesh(lon, lat, np.ma.masked_where(~edge, edge), cmap="gray", vmin=0, vmax=2,
              transform=data_crs, shading="nearest", rasterized=True)  # dark grey edges
ax.plot(c_lon, c_lat, color="#f2a900", lw=2, transform=data_crs)

# number the DCS in the circle at their centroid inside the plotted region
for l in to_label:
    m = lab_g == l
    if m.any():
        ax.text(LON[m].mean(), LAT[m].mean(), str(l), transform=data_crs,
                fontsize=8, ha="center", va="center", color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

ax.coastlines(color="#4a90d9", lw=0.8)
gl = ax.gridlines(draw_labels=True, color="k", alpha=0.2, lw=0.5)
gl.top_labels = gl.right_labels = False

cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.7, pad=0.08, aspect=40)
cb.set_label("OLR / W m$^{-2}$")
ax.plot([], [], color="0.5", lw=2, label="TOOCAN DCS (fill colours repeat)")
ax.plot([], [], color="#f2a900", lw=2, label=f"{RADIUS_KM} km circle")
ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
ax.set_title(f"OLR and TOOCAN systems, {str(t)[:16].replace('T', ' ')} UTC")

out = Path(args.out or f"plots/olr_dcs_{str(t)[:16].replace(':', '')}.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"saved {out} | {in_circle.size} DCS in circle, labelled: {to_label.tolist()}")
