"""Animation of OLR with the TOOCAN systems (DCS) over the tropics, all time steps.

Same look as plot_olr_dcs.py: OLR in grey (cold clouds bright), each DCS filled
semi-transparently (a DCS keeps its colour in every frame; colours repeat across
DCS), outlines only with --edges (too thin at global scale). Map centred on the Pacific.

Usage (toocan env, it reads the Zarr v3 label store):
    /home/m/m301049/.conda/envs/toocan/bin/python scripts/toocan/animate_olr_dcs.py
    # one frame only, to check the look:
    ... animate_olr_dcs.py --frame 42
"""

import argparse
import shutil
from pathlib import Path

import cartopy.crs as ccrs
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

OUTDATA = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
OLR_ZARR = OUTDATA + "jed0001_rlut_hp.zarr"
LABEL_ZARR = OUTDATA + "toocan/TOOCAN_jed0001_1979_nside1024.zarr"
NSIDE = 1024
CLON = 180  # central longitude of the map

parser = argparse.ArgumentParser()
parser.add_argument("--latmax", type=float, default=40)
parser.add_argument("--res", type=float, default=0.08, help="plot grid spacing (deg)")
parser.add_argument("--fps", type=float, default=4)
parser.add_argument("--alpha", type=float, default=0.7, help="opacity of the DCS fill")
parser.add_argument("--edges", action="store_true", help="draw DCS outlines")
parser.add_argument("--dpi", type=int, default=200)
parser.add_argument("--frame", type=int, default=None, help="save only this time index as PNG")
parser.add_argument("--out", default="plots/olr_dcs_tropics.mp4")
args = parser.parse_args()

olr_da = xr.open_zarr(OLR_ZARR)["rlut"]
lab_ds = xr.open_zarr(LABEL_ZARR)
lab_da = lab_ds["DCS_number"]
dom_idx = lab_ds["healpix_index"].values
times = lab_da["time"].values
assert np.array_equal(times, olr_da.sel(time=times)["time"].values)

# --- regular grid in map coordinates (lon relative to CLON) ----------------
r = args.res
x = np.arange(-180 + r / 2, 180, r)
y = np.arange(-args.latmax + r / 2, args.latmax, r)
X, Y = np.meshgrid(x, y)
pix = hp.ang2pix(NSIDE, X + CLON, Y, nest=True, lonlat=True)

shuffle = np.random.default_rng(0).permutation(int(lab_da.max().compute()) + 1) % 20
labels = np.zeros(hp.nside2npix(NSIDE), dtype=np.int32)


def fields(i):
    """OLR, DCS colour index (masked) and edge mask on the plot grid at time index i."""
    olr_g = olr_da.sel(time=times[i]).values[pix]
    labels[dom_idx] = lab_da.isel(time=i).values
    lab_g = labels[pix]
    edge = np.zeros(lab_g.shape, dtype=bool)
    dx = lab_g[:, 1:] != lab_g[:, :-1]
    dy = lab_g[1:, :] != lab_g[:-1, :]
    edge[:, 1:] |= dx & (lab_g[:, 1:] > 0)
    edge[:, :-1] |= dx & (lab_g[:, :-1] > 0)
    edge[1:, :] |= dy & (lab_g[1:, :] > 0)
    edge[:-1, :] |= dy & (lab_g[:-1, :] > 0)
    fill = np.ma.masked_where(lab_g == 0, shuffle[lab_g])
    return olr_g, fill, np.ma.masked_where(~edge, edge)


# --- figure ------------------------------------------------------------------
proj = ccrs.PlateCarree(central_longitude=CLON)
fig, ax = plt.subplots(figsize=(16, 4.6), subplot_kw={"projection": proj})
ext = [-180, 180, -args.latmax, args.latmax]
ax.set_extent(ext, crs=proj)
olr_g, fill, edge = fields(args.frame or 0)
kw = dict(origin="lower", extent=ext, transform=proj, interpolation="nearest")
im = ax.imshow(olr_g, cmap="gray_r", vmin=80, vmax=320, **kw)
im_fill = ax.imshow(fill, cmap="tab20", vmin=-0.5, vmax=19.5, alpha=args.alpha, **kw)
im_edge = ax.imshow(edge, cmap="gray", vmin=0, vmax=2, **kw)
im_edge.set_visible(args.edges)
ax.coastlines(color="#4a90d9", lw=0.6)
gl = ax.gridlines(draw_labels=True, color="k", alpha=0.2, lw=0.5)
gl.top_labels = gl.right_labels = False

cb = fig.colorbar(im, ax=ax, orientation="vertical", shrink=0.85, pad=0.01, aspect=25)
cb.set_label("OLR / W m$^{-2}$")
title = ax.set_title("")


def draw(i):
    if i != (args.frame or 0):
        o, f, e = fields(i)
        im.set_data(o)
        im_fill.set_data(f)
        im_edge.set_data(e)
    title.set_text(f"jed0001 OLR and TOOCAN systems, "
                   f"{str(times[i])[:16].replace('T', ' ')} UTC")
    return im, im_fill, im_edge, title


out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
if args.frame is not None:
    draw(args.frame)
    png = out.with_name(f"{out.stem}_frame{args.frame:02d}.png")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    print(f"saved {png}")
else:
    matplotlib.rcParams["animation.ffmpeg_path"] = shutil.which("ffmpeg") or \
        "/sw/spack-levante/mambaforge-23.1.0-1-Linux-x86_64-3boc6i/bin/ffmpeg"
    writer = animation.FFMpegWriter(fps=args.fps, codec="libx264",
                                    extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, out, dpi=args.dpi):
        for i in range(len(times)):
            draw(i)
            writer.grab_frame()
            print(f"frame {i + 1}/{len(times)} {times[i]}", flush=True)
    print(f"saved {out}")
