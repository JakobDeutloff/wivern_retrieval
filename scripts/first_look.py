# %% imports
# Retrieval test of area-mean divergence and vertical velocity on a 400 km circle
# (WIVERN-like scan) in a storm-resolving ICON snapshot on the HEALPix grid.
# All figures for presentation/wivern_divergence.pptx are written to PLOT_DIR.
import sys

import cartopy.crs as ccrs
import healpy as hp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from easygems.healpix import get_nside
from easygems.resample import HEALPixResampler
from easygems.show import map_show

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.circle import (
    get_circle, subsample_circle, line_int_div, lin_reg_div,
    density, to_half_levels, omega, w_from_omega, EARTH_RADIUS, G,
)

# %% settings and helpers
# circle (WIVERN scan): centre and radius
LON0, LAT0, RADIUS = 163, 9, 400_000  # deg, deg, m

# output directory for figures and MPI-M colours
PLOT_DIR = "/home/m/m301049/wivern_retrieval/plots"
TEAL, ORANGE, GREY = "#006C66", "#EF7C00", "#8C8C8C"
plt.rcParams.update({"font.size": 12})


def circle_points(lon0, lat0, radius, n=720):
    """lon, lat (deg) of a closed spherical circle of given radius (m), for plotting."""
    delta, phi0, lam0 = radius / EARTH_RADIUS, np.deg2rad(lat0), np.deg2rad(lon0)
    theta = np.linspace(0, 2 * np.pi, n)
    phi = np.arcsin(np.sin(phi0) * np.cos(delta) + np.cos(phi0) * np.sin(delta) * np.cos(theta))
    lam = lam0 + np.arctan2(np.sin(theta) * np.sin(delta) * np.cos(phi0),
                            np.cos(delta) - np.sin(phi0) * np.sin(phi))
    return np.rad2deg(lam), np.rad2deg(phi)


def cell_polygons(nside, cells):
    """Corner lon/lat (deg) of HEALPix cells (nested), shape (n, 4, 2)."""
    xyz = hp.boundaries(nside, cells, step=1, nest=True)  # (n, 3, 4)
    b_lon, b_lat = hp.vec2ang(np.moveaxis(xyz, 1, 2).reshape(-1, 3), lonlat=True)
    return np.stack([b_lon, b_lat], axis=-1).reshape(len(cells), 4, 2)


# %% load data: one HEALPix snapshot (1979-01-02 21 UTC) with 2D and 3D fields
path = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
ds = xr.open_dataset(path + "merged_hp_one_ts.nc")

# %% attach cell-centre lon/lat (nested ordering; position along `cell` = pixel id)
nside = get_nside(ds)
lon, lat = hp.pix2ang(nside, np.arange(ds.sizes["cell"]), nest=True, lonlat=True)
ds = ds.assign_coords(lon=("cell", lon), lat=("cell", lat))
ds = ds.drop_vars(["elon", "elat", "vlon", "vlat"])
hp_resampler = HEALPixResampler(nside=nside)

# %% select the cells on the circle and the cells inside it
# cells crossed by the circle, ordered clockwise from north, with arc weights
circ = get_circle(nside, LON0, LAT0, RADIUS)
ds_circle = ds.isel(cell=circ["cell"].values)
# distance along the circle (centre of each cell's arc), starting north, clockwise
along = (np.cumsum(circ["dl"].values) - 0.5 * circ["dl"].values) / 1e3  # km

# cells whose centre lies inside the circle (for the model reference)
cell_indices = hp.query_disc(
    nside, hp.ang2vec(LON0, LAT0, lonlat=True), RADIUS / EARTH_RADIUS, nest=True, inclusive=False
)
ds_in_circle = ds.isel(cell=cell_indices)

# circle outlines for plotting: through the cell centres, and the exact circle
circle_lon = np.append(circ["lon"].values, circ["lon"].values[0])
circle_lat = np.append(circ["lat"].values, circ["lat"].values[0])
exact_lon, exact_lat = circle_points(LON0, LAT0, RADIUS)

# %% map: global OLR
fig = plt.figure(figsize=(10, 5))
im = map_show(ds["rlut"], resampler=hp_resampler, cmap="magma")
fig.colorbar(im, orientation="horizontal", label="OLR / W m$^{-2}$", aspect=40, shrink=0.8, pad=0.05)
fig.savefig(f"{PLOT_DIR}/global_olr.png", dpi=300, bbox_inches="tight")

# %% map: OLR in the tropical West Pacific with the circle
fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.set_extent([120, 170, -25, 20], crs=ccrs.PlateCarree())
im = map_show(ds["rlut"], resampler=hp_resampler, ax=ax, cmap="magma")
ax.coastlines()
fig.colorbar(im, orientation="horizontal", label="OLR / W m$^{-2}$", aspect=40, shrink=0.6, pad=0.07)
gl = ax.gridlines(draw_labels=True, color="k", linewidth=0)
gl.top_labels = False
gl.right_labels = False
ax.plot(circle_lon, circle_lat, color="white", linewidth=2, transform=ccrs.PlateCarree())
fig.savefig(f"{PLOT_DIR}/twp_olr.png", dpi=300, bbox_inches="tight")

# %% map: total water path with the circle (slide "WIVERN sampling pattern")
twp = sum(ds[v] for v in ["cllvi", "clivi", "qrvi", "qsvi", "qgvi"])  # kg m-2

fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": ccrs.PlateCarree()})
ax.set_extent([153, 173, -1, 19], crs=ccrs.PlateCarree())
im = map_show(twp.where(twp > 0), resampler=hp_resampler, ax=ax, cmap="Blues",
              norm=mpl.colors.LogNorm(vmin=1e-2, vmax=10))
ax.plot(exact_lon, exact_lat, color=ORANGE, linewidth=2.5, transform=ccrs.PlateCarree())
ax.coastlines(color="grey", linewidth=0.5)
fig.colorbar(im, orientation="horizontal", label="Total water path / kg m$^{-2}$",
             aspect=40, shrink=0.8, pad=0.04)
fig.savefig(f"{PLOT_DIR}/sampling_twp.png", dpi=300, bbox_inches="tight")

# %% map: OLR with the circle and a close-up of the HEALPix cells on it (slide "Example system")
ZOOM = [165.9, 167.3, 8.3, 9.7]  # close-up on the eastern edge of the circle
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), subplot_kw={"projection": ccrs.PlateCarree()},
                         gridspec_kw={"width_ratios": [1, 1]})

# left: the system with the circle and the close-up box
ax = axes[0]
ax.set_extent([156, 170, 2, 16], crs=ccrs.PlateCarree())
im = map_show(ds["rlut"], resampler=hp_resampler, ax=ax, cmap="magma", vmin=80, vmax=300)
ax.plot(exact_lon, exact_lat, color="white", linewidth=1.5, transform=ccrs.PlateCarree())
ax.add_patch(mpl.patches.Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2],
                                   fill=False, edgecolor=ORANGE, linewidth=2, transform=ccrs.PlateCarree()))
gl = ax.gridlines(draw_labels=True, color="k", linewidth=0)
gl.top_labels = gl.right_labels = False

# right: close-up drawn on the native HEALPix cells (no resampling), circle cells outlined
ax = axes[1]
ax.set_extent(ZOOM, crs=ccrs.PlateCarree())
zoom_centre = hp.ang2vec(np.mean(ZOOM[:2]), np.mean(ZOOM[2:]), lonlat=True)
zoom_cells = hp.query_disc(nside, zoom_centre, np.deg2rad(1.2), nest=True)
ax.add_collection(mpl.collections.PolyCollection(
    cell_polygons(nside, zoom_cells), array=ds["rlut"].values[zoom_cells], cmap="magma",
    norm=mpl.colors.Normalize(80, 300), edgecolor="face", linewidth=0.2,
    transform=ccrs.PlateCarree()))
in_zoom = ((circ["lon"] > ZOOM[0] - 0.2) & (circ["lon"] < ZOOM[1] + 0.2)
           & (circ["lat"] > ZOOM[2] - 0.2) & (circ["lat"] < ZOOM[3] + 0.2)).values
ax.add_collection(mpl.collections.PolyCollection(
    cell_polygons(nside, circ["cell"].values[in_zoom]), facecolor="none", edgecolor="white",
    linewidth=1.2, transform=ccrs.PlateCarree()))
ax.plot(exact_lon, exact_lat, color=ORANGE, linewidth=2, transform=ccrs.PlateCarree())
for spine in ax.spines.values():
    spine.set_edgecolor(ORANGE)
    spine.set_linewidth(2)
fig.colorbar(im, ax=axes, orientation="horizontal", label="OLR / W m$^{-2}$",
             aspect=50, shrink=0.6, pad=0.06)
fig.savefig(f"{PLOT_DIR}/example_system.png", dpi=300, bbox_inches="tight")

# %% map: check of the cells inside the circle
fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.set_extent([120, 170, -25, 20], crs=ccrs.PlateCarree())
# a partial HEALPix field needs its pixel ids as `cell` coordinate for map_show
im = map_show(ds_in_circle["rlut"].assign_coords(cell=cell_indices), resampler=hp_resampler,
              ax=ax, cmap="magma")
ax.coastlines()
gl = ax.gridlines(draw_labels=True, color="k", linewidth=0)
gl.top_labels = False
gl.right_labels = False
ax.plot(circle_lon, circle_lat, color="red", linewidth=2, transform=ccrs.PlateCarree())
fig.savefig(f"{PLOT_DIR}/twp_olr_in_circle.png", dpi=300, bbox_inches="tight")

# %% clouds on the circle: total condensate vs distance along the circle and height
fig, ax = plt.subplots(figsize=(10, 4.5))
norm = mpl.colors.LogNorm(vmin=1e-8, vmax=1e-3)
cond = ds_circle["clw"] + ds_circle["cli"] + ds_circle["qr"] + ds_circle["qg"] + ds_circle["qs"]
z_circle_km = ds_circle["zg"].mean("cell").values / 1e3
mesh = ax.pcolormesh(along, z_circle_km, cond.where(cond >= 1e-8), cmap="Blues", norm=norm, shading="nearest")
ax.set_ylim([0, 18])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("Distance along circle / km")
cb = fig.colorbar(mesh, orientation="vertical", label="Total condensate / kg kg$^{-1}$", pad=0.02)
cb.set_ticks([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
fig.savefig(f"{PLOT_DIR}/circle_condensate.png", dpi=300, bbox_inches="tight")

# %% model reference: circle-mean profiles from the cells inside the circle
# vertical grid, pressure and density on half levels (profiles top to bottom)
mean_in = ds_in_circle[["pfull", "ta", "hus", "ps", "zg", "zghalf"]].mean("cell").load()
zghalf = mean_in["zghalf"].values
z_full_km = mean_in["zg"].values / 1e3
z_half_km = zghalf / 1e3
p_half = to_half_levels(mean_in["pfull"], zghalf, log=True, surface=float(mean_in["ps"]))
rho_half = to_half_levels(density(mean_in), zghalf)

# mean w in the circle, omega = -rho g w and the divergence D = -d(omega)/dp
mean_profile = ds_in_circle["wa"].mean("cell")
w_true = mean_profile.values
omega_true = -rho_half * G * w_true
div_true = (omega_true[:-1] - omega_true[1:]) / (p_half[1:] - p_half[:-1])

# %% winds and cloud mask on the circle
data_circle = ds_circle[["ua", "va", "clw", "cli", "qr", "qs", "qg"]].load()
# cloud mask: True where the total condensate is at least 1e-8 kg/kg
CLOUD_THRESHOLD = 1e-8  # kg kg-1
condensate = sum(data_circle[v] for v in ["clw", "cli", "qr", "qs", "qg"])
data_circle["cloud_mask"] = condensate >= CLOUD_THRESHOLD

# %% divergence from all cells on the circle: line integral vs linear regression
div_li = line_int_div(data_circle, circ["weight"], LON0, LAT0, RADIUS)
div_lr = lin_reg_div(data_circle, circ["weight"], LON0, LAT0)

# common x-limits for the divergence plots, from the plotted height range
xmax = 1.3e6 * np.abs(div_true[z_full_km < 18]).max()

fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(div_true * 1e6, z_full_km, label="model", color=GREY, linewidth=4)
ax.plot(div_li * 1e6, z_full_km, label="line integral", color=TEAL, linewidth=1.5)
ax.plot(div_lr * 1e6, z_full_km, label="linear regression", color=ORANGE, linestyle="--", linewidth=1.5)
ax.axvline(0, color="grey", linewidth=0.5)
ax.set_xlim([-xmax, xmax])
ax.set_ylim([0, 18])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("Divergence / 10$^{-6}$ s$^{-1}$")
ax.legend(loc="upper left", frameon=False)
fig.savefig(f"{PLOT_DIR}/divergence_all.png", dpi=300, bbox_inches="tight")

# %% divergence from fewer and fewer evenly spread points on the circle
n_points = [circ.sizes["cell"], 125, 50, 20, 8]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(n_points)))

fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True, sharex=True)
for n, color in zip(n_points, colors):
    sub = subsample_circle(circ, n)
    data_sub = data_circle.isel(cell=sub["position"].values)
    div_sub = {
        "Line integral": line_int_div(data_sub, sub["weight"], LON0, LAT0, RADIUS),
        "Linear regression": lin_reg_div(data_sub, sub["weight"], LON0, LAT0),
    }
    for ax, (title, d) in zip(axes, div_sub.items()):
        ax.plot(d * 1e6, z_full_km, color=color, label=f"{n} points")
        ax.set_title(title)
for ax in axes:
    ax.plot(div_true * 1e6, z_full_km, color=GREY, linewidth=4, alpha=0.6, label="model", zorder=0)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Divergence / 10$^{-6}$ s$^{-1}$")
axes[0].set_xlim([-xmax, xmax])
axes[0].set_ylim([0, 18])
axes[0].set_ylabel("Height / km")
axes[1].legend(frameon=False)
fig.savefig(f"{PLOT_DIR}/divergence_subsets.png", dpi=300, bbox_inches="tight")

# %% WIVERN-like sampling: one point per 12 km footprint, noisy winds, with/without cloud mask
FOOTPRINT = 12_000  # m
NOISE_STD = 3.0  # m s-1, Gaussian error on each horizontal wind component
N_REALISATIONS = 200
n_wivern = int(round(circ.attrs["perimeter"] / FOOTPRINT))
sub = subsample_circle(circ, n_wivern)  # TODO: subsample should have the option to average over blocks, which is necessary for wivern footprint
data_wivern = data_circle.isel(cell=sub["position"].values)
n_cloudy = data_wivern["cloud_mask"].sum("cell")  # cloudy points per level

rng = np.random.default_rng(42)


def add_noise(data):
    """Add Gaussian noise (NOISE_STD) to both horizontal wind components."""
    return data.assign(
        ua=data["ua"] + rng.normal(0, NOISE_STD, data["ua"].shape),
        va=data["va"] + rng.normal(0, NOISE_STD, data["va"].shape),
    )


# ensembles of noise realisations: all points / cloudy points only
# (with the cloud mask, the weights are recomputed per level in lin_reg_div)
div_ens = {"all": [], "cloudy": []}
for _ in range(N_REALISATIONS):
    noisy = add_noise(data_wivern)
    div_ens["all"].append(lin_reg_div(noisy, sub["weight"], LON0, LAT0).values)
    div_ens["cloudy"].append(
        lin_reg_div(noisy, sub["weight"], LON0, LAT0, mask=data_wivern["cloud_mask"]).values
    )
div_ens = {k: np.stack(v) for k, v in div_ens.items()}  # (realisation, height)
# omega = -int D dp from the surface, and w = -omega / (rho g)
omega_ens = {k: np.stack([omega(d, p_half) for d in v]) for k, v in div_ens.items()}
w_ens = {k: w_from_omega(v, rho_half) for k, v in omega_ens.items()}

# line styles of the two WIVERN estimates, shared by the plots below
wivern_lines = {
    "all": dict(color=TEAL, label=f"{NOISE_STD:.0f} m s$^{{-1}}$ noise, all {n_wivern} points"),
    "cloudy": dict(color=ORANGE, label=f"{NOISE_STD:.0f} m s$^{{-1}}$ noise, cloudy points only"),
}
noise_note = f"mean $\\pm$ std of {N_REALISATIONS} realisations, {NOISE_STD:.0f} m s$^{{-1}}$ noise"

# only plot the levels inside the plotted height range (values aloft can be extreme)
plot_full = z_full_km <= 18
plot_half = z_half_km <= 18


def plot_ensemble(ax, ens, z, scale, sel, **kwargs):
    """Mean of an ensemble as a line, +- one standard deviation as shading."""
    mean, std = ens.mean(0)[sel] * scale, ens.std(0)[sel] * scale
    ax.fill_betweenx(z[sel], mean - std, mean + std, color=kwargs["color"], alpha=0.25, linewidth=0)
    ax.plot(mean, z[sel], linewidth=1.5, **kwargs)


# %% WIVERN divergence: model vs noisy estimates with and without cloud mask
fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(div_true[plot_full] * 1e6, z_full_km[plot_full], label="model",
        color=GREY, linewidth=4)
for key, style in wivern_lines.items():
    plot_ensemble(ax, div_ens[key], z_full_km, 1e6, plot_full, **style)
ax.axvline(0, color="grey", linewidth=0.5)
ax.set_xlim([-xmax, xmax])
ax.set_ylim([0, 18])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("Divergence / 10$^{-6}$ s$^{-1}$")
ax.legend(loc="upper left", fontsize=10, frameon=False)
fig.savefig(f"{PLOT_DIR}/divergence_wivern.png", dpi=300, bbox_inches="tight")

# %% WIVERN pressure velocity omega: model vs noisy estimates
HPA_PER_HOUR = 3600 / 100
fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(omega_true[plot_half] * HPA_PER_HOUR, z_half_km[plot_half], label="model (-$\\rho$ g w)",
        color="grey", linewidth=3)
for key, style in wivern_lines.items():
    plot_ensemble(ax, omega_ens[key], z_half_km, HPA_PER_HOUR, plot_half, **style)
ax.axvline(0, color="grey", linewidth=0.5)
ax.set_ylim([0, 18])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("$\\omega$ / hPa h$^{-1}$")
ax.set_title(f"WIVERN sampling ({FOOTPRINT / 1e3:.0f} km footprint)\n{noise_note}", fontsize=9)
ax.legend(loc="lower left", fontsize=8)
fig.savefig(f"{PLOT_DIR}/omega_wivern.png", dpi=300, bbox_inches="tight")

# %% WIVERN vertical velocity w: model vs noisy estimates
fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(w_true[plot_half] * 100, z_half_km[plot_half], label="model", color=GREY, linewidth=4)
for key, style in wivern_lines.items():
    plot_ensemble(ax, w_ens[key], z_half_km, 100, plot_half, **style)
ax.axvline(0, color="grey", linewidth=0.5)
ax.set_ylim([0, 18])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("w / cm s$^{-1}$")
ax.legend(loc="lower right", fontsize=10, frameon=False)
fig.savefig(f"{PLOT_DIR}/w_wivern.png", dpi=300, bbox_inches="tight")

# %%
