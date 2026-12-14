# %% imports
# Retrieval test of area-mean divergence on a 400 km circle (WIVERN-like scan)
# in a storm-resolving ICON snapshot (jed0001, 1979-01-02 21 UTC, HEALPix zoom 10).
# Figures for the second WIVERN presentation go to PRES_DIR (prefix jed0001_).
#
# Reference ("model"): the circle-mean w and the divergence from its vertical
# derivative, D = -d(omega)/dp with omega = -rho g w. The retrieval: the line
# integral of the normal wind around the circle (Gauss), from all cells on the
# circle, without and with WIVERN-like noise, and with noise from ten points or
# from the cloudy cells only.
#
# Env: hackathon3 (reads the Zarr v3 TOOCAN labels; main has zarr 2):
#   /home/m/m301049/.conda/envs/hackathon3/bin/python scripts/wivern_retrieval/first_look.py
import os
import sys

# hackathon3: cartopy would pick up an old system proj.db
os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = "/home/m/m301049/.conda/envs/hackathon3/share/proj"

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
    get_circle, subsample_circle, line_int_div, density, to_half_levels, EARTH_RADIUS, G,
)
from src.dcs import toocan_objects
from src.healpix_tools import block_mean, resolution
from src.plotting import PLOT_DIR, draw_objects, global_axes

# %% settings and helpers
# circle (WIVERN scan): centre and radius
LON0, LAT0, RADIUS = 163, 9, 400_000  # deg, deg, m

PRES_DIR = f"{PLOT_DIR}/presentation_wivern_1"
DPI = 300  # also the resolution at which map_show samples the fields
BLACK, PURPLE, TEAL = "k", "#8E44AD", "#006C66"
CIRCLE_COLOR = "#00c853"
Z_MAX = 18  # km, top of the profile plots
plt.rcParams.update({"font.size": 12})


def circle_points(lon0, lat0, radius, n=720):
    """lon, lat (deg) of a closed spherical circle of given radius (m), for plotting."""
    delta, phi0, lam0 = radius / EARTH_RADIUS, np.deg2rad(lat0), np.deg2rad(lon0)
    theta = np.linspace(0, 2 * np.pi, n)
    phi = np.arcsin(np.sin(phi0) * np.cos(delta) + np.cos(phi0) * np.sin(delta) * np.cos(theta))
    lam = lam0 + np.arctan2(np.sin(theta) * np.sin(delta) * np.cos(phi0),
                            np.cos(delta) - np.sin(phi0) * np.sin(phi))
    return np.rad2deg(lam), np.rad2deg(phi)


# %% load data: one HEALPix snapshot (1979-01-02 21 UTC) with 2D and 3D fields
path = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
ds = xr.open_dataset(path + "merged_hp_one_ts.nc")
TIME = ds.time.values.ravel()[0]

# %% attach cell-centre lon/lat (nested ordering; position along `cell` = pixel id)
nside = get_nside(ds)
lon, lat = hp.pix2ang(nside, np.arange(ds.sizes["cell"]), nest=True, lonlat=True)
ds = ds.assign_coords(lon=("cell", lon), lat=("cell", lat))
ds = ds.drop_vars(["elon", "elat", "vlon", "vlat"])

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
exact_lon, exact_lat = circle_points(LON0, LAT0, RADIUS)

# %% w near 300 hPa and the TOOCAN DCS at this time
# Full level 55 is ~300 hPa (9.6 km) in the tropical mean (30S-30N); w there is the
# mean of the half levels around it. Read only these levels: the file is not
# chunked, so reading sparse cells over all levels reads the whole variable.
K300 = 55
ZOOM_HI, ZOOM_LO = 10, 3
w300 = {ZOOM_HI: ds["wa"].isel(height_2=[K300, K300 + 1]).values.astype("f8").mean(0)}
w300[ZOOM_LO] = block_mean(w300[ZOOM_HI], ZOOM_HI, ZOOM_LO)
toocan_store = f"{path}toocan/TOOCAN_jed0001_1979_nside1024.zarr"
dcs_labels, dcs_area, _ = toocan_objects("jed0001", TIME, store=toocan_store, zoom=ZOOM_HI)
in_dcs = dcs_labels[cell_indices] >= 0
print(f"{dcs_area.size} TOOCAN DCS; {np.unique(dcs_labels[cell_indices][in_dcs]).size} of them "
      f"cover {in_dcs.mean():.0%} of the circle")

# %% global w300: zoom 10 next to zoom 3, without and with the TOOCAN DCS
VMAX_W = {ZOOM_HI: 1.0, ZOOM_LO: 0.05}  # m s-1, as for hsc0021
for with_dcs in (False, True):
    fig = plt.figure(figsize=(12, 3.6), layout="constrained", dpi=DPI)
    for i, z in enumerate((ZOOM_HI, ZOOM_LO)):
        ax = global_axes(fig, 1, 2, i + 1)
        im = map_show(w300[z], resampler=HEALPixResampler(nside=hp.order2nside(z)), ax=ax,
                      cmap="RdBu_r", vmin=-VMAX_W[z], vmax=VMAX_W[z], interpolation="nearest")
        if with_dcs and z == ZOOM_HI:
            draw_objects(ax, dcs_labels)
        ax.set_title(f"~{resolution(z):.0f} km")
        fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, extend="both",
                     label="$w_{300}$ / m s$^{-1}$")
    fig.savefig(f"{PRES_DIR}/jed0001_w300_z10_z3{'_dcs' if with_dcs else ''}.png", dpi=DPI)

# %% plot: w300 and OLR around the circle
MARGIN = 1.5  # deg
extent = [exact_lon.min() - MARGIN, exact_lon.max() + MARGIN,
          exact_lat.min() - MARGIN, exact_lat.max() + MARGIN]
VMAX_ZOOM = 2.0  # m s-1, as for the hsc0021 close-up
crs = ccrs.PlateCarree()
olr = ds["rlut"].values  # W m-2, one 2D field (fast read)
panels = [
    (w300[ZOOM_HI], dict(cmap="RdBu_r", vmin=-VMAX_ZOOM, vmax=VMAX_ZOOM),
     "$w_{300}$ / m s$^{-1}$", "both"),
    (olr, dict(cmap="magma", vmin=80, vmax=300), "OLR / W m$^{-2}$", "neither"),
]
fig = plt.figure(figsize=(11, 5.6), layout="constrained", dpi=DPI)
for i, (field, style, label, extend) in enumerate(panels):
    ax = fig.add_subplot(1, 2, i + 1, projection=ccrs.PlateCarree(central_longitude=LON0))
    ax.set_extent(extent, crs=crs)
    im = map_show(field, resampler=HEALPixResampler(nside=nside), ax=ax, interpolation="nearest",
                  **style)
    ax.plot(exact_lon, exact_lat, color=CIRCLE_COLOR, lw=2.5, transform=crs)
    ax.coastlines(lw=0.6, color="0.3")
    gl = ax.gridlines(crs=crs, draw_labels=True, lw=0.3, color="0.5", alpha=0.5,
                      xlocs=np.arange(-180, 181, 2), ylocs=np.arange(-90, 91, 2))
    gl.top_labels = gl.right_labels = False
    gl.left_labels = i == 0
    if i == 0:
        ax.legend(handles=[plt.Line2D([], [], color=CIRCLE_COLOR, lw=2.5, label="WIVERN")],
                  loc="upper right", framealpha=0.9)
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.7, extend=extend, label=label)
fig.savefig(f"{PRES_DIR}/jed0001_w300_circle.png", dpi=DPI)

# %% plot: clouds on the circle: total condensate vs distance along the circle and height
fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
norm = mpl.colors.LogNorm(vmin=1e-8, vmax=1e-3)
cond = ds_circle["clw"] + ds_circle["cli"] + ds_circle["qr"] + ds_circle["qg"] + ds_circle["qs"]
z_circle_km = ds_circle["zg"].mean("cell").values / 1e3
mesh = ax.pcolormesh(along, z_circle_km, cond.where(cond >= 1e-8), cmap="Blues", norm=norm,
                     shading="nearest")
ax.set_ylim([0, Z_MAX])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("Distance along circle / km")
cb = fig.colorbar(mesh, orientation="vertical", label="Condensate / kg kg$^{-1}$", pad=0.02)
cb.set_ticks([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
fig.savefig(f"{PRES_DIR}/jed0001_circle_condensate.png", dpi=DPI)

# %% model reference: circle-mean w and the divergence from its vertical derivative
# vertical grid, pressure and density on half levels (profiles top to bottom)
mean_in = ds_in_circle[["pfull", "ta", "hus", "ps", "zg", "zghalf"]].mean("cell").load()
zghalf = mean_in["zghalf"].values
z_full_km = mean_in["zg"].values / 1e3
z_half_km = zghalf / 1e3
p_half = to_half_levels(mean_in["pfull"], zghalf, log=True, surface=float(mean_in["ps"]))
rho_half = to_half_levels(density(mean_in), zghalf)

# mean w in the circle, omega = -rho g w and the divergence D = -d(omega)/dp,
# i.e. D = -1/rho d(rho w)/dz (labelled so in the plots: it comes from w-bar)
W_DIV = r"$-\rho^{-1}\,d(\rho\overline{w})/dz$"
w_true = ds_in_circle["wa"].mean("cell").values
omega_true = -rho_half * G * w_true
div_true = (omega_true[:-1] - omega_true[1:]) / (p_half[1:] - p_half[:-1])

# only plot the levels inside the plotted height range (values aloft can be extreme)
plot_full = z_full_km <= Z_MAX
plot_half = z_half_km <= Z_MAX


def profile_axes(xlabel, ylabel=True):
    """Axes for a profile up to Z_MAX with a zero line; one frame for all
    divergence slides (same figsize, no tight bbox)."""
    fig, ax = plt.subplots(figsize=(5, 6), layout="constrained")
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_ylim([0, Z_MAX])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel("Height / km")
    return fig, ax


# %% plot: model reference: circle-mean w and divergence
fig, (ax_w, ax_d) = plt.subplots(1, 2, figsize=(8, 6), sharey=True, layout="constrained")
ax_w.plot(w_true[plot_half] * 100, z_half_km[plot_half], color=BLACK, lw=1.5)
ax_d.plot(div_true[plot_full] * 1e6, z_full_km[plot_full], color=BLACK, lw=1.5)
ax_w.set(xlabel="w / cm s$^{-1}$", ylabel="Height / km", ylim=(0, Z_MAX))
ax_d.set(xlabel="Divergence / 10$^{-6}$ s$^{-1}$")
for ax in (ax_w, ax_d):
    ax.axvline(0, color="0.6", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{PRES_DIR}/jed0001_circle_w_div.png", dpi=DPI)

# %% winds and cloud mask on the circle
data_circle = ds_circle[["ua", "va", "clw", "cli", "qr", "qs", "qg"]].load()
# cloud mask: True where the total condensate is at least 1e-8 kg/kg
CLOUD_THRESHOLD = 1e-8  # kg kg-1
condensate = sum(data_circle[v] for v in ["clw", "cli", "qr", "qs", "qg"])
data_circle["cloud_mask"] = condensate >= CLOUD_THRESHOLD

# line integral from all cells on the circle, no noise
div_li = line_int_div(data_circle, circ["weight"], LON0, LAT0, RADIUS).values

# %% WIVERN-like noise on the winds: all cells on the circle, ten points, or the
# cloudy cells only (weights recomputed per level in line_int_div)
NOISE_STD = 3.0  # m s-1, Gaussian error on each horizontal wind component
N_REALISATIONS = 200
N_FEW = 10
n_all = circ.sizes["cell"]
samples = {"all": circ, "few": subsample_circle(circ, N_FEW)}
data = {"all": data_circle, "few": data_circle.isel(cell=samples["few"]["position"].values)}

rng = np.random.default_rng(42)


def add_noise(d):
    """Add Gaussian noise (NOISE_STD) to both horizontal wind components."""
    return d.assign(ua=d["ua"] + rng.normal(0, NOISE_STD, d["ua"].shape),
                    va=d["va"] + rng.normal(0, NOISE_STD, d["va"].shape))


def li(d, sample, mask=None):
    return line_int_div(d, sample["weight"], LON0, LAT0, RADIUS, mask=mask).values


div_ens = {"all": [], "few": [], "cloudy": []}
for _ in range(N_REALISATIONS):
    noisy_all, noisy_few = add_noise(data["all"]), add_noise(data["few"])
    div_ens["all"].append(li(noisy_all, samples["all"]))
    div_ens["cloudy"].append(li(noisy_all, samples["all"], mask=data["all"]["cloud_mask"]))
    div_ens["few"].append(li(noisy_few, samples["few"]))
div_ens = {k: np.stack(v) for k, v in div_ens.items()}  # (realisation, level)
print(f"{n_all} circle cells; max std / 1e-6 s-1 below {Z_MAX} km:",
      {k: np.nanmax(v.std(0)[plot_full] * 1e6).round(1) for k, v in div_ens.items()})

# %% RMS error of the divergence approximations against -1/rho d(rho w)/dz, over the
# plotted levels without the lowest one (where w and the winds disagree most).
# Noisy cases: RMSE per realisation, averaged; and the RMSE of the ensemble mean.
rms_levels = plot_full.copy()
rms_levels[np.argmin(z_full_km)] = False


def rmse(d):
    return np.sqrt(np.nanmean((d[..., rms_levels] - div_true[rms_levels]) ** 2, axis=-1)) * 1e6


print(f"RMSE / 1e-6 s-1, {rms_levels.sum()} levels {z_full_km[rms_levels].min():.2f} .. "
      f"{z_full_km[rms_levels].max():.2f} km (rms of the reference "
      f"{np.sqrt(np.mean(div_true[rms_levels] ** 2)) * 1e6:.2f})")
print(f"  {n_all} cells, no noise: {rmse(div_li):.2f}")
for key, name in [("all", f"{n_all} cells"), ("few", f"{N_FEW} points"), ("cloudy", "cloudy cells")]:
    e = rmse(div_ens[key])
    print(f"  {name}, noise: {e.mean():.2f} +- {e.std():.2f} "
          f"(ensemble mean {rmse(div_ens[key].mean(0)):.2f})")

# %% error added to the systematic error of the line integral (the noise-free
# line integral from all cells): by the sampling (noise-free, 10 points or cloudy
# cells only) and by the noise: sigma, the ensemble standard deviation per level
# (RMS over rms_levels of it); together: RMS of each realisation vs the noise-free
# line integral from all cells, mean over realisations.
def rms(x):
    return np.sqrt(np.nanmean(x[..., rms_levels] ** 2, axis=-1)) * 1e6


div_clean = {"all": div_li,
             "few": li(data["few"], samples["few"]),
             "cloudy": li(data["all"], samples["all"], mask=data["all"]["cloud_mask"])}
print(f"RMS added to the systematic error ({rmse(div_li):.2f}) / 1e-6 s-1:")
for key, name in [("all", f"{n_all} cells"), ("few", f"{N_FEW} points"), ("cloudy", "cloudy cells")]:
    sampling = rms(div_clean[key] - div_li)
    sigma = rms(div_ens[key].std(0))
    added = rms(div_ens[key] - div_li)
    print(f"  {name}: sampling {sampling:.2f}, noise sigma {sigma:.2f}, "
          f"together {added.mean():.2f} +- {added.std():.2f}")

ens_style = {
    "all": dict(color=PURPLE, label="Line integral"),
    "cloudy": dict(color=TEAL, label="Line integral, cloudy points"),
}
DIV_LABEL = "Divergence / 10$^{-6}$ s$^{-1}$"
# common x-limits of the divergence slides: the model, the noise-free line
# integral and the 1-std band of the all-cells and cloudy ensembles
band = [np.abs(e.mean(0)[plot_full]) + e.std(0)[plot_full] for e in (div_ens["all"], div_ens["cloudy"])]
xmax = 1.1e6 * np.nanmax(np.concatenate([np.abs(div_true[plot_full]), np.abs(div_li[plot_full]), *band]))


def plot_model(ax):
    ax.plot(div_true[plot_full] * 1e6, z_full_km[plot_full], color=BLACK, lw=1.5, label=W_DIV)


def plot_ensemble(ax, key):
    """Mean of an ensemble as a line, +- one standard deviation as shading."""
    mean, std = div_ens[key].mean(0)[plot_full] * 1e6, div_ens[key].std(0)[plot_full] * 1e6
    style = ens_style[key]
    ax.fill_betweenx(z_full_km[plot_full], mean - std, mean + std, color=style["color"],
                     alpha=0.25, lw=0)
    ax.plot(mean, z_full_km[plot_full], lw=1.5, **style)


def finish(fig, ax, fname):
    ax.set_xlim(-xmax, xmax)
    ax.legend(loc="upper left", fontsize=10, frameon=False)
    fig.savefig(f"{PRES_DIR}/{fname}", dpi=DPI)


# %% plot: model vs line integral from all cells on the circle (no noise)
fig, ax = profile_axes(DIV_LABEL)
plot_model(ax)
ax.plot(div_li[plot_full] * 1e6, z_full_km[plot_full], color=PURPLE, lw=1.5,
        label="Line integral")
finish(fig, ax, "jed0001_div_line_integral.png")

# %% plot: model vs noisy line integral, all cells on the circle
fig, ax = profile_axes(DIV_LABEL)
plot_model(ax)
plot_ensemble(ax, "all")
finish(fig, ax, "jed0001_div_noise_all.png")

# %% plot: model vs noisy line integral, all cells and cloudy cells only
fig, ax = profile_axes(DIV_LABEL)
plot_model(ax)
plot_ensemble(ax, "all")
plot_ensemble(ax, "cloudy")
finish(fig, ax, "jed0001_div_noise_cloudy.png")

# %%
