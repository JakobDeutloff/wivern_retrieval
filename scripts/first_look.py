# %% import 
import sys
import xarray as xr 
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import numpy as np
import healpy as hp 
from easygems.resample import HEALPixResampler     
from easygems.healpix import get_nside
from easygems.show import map_show
import easygems.healpix as egh
import matplotlib as mpl 

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.circle import (
    get_circle, subsample_circle, line_int_div, lin_reg_div,
    density, to_half_levels, omega, EARTH_RADIUS, G,
)

# circle (WIVERN scan) definition
LON0, LAT0, RADIUS = 163, 9, 400_000  # deg, deg, m

# %% load data
path = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
ds = xr.open_dataset(path+'merged_hp_one_ts.nc')

# %%
ds_full = xr.open_mfdataset("/work/mh0731/m301049/icon/experiments/jed0001/outdata/jed00*.nc", chunks={'time': 1, 'height': 1, 'height_2': 1, 'cell': -1})
# %% attach lat lon 
nside = get_nside(ds)
pixels = np.arange(ds.sizes["cell"])

lon, lat = hp.pix2ang(nside, pixels, nest=True, lonlat=True)
ds = ds.assign_coords(lon=("cell", lon), lat=("cell", lat))
ds = ds.drop_vars(['elon', 'elat', 'vlon', 'vlat'])
# add cell as coordinate
ds = ds.assign_coords(cell=pixels)



# %% get HEALPix cells on the circle (ordered clockwise from north)
circ = get_circle(nside, LON0, LAT0, RADIUS)
# closed outline for plotting (cell centres lie within half a cell of the circle)
circle_lon = np.append(circ["lon"].values, circ["lon"].values[0])
circle_lat = np.append(circ["lat"].values, circ["lat"].values[0])

# %% global plot
hp_resampler =HEALPixResampler(nside=get_nside(ds))
fig = plt.figure(figsize=(10, 5))
im = map_show(ds['rlut'], resampler=hp_resampler, cmap="magma")
fig.colorbar(im, orientation="horizontal", label="OLR / W m$^{-2}$", aspect=40, shrink=0.8, pad=0.05)
fig.savefig("plots/global_olr.png", dpi=300, bbox_inches="tight")

# %% zoom in to TWP 
fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.set_extent([120, 170, -25, 20], crs=ccrs.PlateCarree())
im = map_show(ds['rlut'], resampler=hp_resampler, ax=ax, cmap="magma")
ax.coastlines()
fig.colorbar(im, orientation="horizontal", label="OLR / W m$^{-2}$", aspect=40, shrink=0.6, pad=0.07)
gl = ax.gridlines(draw_labels=True, color="k", linewidth=0)
gl.top_labels = False
gl.right_labels = False
ax.plot(circle_lon, circle_lat, color='white', linewidth=2, transform=ccrs.PlateCarree())
fig.savefig("plots/twp_olr.png", dpi=300, bbox_inches="tight")

# %% select circle points
ds_circle = ds.isel(cell=circ["cell"].values)
# distance along the circle (centre of each cell's arc), starting north, clockwise
along = (np.cumsum(circ["dl"].values) - 0.5 * circ["dl"].values) / 1e3  # km

# %% plot unrolled circle clw against pressure 
fig, ax = plt.subplots(figsize=(7, 5))
norm = mpl.colors.LogNorm(vmin=1e-8, vmax=1e-3)
levels = np.logspace(-8, -3, 100)
# use logarithmic scaled levels
cond = ds_circle['clw'] + ds_circle['cli'] + ds_circle['qr'] + ds_circle['qg'] + ds_circle['qs']
cont = ax.contourf(along, np.arange(cond.sizes["height"]), cond, levels=levels, cmap="YlGnBu", norm=norm)
ax.set_ylim([30, 89])
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Model Level")
ax.set_xlabel("Distance along circle / km")
cb = fig.colorbar(cont, orientation="horizontal", label="Total Condensate/ kg kg$^{-1}$", aspect=40, shrink=0.8, pad=0.15)
cb.set_ticks([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
fig.savefig("plots/circle_condensate.png", dpi=300, bbox_inches="tight")

# %% select all gridpoints within the circle 
center = hp.ang2vec(LON0, LAT0, lonlat=True)
radius_rad = RADIUS / EARTH_RADIUS  # angular radius

cell_indices = hp.query_disc(
    get_nside(ds), center, radius_rad, nest=True, inclusive=False
)
ds_in_circle = ds.isel(cell=cell_indices)

# %% testplot of in_circle
fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.set_extent([120, 170, -25, 20], crs=ccrs.PlateCarree())
im = map_show(ds_in_circle['rlut'], resampler=hp_resampler, ax=ax, cmap="magma")
ax.coastlines()
gl = ax.gridlines(draw_labels=True, color="k", linewidth=0)
gl.top_labels = False
gl.right_labels = False
ax.plot(circle_lon, circle_lat, color='red', linewidth=2, transform=ccrs.PlateCarree())
fig.savefig("plots/twp_olr_in_circle.png", dpi=300, bbox_inches="tight")

# %% circle-mean vertical grid, pressure and density (cells inside the circle)
mean_in = ds_in_circle[["pfull", "ta", "hus", "ps", "zg", "zghalf"]].mean("cell").load()
zghalf = mean_in["zghalf"].values  # half levels, top to bottom
z_full_km = mean_in["zg"].values / 1e3
z_half_km = zghalf / 1e3
p_half = to_half_levels(mean_in["pfull"], zghalf, log=True, surface=float(mean_in["ps"]))
rho_half = to_half_levels(density(mean_in), zghalf)

# model reference: omega = -rho g w from the mean w, and D = -d(omega)/dp
mean_profile = ds_in_circle["wa"].mean("cell")
w_true = mean_profile.values
omega_true = -rho_half * G * w_true
div_true = (omega_true[:-1] - omega_true[1:]) / (p_half[1:] - p_half[:-1])

# %% divergence from all cells on the circle: model vs line integral vs regression
data_circle = ds_circle[["ua", "va", "clw", "cli", "qr", "qs", "qg"]].load()
# cloud mask: True where the total condensate is at least 1e-8 kg/kg
CLOUD_THRESHOLD = 1e-8  # kg kg-1
condensate = sum(data_circle[v] for v in ["clw", "cli", "qr", "qs", "qg"])
data_circle["cloud_mask"] = condensate >= CLOUD_THRESHOLD
div_li = line_int_div(data_circle, circ["weight"], LON0, LAT0, RADIUS)
div_lr = lin_reg_div(data_circle, circ["weight"], LON0, LAT0)

# x-limits from the plotted height range
xmax = 1.3e6 * np.abs(div_true[z_full_km < 18]).max()

fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(div_true * 1e6, z_full_km, label="model (-d$\\omega$/dp)", color="grey", linewidth=3)
ax.plot(div_li * 1e6, z_full_km, label="line integral", color="k")
ax.plot(div_lr * 1e6, z_full_km, label="linear regression", color="C1", linestyle="--")
ax.axvline(0, color="grey", linewidth=0.5)
ax.set_xlim([-xmax, xmax])
ax.set_ylim([0, 18])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("Divergence / 10$^{-6}$ s$^{-1}$")
ax.set_title(f"All {circ.sizes['cell']} cells on the circle")
ax.legend()

# %% divergence from subsets of the cells on the circle
n_points = [circ.sizes["cell"], 125, 50, 20, 8]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(n_points)))

fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True, sharex=True)
for n, color in zip(n_points, colors):
    sub = subsample_circle(circ, n)
    data_sub = data_circle.sel(cell=sub["cell"].values)
    div_sub = {
        "Line integral": line_int_div(data_sub, sub["weight"], LON0, LAT0, RADIUS),
        "Linear regression": lin_reg_div(data_sub, sub["weight"], LON0, LAT0),
    }
    for ax, (title, d) in zip(axes, div_sub.items()):
        ax.plot(d * 1e6, z_full_km, color=color, label=f"{n} points")
        ax.set_title(title)
for ax in axes:
    ax.plot(div_true * 1e6, z_full_km, color="grey", linewidth=3, alpha=0.5, label="model", zorder=0)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Divergence / 10$^{-6}$ s$^{-1}$")
axes[0].set_xlim([-xmax, xmax])
axes[0].set_ylim([0, 18])
axes[0].set_ylabel("Height / km")
axes[1].legend()
fig.savefig("plots/divergence_subsets.png", dpi=300, bbox_inches="tight")

# %% WIVERN-like sampling: one point per 12 km footprint, noisy winds
FOOTPRINT = 12_000  # m
NOISE_STD = 3.0  # m s-1, Gaussian error on each horizontal wind component
N_REALISATIONS = 200
n_wivern = int(round(circ.attrs["perimeter"] / FOOTPRINT))
sub = subsample_circle(circ, n_wivern)# TODO: subsample should have the option to average over blocks, which is necessary for wivern footprint
data_wivern = data_circle.sel(cell=sub["cell"].values)
n_cloudy = data_wivern["cloud_mask"].sum("cell")  # cloudy points per level

rng = np.random.default_rng(42)


def add_noise(data):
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
omega_ens = {k: np.stack([omega(d, p_half) for d in v]) for k, v in div_ens.items()}

wivern_lines = {
    "all": dict(color="C3", label=f"WIVERN, {n_wivern} points"),
    "cloudy": dict(color="C0", label=f"WIVERN, {n_wivern} points, cloudy only"),
}
noise_note = f"mean $\\pm$ std of {N_REALISATIONS} realisations, {NOISE_STD:.0f} m s$^{{-1}}$ noise"

# only plot the levels inside the plotted height range (values aloft can be extreme)
plot_full = z_full_km <= 18
plot_half = z_half_km <= 18


def plot_ensemble(ax, ens, z, scale, sel, **kwargs):
    mean, std = ens.mean(0)[sel] * scale, ens.std(0)[sel] * scale
    ax.fill_betweenx(z[sel], mean - std, mean + std, color=kwargs["color"], alpha=0.25, linewidth=0)
    ax.plot(mean, z[sel], linewidth=1.5, **kwargs)


# %% divergence: model vs WIVERN with and without cloud mask
fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(div_true[plot_full] * 1e6, z_full_km[plot_full], label="model (-d$\\omega$/dp)",
        color="grey", linewidth=3)
for key, style in wivern_lines.items():
    plot_ensemble(ax, div_ens[key], z_full_km, 1e6, plot_full, **style)
ax.axvline(0, color="grey", linewidth=0.5)
ax.set_xlim([-xmax, xmax])
ax.set_ylim([0, 18])
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Height / km")
ax.set_xlabel("Divergence / 10$^{-6}$ s$^{-1}$")
ax.set_title(f"WIVERN sampling ({FOOTPRINT / 1e3:.0f} km footprint)\n{noise_note}", fontsize=9)
ax.legend(loc="upper left", fontsize=8)
fig.savefig("plots/divergence_wivern.png", dpi=300, bbox_inches="tight")
# %% pressure velocity omega = -int D dp from the surface: model vs WIVERN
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
fig.savefig("plots/omega_wivern.png", dpi=300, bbox_inches="tight")
# %%
