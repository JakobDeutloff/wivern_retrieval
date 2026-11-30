# %% import 
import xarray as xr 
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.geodesic import Geodesic
import numpy as np
import healpy as hp 
from easygems.resample import HEALPixResampler     
from easygems.healpix import get_nside
from easygems.show import map_show
import easygems.healpix as egh
import matplotlib as mpl 

# %% load data
path = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
ds = xr.open_dataset(path+'merged_hp.nc')

# %% attach lat lon 
nside = get_nside(ds)
pixels = np.arange(ds.sizes["cell"])

lon, lat = hp.pix2ang(nside, pixels, nest=True, lonlat=True)
ds = ds.assign_coords(lon=("cell", lon), lat=("cell", lat))
ds = ds.drop_vars(['elon', 'elat', 'vlon', 'vlat'])
# add cell as coordinate
ds = ds.assign_coords(cell=pixels)


# %% make pot of OLR of hp data 
hp_resampler =HEALPixResampler(nside=get_nside(ds))

# %% global plot
fig = plt.figure(figsize=(10, 5))
im = map_show(ds['rlut'], resampler=hp_resampler, cmap="magma")
fig.colorbar(im, orientation="horizontal", label="OLR / W m$^{-2}$", aspect=40, shrink=0.8, pad=0.05)


# %% zoom in to TWP 
fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.set_extent([120, 170, -25, 20], crs=ccrs.PlateCarree())
im = map_show(ds['rlut'], resampler=hp_resampler, ax=ax, cmap="magma")
ax.coastlines()
fig.colorbar(im, orientation="horizontal", label="OLR / W m$^{-2}$", aspect=40, shrink=0.6, pad=0.07)
gl = ax.gridlines(draw_labels=True, color="k", linewidth=0)
gl.top_labels = False
gl.right_labels = False
circle = Geodesic().circle(lon=163, lat=9, radius=400_000, n_samples=1000000)
ax.plot(circle[:, 0], circle[:, 1], color='white', linewidth=2, transform=ccrs.PlateCarree())

# %% plot vertical velocity at Approx 500 hPa (model level 64)
fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.set_extent([120, 170, -25, 20], crs=ccrs.PlateCarree())
im = map_show(ds['wa'].isel(height_2=64), resampler=hp_resampler, ax=ax, vmin=-1, vmax=1)
fig.colorbar(im, orientation="horizontal", label="Vertical Velocity at ~500 hPa / m s$^{-1}$", aspect=40, shrink=0.6, pad=0.07)
ax.coastlines()
gl = ax.gridlines(draw_labels=True, color="k", linewidth=0)
gl.top_labels = False
gl.right_labels = False
ax.plot(circle[:, 0], circle[:, 1], color='white', linewidth=2, transform=ccrs.PlateCarree())

# %% select circle points
pixels = hp.ang2pix(
    get_nside(ds),
    circle[:, 0],  # longitude
    circle[:, 1],  # latitude
    nest=True,
    lonlat=True,
)

# Deduplicate while keeping the order around the circle
_, first = np.unique(pixels, return_index=True)
cell_indices = pixels[np.sort(first)]

ds_circle = ds.isel(cell=cell_indices)
# %% plot unrolled circle clw against pressure 
fig, ax = plt.subplots(figsize=(7, 5))
norm = mpl.colors.LogNorm(vmin=1e-8, vmax=1e-3)
levels = np.logspace(-8, -3, 100)
# use logarithmic scaled levels
cond = ds_circle['clw'] + ds_circle['cli'] + ds_circle['qr'] + ds_circle['qg'] + ds_circle['qs']
cont = ax.contourf(cond, levels=levels, cmap="YlGnBu", norm=norm)
ax.set_ylim([30, 89])
ax.invert_yaxis()
ax.axhline(43, color='k')
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Model Level")
ax.set_xlabel("Cell Index")
cb = fig.colorbar(cont, orientation="horizontal", label="Total Condensate/ kg kg$^{-1}$", aspect=40, shrink=0.8, pad=0.15)
cb.set_ticks([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])

# %% select all gridpoints within the circle 
center = hp.ang2vec(163, 9, lonlat=True)
radius_rad = 400_000 / 6_371_000  # radius in meters / mean Earth radius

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
ax.plot(circle[:, 0], circle[:, 1], color='red', linewidth=2, transform=ccrs.PlateCarree())

# %% plot mean vertical valocity profile in the circle
fig, ax = plt.subplots(figsize=(7, 5))
mean_profile = ds_in_circle['wa'].mean(dim='cell')
ax.plot(mean_profile, mean_profile['height_2'])
ax.set_ylim([30, 89])
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Model Level")
ax.set_xlabel("Mean Vertical Velocity / m s$^{-1}$")
# %%
