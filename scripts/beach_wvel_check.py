"""Check how pydropsonde computes the vertical velocity in BEACH Level 4.

BEACH (Gloeckner et al. 2026, ESSD) provides, per dropsonde circle, the
area-mean divergence ``div``, the pressure velocity ``omega`` (= -int D dp)
and the vertical velocity ``wvel``. This script checks that

1. ``wvel`` = -int D dz, i.e. density is assumed constant with height,
2. w from omega, -omega / (rho g), equals the density-weighted (correct)
   w = -1/rho int rho D dz,

and compares the correct w with ``wvel`` for three circles with strong
vertical motion and for the mean over all circles.
"""
# %% imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

URL = "https://latest.orcestra-campaign.org/products/HALO/dropsondes/Level_4"
PLOT_DIR = Path(__file__).resolve().parents[1] / "plots"
G = 9.80665  # m s-2
RD = 287.04  # J kg-1 K-1

# %% load BEACH Level 4 (circle products)
ds = xr.open_zarr(URL, consolidated=True)
ds = ds[["div", "omega", "wvel", "p_mean", "ta_mean", "q_mean", "circle_id"]].load()
z = ds["altitude"].values
D, omega, wvel = ds["div"].values, ds["omega"].values, ds["wvel"].values
rho = (ds["p_mean"] / (RD * ds["ta_mean"] * (1 + 0.608 * ds["q_mean"]))).values

# %% vertical velocities
dz = np.diff(z, prepend=0.0)
missing = np.isnan(D)

# constant density: w = -int D dz
w_const = np.nancumsum(-D * dz, axis=1)
w_const[missing] = np.nan

# density-weighted: w = -1/rho int rho D dz
w_rho = np.nancumsum(-rho * D * dz, axis=1) / rho
w_rho[missing] = np.nan

# from omega (hydrostatic): w = -omega / (rho g)
w_omega = -omega / (rho * G)

# %% checks
def max_rel_diff(a, b):
    return np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(b))


print(f"circles: {ds.sizes['circle']}, altitude 0-{z.max() / 1e3:.1f} km")
print(f"1) wvel vs -int D dz:              max rel. diff {max_rel_diff(w_const, wvel):.1e}")
print(f"2) w_omega vs -1/rho int rho D dz: max rel. diff {max_rel_diff(w_rho, w_omega):.1e}")
print("\n z/km  rho/rho_sfc  mean|w_rho-wvel|/mm s-1  mean|wvel|/mm s-1  median w_rho/wvel")
for zk in [0.5, 1, 2, 3, 5, 7, 9, 11, 13]:
    k = np.argmin(np.abs(z - zk * 1e3))
    strong = np.abs(wvel[:, k]) > 2e-3  # avoid ratios of tiny numbers
    print(
        f"{zk:5.1f} {np.nanmean(rho[:, k] / rho[:, 1]):10.2f}"
        f" {1e3 * np.nanmean(np.abs(w_rho[:, k] - wvel[:, k])):20.2f}"
        f" {1e3 * np.nanmean(np.abs(wvel[:, k])):20.2f}"
        f" {np.nanmedian((w_rho[:, k] / wvel[:, k])[strong]):16.2f}"
    )

# %% plot: three circles with the strongest vertical motion below 10 km + mean
strongest = np.argsort(-np.nanmax(np.abs(wvel[:, z < 10e3]), axis=1))[:3]

fig, axes = plt.subplots(1, 4, figsize=(13, 5), sharey=True)
for ax, i in zip(axes[:3], strongest):
    ax.plot(wvel[i] * 100, z / 1e3, color="C3")
    ax.plot(w_rho[i] * 100, z / 1e3, color="k")
    ax.set_title(str(ds["circle_id"].values[i]), fontsize=9)
axes[3].plot(np.nanmean(wvel, 0) * 100, z / 1e3, color="C3",
             label="wvel (pydropsonde, $-\\int D\\,dz$)")
axes[3].plot(np.nanmean(w_rho, 0) * 100, z / 1e3, color="k",
             label="$-\\rho^{-1}\\int \\rho D\\,dz$ (correct)")
axes[3].set_title(f"mean of all {ds.sizes['circle']} circles", fontsize=9)
axes[3].legend(fontsize=8, loc="upper left")
for ax in axes:
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("w / cm s$^{-1}$")
axes[0].set_ylabel("Height / km")
fig.suptitle("BEACH Level 4: pydropsonde wvel (constant density) vs density-weighted w", fontsize=11)

PLOT_DIR.mkdir(exist_ok=True)
fig.savefig(PLOT_DIR / "beach_wvel_vs_w_rho.png", dpi=150, bbox_inches="tight")

# %%
