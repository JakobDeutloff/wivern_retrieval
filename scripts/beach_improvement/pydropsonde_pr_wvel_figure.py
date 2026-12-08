"""Figure for the pydropsonde PR fixing the density in wvel.

Recomputes wvel for all BEACH Level 4 circles with the patched
pydropsonde Circle.add_wvel (branch fix-wvel-density) and compares the old
(stored) wvel, the new wvel and -omega/(rho g).

Run from the pydropsonde repo on the fix branch, e.g.
    uv run --with matplotlib python /path/to/pydropsonde_pr_wvel_figure.py OUT.png
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import pydropsonde.helper.physics as hp
from pydropsonde.circles import Circle

URL = "https://latest.orcestra-campaign.org/products/HALO/dropsondes/Level_4"
G = 9.80665
OUT = sys.argv[1] if len(sys.argv) > 1 else "pydropsonde_pr_wvel.png"

NEW = "#257de0"  # categorical slot 1
OLD = "#f47230"  # categorical slot 2
REF = "#191919"  # reference: -omega/(rho g), dotted
TEXT2 = "#666666"

ds = xr.open_zarr(URL, consolidated=True)[
    ["div", "omega", "wvel", "p_mean", "ta_mean", "q_mean", "circle_id"]
].load()

rho = hp.density_from_q(ds.p_mean, ds.ta_mean, ds.q_mean)
w_omega = -ds.omega / (rho * G)
new = []
for i in range(ds.sizes["circle"]):
    cds = ds[["div", "p_mean", "ta_mean", "q_mean"]].isel(circle=i, drop=True)
    c = Circle(cds, 0, 0, 0, "f", "HALO", "s", "altitude", "sonde").add_wvel()
    new.append(c.circle_ds.wvel)
w_new = xr.concat(new, "circle")
w_old = ds.wvel
z_km = ds.altitude / 1e3
cms = 100.0  # m/s -> cm/s

ZTOP = 12.5  # km; above this few circles have data
# example: the circle with the strongest ascent below ZTOP
ids = ds.circle_id.astype(str)
ex = int(w_new.sel(altitude=slice(0, ZTOP * 1e3)).max("altitude").argmax("circle"))

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": "#191919",
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), constrained_layout=True)


def profiles(ax, sel, title):
    ax.axvline(0, color="#d0d0d0", lw=1)
    ax.plot(cms * w_old.isel(circle=sel), z_km, color=OLD, lw=2, label="wvel old: −∫D dz")
    ax.plot(
        cms * w_new.isel(circle=sel),
        z_km,
        color=NEW,
        lw=2,
        label="wvel new: −(1/ρ̄)∫ρ̄D dz",
    )
    ax.plot(
        cms * w_omega.isel(circle=sel),
        z_km,
        color=REF,
        lw=1.5,
        ls=(0, (1.5, 2)),
        label="−ω/(ρ̄g) (reference)",
    )
    ax.set_ylim(0, ZTOP)
    ax.set_ylabel("altitude / km")
    ax.set_xlabel("w / cm s⁻¹")
    ax.set_title(title, loc="left", fontsize=10)


# (a) campaign mean
mean = lambda w: w.mean("circle")  # noqa: E731
axes[0].axvline(0, color="#d0d0d0", lw=1)
for w, col, ls, lw, lab in [
    (w_old, OLD, "-", 2, "wvel old: −∫D dz"),
    (w_new, NEW, "-", 2, "wvel new: −(1/ρ̄)∫ρ̄D dz"),
    (w_omega, REF, (0, (1.5, 2)), 1.5, "−ω/(ρ̄g) (reference)"),
]:
    axes[0].plot(cms * mean(w), z_km, color=col, ls=ls, lw=lw, label=lab)
axes[0].set_ylim(0, ZTOP)
axes[0].set_ylabel("altitude / km")
axes[0].set_xlabel("w / cm s⁻¹")
axes[0].set_title(f"(a) mean of {ds.sizes['circle']} BEACH circles", loc="left", fontsize=10)
axes[0].legend(frameon=False, loc="lower right", fontsize=9)

# (b) one deep-convective circle
profiles(axes[1], ex, f"(b) single circle {ids.values[ex]}")

# (c) all circles, levels every 500 m from 0.5 to 14 km
lev = np.arange(500, ZTOP * 1e3 + 1, 500)
x = cms * w_omega.sel(altitude=lev).values.ravel()
lo, hi = np.nanmin(x) - 2, np.nanmax(x) + 2
ax = axes[2]
ax.plot([lo, hi], [lo, hi], color="#d0d0d0", lw=1, zorder=0)
ax.scatter(x, cms * w_old.sel(altitude=lev).values.ravel(), s=8, color=OLD, alpha=0.5, lw=0, label="old")
ax.scatter(x, cms * w_new.sel(altitude=lev).values.ravel(), s=8, color=NEW, alpha=0.5, lw=0, label="new")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.set_xlabel("−ω/(ρ̄g) / cm s⁻¹")
ax.set_ylabel("wvel / cm s⁻¹")
ax.set_title(f"(c) all circles, 0.5–{ZTOP:g} km every 500 m", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper left", fontsize=9, markerscale=2)
ok = np.isfinite(x)
for w, name in [(w_old, "old"), (w_new, "new")]:
    y = cms * w.sel(altitude=lev).values.ravel()
    m = ok & np.isfinite(y)
    slope = np.sum(x[m] * y[m]) / np.sum(x[m] ** 2)
    print(f"{name}: regression slope through 0 vs -omega/(rho g) = {slope:.3f}, "
          f"r = {np.corrcoef(x[m], y[m])[0, 1]:.4f}")

fig.savefig(OUT, dpi=150)
print("example circle:", ids.values[ex])
print("saved", OUT)
