# %% imports
# Instantaneous 3D vertical velocity from the global hackathon (DYAMOND3, 2020)
# simulations, read through the hackathon intake catalog on Levante.
#
# Needs the "hackathon" env (intake 0.7, intake-xarray 0.7, zarr<3); the "main"
# env has intake 2.x, which cannot read this catalog:
#   /home/m/m301049/.conda/envs/hackathon/bin/python
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import healpy as hp
import intake
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.circle import EARTH_RADIUS, G, RD, get_circle, w_from_omega

# %% catalog
# "EU" is the node for Levante; it reads /work/bm1235, /work/bm1344 and the DKRZ
# S3 store directly.
CAT_URL = "https://digital-earths-global-hackathon.github.io/catalog/catalog.yaml"
cat = intake.open_catalog(CAT_URL)["EU"]

# %% simulations with instantaneous 3D vertical velocity
# All of these are on pressure levels on a nested HEALPix grid. Source of the
# "instantaneous" label: the metadata noted in "inst", checked 2026-12-04.
#   var:   variable name in the dataset
#   level: name of the vertical dim
#   zoom:  highest zoom available
#   label: short name for plots
#   inst:  how we know it is a snapshot
SIMS = {
    # ICON 2.5 km, non-hydrostatic, explicit convection, 30 levels, every 6 h
    "icon_d3hp003": dict(
        kwargs=dict(time="PT6H", time_method="inst"), var="wa", level="pressure",
        zoom=11, label="ICON", inst="attr hiopy::time_method = point",
    ),
    # ARP-GEM 2.6 km, hydrostatic, deep convection scheme on, 19 levels, every 6 h
    "arp-gem-2p6km": dict(
        kwargs=dict(time="PT6H", time_method="inst"), var="wa", level="level",
        zoom=8, label="ARP-GEM", inst="cell_methods = 'time: point'",
    ),
    # NICAM 3.5 km, non-hydrostatic, free run from 2011 (not the real 2020),
    # 25 levels, 2020-03-01 .. 2021-03-01, every 6 h
    "nicam_gl11": dict(
        kwargs=dict(time="PT6H"), var="wa", level="lev",
        zoom=9, label="NICAM", inst="catalog: 3d6h fields are instantaneous",
    ),
    # IFS 2.8 km, prescribed SST, every hour. This is OMEGA (Pa s-1), not w.
    "ifs_tco3999_rcbmf": dict(
        kwargs=dict(time="PT1H"), var="w", level="level",
        zoom=11, label="IFS", inst="GRIB stepType = instant",
    ),
    # IFS-FESOM 2.8 km (coupled), every hour, OMEGA (Pa s-1)
    "ifs_tco3999-ng5_rcbmf": dict(
        kwargs=dict(dim="3D", time="PT1H"), var="w", level="level",
        zoom=11, label="IFS-FESOM", inst="GRIB stepType = instant",
    ),
}

# Also have 3D w, but time sampling NOT confirmed (no cell_methods / time_method
# in the metadata). Check before use:
#   um_glm_n2560_RAL3p3_tuned_hk26 (and other um_*): wa, PT3H, 25 levels, zoom<=10
#   casesm2_10km_nocumulus: wa, PT6H, 25 levels, zoom<=9
#   ifs_tco2559_rcbmf: w (omega), PT1H, 19 levels, instant, zoom 7/10 (4.4 km)


def open_sim(name, zoom=None, **kwargs):
    """Dataset of one simulation with dims renamed to (time, pressure, cell).

    The vertical coordinate is renamed to ``pressure`` in hPa and the horizontal
    dim to ``cell`` (nested HEALPix index), whatever the model used.
    Extra kwargs override the catalog parameters in SIMS.
    """
    sim = SIMS[name]
    zoom = sim["zoom"] if zoom is None else zoom
    ds = cat[name](**{**sim["kwargs"], **kwargs}, zoom=zoom).to_dask()
    # horizontal dim: "cell" (most), "value" (IFS), "healpix_index" (UM hk26)
    hdim = next(d for d in ds[sim["var"]].dims if d in ("cell", "value", "healpix_index"))
    ds = ds.rename({hdim: "cell", sim["level"]: "pressure"})
    if hdim != "cell" or "cell" not in ds.coords:
        ds = ds.assign_coords(cell=np.arange(ds.sizes["cell"]))
    # pressure in hPa
    p = ds["pressure"]
    if p.attrs.get("units") == "Pa" or p.max() > 2000:
        ds = ds.assign_coords(pressure=p / 100)
    ds["pressure"].attrs = {"units": "hPa", "long_name": "pressure"}
    ds.attrs.update(simulation=name, zoom=zoom, nside=hp.order2nside(zoom))
    return ds.sortby("pressure")


def load_w(name, zoom=None, **kwargs):
    """Vertical velocity variable of one simulation as (time, pressure, cell).

    For IFS this is omega in Pa s-1; use ``w_snapshot`` for w in m s-1.
    """
    ds = open_sim(name, zoom, **kwargs)
    da = ds[SIMS[name]["var"]]
    da.attrs.update(ds.attrs)
    return da


# %% open all simulations (lazy, only metadata is read)
dss = {name: open_sim(name) for name in SIMS}
ws = {name: ds[SIMS[name]["var"]].assign_attrs(ds.attrs) for name, ds in dss.items()}
for name, da in ws.items():
    print(f"{name:24s} {da.attrs.get('units')!s:9s} {dict(da.sizes)} "
          f"{str(da.time.values[0])[:16]} .. {str(da.time.values[-1])[:16]}")


def w_snapshot(name, time, p=500):
    """Global w (m s-1) at pressure ``p`` (hPa) and one time, at the highest zoom.

    IFS omega is converted with the hydrostatic w = -omega / (rho g) and the
    moist density from its own t and q.
    """
    ds = dss[name].sel(time=time, pressure=p)
    if SIMS[name]["var"] == "wa":
        return ds["wa"].values.astype("f8")
    rho = p * 100 / (RD * ds["t"].values * (1 + 0.608 * ds["q"].values))
    return w_from_omega(ds["w"].values, rho)


# %% PDF of w at 500 hPa in the tropics, per zoom level: settings
# Every run is read at its highest zoom and coarsened by block means over the
# nested HEALPix children (NaN-aware), so all runs are coarsened the same way.
# A run therefore appears at its own zoom and all coarser ones. The catalog's
# own low zooms are not used: they are made differently per model (IFS z7 is
# linear interpolation, not an area mean).
# Tropics: cells whose centre lies within +-LAT_MAX. HEALPix cells have equal
# area, so no area weights are needed.
P_W = 500  # hPa
LAT_MAX = 30  # deg
ZOOMS = range(0, 12)
# 6-hourly times present in all five runs (NICAM starts 2020-03-01T06). A step of
# 5 days 6 h cycles through 00/06/12/18 UTC, sampling the diurnal cycle evenly.
TIMES = pd.date_range("2020-03-01T06", "2021-03-01T00", freq="126h")
# Stored bins: symmetric and logarithmic in |w| (1 % wide) so one set covers
# km-scale updrafts (m s-1) and the large-scale mean (mm s-1) alike. Values
# beyond W_MAX are put into the outermost bins. For plotting they are summed
# into N_PLOT linear bins per zoom.
W_MIN, W_MAX, N_LOG = 1e-5, 100, 1400
_pos = np.logspace(np.log10(W_MIN), np.log10(W_MAX), N_LOG + 1)
EDGES = np.concatenate([-_pos[::-1], _pos])
HIST_FILE = "/work/mh0731/m301049/hackathon/w500_tropics_hist.nc"
RECOMPUTE = False

# %% PDF: compute the histograms (about 30 min, cached in HIST_FILE)


def coarsen_all(w, zoom):
    """Block means of a nested HEALPix field at ``zoom`` and all coarser zooms."""
    ok = np.isfinite(w)
    s, n = np.where(ok, w, 0.0), ok.astype("f8")
    out = {}
    for z in range(zoom, -1, -1):
        with np.errstate(invalid="ignore"):
            out[z] = s / n  # NaN where all children are NaN
        s, n = s.reshape(-1, 4).sum(1), n.reshape(-1, 4).sum(1)
    return out


def tropics_mask(zoom, lat_max=LAT_MAX):
    nside = hp.order2nside(zoom)
    _, lat = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=True, lonlat=True)
    return np.abs(lat) <= lat_max


def histograms(name):
    """Counts (zoom, bin) of tropical w at P_W over TIMES; NaN above the max zoom."""
    zmax = SIMS[name]["zoom"]
    counts = np.full((len(ZOOMS), len(EDGES) - 1), np.nan)
    counts[: zmax + 1] = 0
    for i, t in enumerate(TIMES):
        fields = coarsen_all(w_snapshot(name, t, P_W), zmax)
        for z, w in fields.items():
            x = w[MASKS[z]]
            x = np.clip(x[np.isfinite(x)], -W_MAX, W_MAX)
            counts[z] += np.histogram(x, EDGES)[0]
        print(f"{SIMS[name]['label']}: {i + 1}/{len(TIMES)} {t}", flush=True)
    return counts


if RECOMPUTE or not os.path.exists(HIST_FILE):
    MASKS = {z: tropics_mask(z) for z in ZOOMS}
    with ThreadPoolExecutor(len(SIMS)) as pool:  # I/O bound, one thread per run
        counts = dict(zip(SIMS, pool.map(histograms, SIMS)))
    hist = xr.Dataset(
        {"counts": (("simulation", "zoom", "bin"), np.stack([counts[n] for n in SIMS]))},
        coords={"simulation": list(SIMS), "zoom": list(ZOOMS),
                "bin_lower": ("bin", EDGES[:-1]), "bin_upper": ("bin", EDGES[1:])},
        attrs={"description": f"histograms of w (m s-1) at {P_W} hPa, "
                              f"|lat| <= {LAT_MAX}, block means of the highest zoom",
               "times": " ".join(str(t) for t in TIMES)},
    )
    os.makedirs(os.path.dirname(HIST_FILE), exist_ok=True)
    hist.to_netcdf(HIST_FILE)
hist = xr.open_dataset(HIST_FILE)

# %% PDF: plotting settings and helpers
# Linear bins: N_BINS equal bins between two quantiles of w. The y-axis is the
# fraction of all samples of a run in a bin; with the same number of bins in
# every panel these fractions compare across panels. A curve sums to slightly
# less than 1, since the tails outside the quantiles are not shown. Empty bins
# are gaps. The lower y limit is just below the smallest plotted value.
# Runs: first five slots of the default categorical palette, fixed per run.
COLORS = dict(zip(SIMS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
# Zooms: one blue ramp, light (coarse) to dark (fine)
ZOOM_COLORS = dict(zip(range(3, 12), ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                                      "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]))
PLOT_DIR = "/home/m/m301049/wivern_retrieval/plots"
N_BINS = 40
ZOOMS_PLOT = range(3, 12)  # zooms 0-2 have too few cells in the tropics
TITLE = (f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), {len(TIMES)} snapshots "
         f"{TIMES[0]:%Y-%m-%d} – {TIMES[-1]:%Y-%m-%d}")

fine_edges = np.append(hist.bin_lower.values, hist.bin_upper.values[-1])


def cdf_at_edges(c):
    """Cumulative fraction at the stored bin edges (uniform within a bin)."""
    return np.concatenate([[0], np.cumsum(c)]) / c.sum()


def quantile(c, q):
    """Quantile q of w from the stored counts."""
    return np.interp(q, cdf_at_edges(c), fine_edges)


def binned(c, edges):
    """Bin centres and fraction of all samples per bin of ``edges`` (NaN if empty)."""
    frac = np.diff(np.interp(edges, fine_edges, cdf_at_edges(c)))
    frac[frac <= 0] = np.nan
    return 0.5 * (edges[1:] + edges[:-1]), frac


def zoom_label(z):
    return f"zoom {z} (~{hp.nside2resol(hp.order2nside(z)) * EARTH_RADIUS / 1e3:.3g} km)"


def pct(q):
    return f"{100 * q:.6g} %"


def finish(fig, axes, y_min, ylabel="fraction of samples per bin"):
    """Common axis styling of the PDF figures."""
    for ax in axes.flat:
        if not ax.axison:  # panel used for the legend
            continue
        ax.axvline(0, color="0.6", lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes.flat[0].set(yscale="log", ylim=(0.8 * y_min, None))
    for ax in axes[-1]:
        ax.set_xlabel(f"w at {P_W} hPa (m s$^{{-1}}$)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)


def plot_per_zoom(q_lo, q_hi, fname):
    """One panel per zoom, all runs available at that zoom. Bins per zoom from
    the smallest q_lo to the largest q_hi quantile of the runs at that zoom."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharey=True, layout="constrained")
    y_min = np.inf
    for ax, z in zip(axes.flat, ZOOMS_PLOT):
        cz = hist.counts.sel(zoom=z).dropna("simulation", how="all")  # runs at this zoom
        lo = min(quantile(c, q_lo) for c in cz.values)
        hi = max(quantile(c, q_hi) for c in cz.values)
        edges = np.linspace(lo, hi, N_BINS + 1)
        for name, c in zip(cz.simulation.values, cz.values):
            x, frac = binned(c, edges)
            y_min = min(y_min, np.nanmin(frac))
            ax.plot(x, frac, color=COLORS[name], lw=1.5, label=SIMS[name]["label"])
        ax.set(title=zoom_label(z), xlim=(lo, hi))
    finish(fig, axes, y_min)
    handles, labels = axes.flat[0].get_legend_handles_labels()  # zoom 3 has all runs
    fig.legend(handles, labels, loc="outside lower center", ncols=len(SIMS), frameon=False)
    fig.suptitle(f"{TITLE}, {N_BINS} bins covering the {pct(q_lo)} – {pct(q_hi)} quantiles")
    fig.savefig(f"{PLOT_DIR}/{fname}", dpi=150, bbox_inches="tight")
    plt.show()


def plot_per_run(q_lo, q_hi, fname):
    """One panel per run, one line per zoom (3 .. the run's highest zoom). The
    same bins and x-axis in all panels: from the smallest q_lo to the largest
    q_hi quantile of the runs at their highest zoom."""
    c_max = [hist.counts.sel(simulation=name, zoom=SIMS[name]["zoom"]).values
             for name in SIMS]
    lo = min(quantile(c, q_lo) for c in c_max)
    hi = max(quantile(c, q_hi) for c in c_max)
    edges = np.linspace(lo, hi, N_BINS + 1)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True,
                             layout="constrained")
    y_min = np.inf
    for ax, name in zip(axes.flat, SIMS):
        zmax = SIMS[name]["zoom"]
        for z in ZOOMS_PLOT:
            if z > zmax:
                break
            x, frac = binned(hist.counts.sel(simulation=name, zoom=z).values, edges)
            y_min = min(y_min, np.nanmin(frac))
            ax.plot(x, frac, color=ZOOM_COLORS[z], lw=1.5, label=zoom_label(z))
        ax.set_title(f"{SIMS[name]['label']} (up to zoom {zmax})")
    axes.flat[0].set_xlim(lo, hi)
    # legend in the free sixth panel; the first run (ICON) has all zooms
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    finish(fig, axes, y_min)
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    # the panel above the legend is the last one in its column: label its x-axis
    axes[0, -1].tick_params(labelbottom=True)
    axes[0, -1].set_xlabel(f"w at {P_W} hPa (m s$^{{-1}}$)")
    fig.suptitle(f"{TITLE}, {N_BINS} bins covering the {pct(q_lo)} – {pct(q_hi)} "
                 "quantiles of the highest zooms")
    fig.savefig(f"{PLOT_DIR}/{fname}", dpi=150, bbox_inches="tight")
    plt.show()


# %% PDF: one panel per zoom, nearly the full distribution (0.001 - 99.999 %)
plot_per_zoom(1e-5, 1 - 1e-5, "w500_pdf_tropics_zooms_q0.001.png")

# %% PDF: one panel per zoom, core of the distribution (1 - 99 %)
plot_per_zoom(0.01, 0.99, "w500_pdf_tropics_zooms_q1.png")

# %% PDF: one panel per run, one line per zoom (0.001 - 99.999 % of the highest zoom)
plot_per_run(1e-5, 1 - 1e-5, "w500_pdf_tropics_runs_q0.001.png")

# %%
