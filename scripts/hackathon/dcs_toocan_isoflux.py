# %% imports
# Contribution of DCS tracked by TOOCAN, by their size, to the wave-filtered
# (isentropic) upward mass flux at P_MF (300 hPa) in the tropics (30S-30N),
# zoom 9, for ICON hsc0021, IFS (uncoupled) and NICAM.
#
# Same method and plot as dcs_isoflux.py (see there for the isentropic flux),
# but the DCS are not found from a Tb threshold in each snapshot. They are the
# DCS tracked by TOOCAN (scripts/toocan, hourly OLR at zoom 9), read from its
# label Zarr at the snapshot hour (src.dcs.toocan_objects). The size of a DCS
# is its TOOCAN 235 K cold-cloud area at that hour (LC_surfkm2_235K). It can be
# below TOOCAN's minAreaSeed (625 km2), which only applies to the seed; set
# MIN_AREA_TOOCAN to drop small DCS.
#
# Snapshots are independent: a DCS alive at several snapshots counts once in
# each, with its size at that time. Its accumulated contribution over its
# lifetime is not considered.
#
# Needs the "hackathon3" env (intake 0.7 for the catalog, zarr 3 for hsc0021
# and the TOOCAN labels) and a compute node (N_WORKERS snapshots in parallel).
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import Z_MASK, iso_flux, size_bins, toocan_objects, tropical_fields
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, TOOCAN_RUNS
from src.healpix_tools import per_object
from src.plotting import PLOT_DIR, despine, plot_size_contribution, savefig

P_MF = 300  # hPa
D_THETA = 1.0  # K, theta_e bin width
MIN_AREA_TOOCAN = 0.0  # km2, minimum DCS area at the snapshot hour (0: all tracked DCS)
OBJ_FILE = f"/work/mh0731/m301049/hackathon/toocan_isoflux{P_MF}_objects.nc"
RECOMPUTE = False
N_WORKERS = 24  # snapshots in parallel; ~3 GB each at zoom 11
N_SIZE_BINS = 100  # 1 % wide percentile bins


# %% TOOCAN objects and isentropic mass fluxes per snapshot (cached in OBJ_FILE)
def snapshot(name, t):
    """Per-object TOOCAN id, area (km2) and isentropic upward mass flux (kg s-1)
    in the tropics; tropical totals of the Eulerian upward and the isentropic flux."""
    labels, area, ids = toocan_objects(name, t)
    f, th, lab = tropical_fields(name, t, labels, P_MF)
    iso = iso_flux(f, th, D_THETA)
    keep = per_object(lab, area.size) > 0  # >= 1 tropical cell
    up = np.maximum(f, 0).sum()
    print(f"{SIMS[name]['label']} {t}: M_iso / M_up = {iso.sum() / up:.2f}, "
          f"{keep.sum()} DCS", flush=True)
    return dict(area=area[keep], flux_iso=per_object(lab, area.size, iso)[keep],
                toocan_id=ids[keep], total_flux_up=up, total_flux_iso=iso.sum())


if RECOMPUTE or not os.path.exists(OBJ_FILE):
    tasks = [(name, t) for name in TOOCAN_RUNS for t in TIMES]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        res = list(pool.map(lambda a: snapshot(*a), tasks))
    shape = (len(TOOCAN_RUNS), len(TIMES))

    def per_snap(key):
        return np.array([r[key] for r in res]).reshape(shape)

    def per_obj(key):
        return np.concatenate([r[key] for r in res])

    objs = xr.Dataset(
        {"area": ("object", per_obj("area"), {"units": "km2",
                  "long_name": "TOOCAN 235 K cold-cloud area at the snapshot hour"}),
         "flux_iso": ("object", per_obj("flux_iso"), {"units": "kg s-1",
                      "long_name": f"isentropic upward mass flux at {P_MF} hPa over the "
                                   "tropical cells"}),
         "toocan_id": ("object", per_obj("toocan_id"), {"long_name": "TOOCAN INT_DCSnumber"}),
         "time_index": ("object", np.concatenate(
             [np.full(r["area"].size, TIMES.get_loc(t)) for (_, t), r in zip(tasks, res)])),
         "simulation_index": ("object", np.concatenate(
             [np.full(r["area"].size, TOOCAN_RUNS.index(n)) for (n, _), r in zip(tasks, res)])),
         "total_flux_up": (("simulation", "time"), per_snap("total_flux_up"),
                           {"units": "kg s-1", "long_name": "tropical Eulerian upward mass flux"}),
         "total_flux_iso": (("simulation", "time"), per_snap("total_flux_iso"),
                            {"units": "kg s-1", "long_name": "tropical isentropic upward mass flux"})},
        coords={"simulation": TOOCAN_RUNS, "time": TIMES},
        attrs={"description": f"DCS tracked by TOOCAN (zoom {Z_MASK}) with >= 1 cell within "
                              f"|lat| <= {LAT_MAX} at the snapshot hour, all sizes; isentropic "
                              f"flux with theta_e bins of {D_THETA} K per snapshot"},
    )
    os.makedirs(os.path.dirname(OBJ_FILE), exist_ok=True)
    objs.to_netcdf(OBJ_FILE)
objs = xr.open_dataset(OBJ_FILE)

# %% size bins with equal numbers of objects and their contributions
rng = np.random.default_rng(0)
contrib = {}  # run -> dict(frac, area)
for i, name in enumerate(TOOCAN_RUNS):
    sel = (objs.simulation_index.values == i) & (objs.area.values >= MIN_AREA_TOOCAN)
    area, flux = objs.area.values[sel], objs.flux_iso.values[sel]
    total = objs.total_flux_iso.sel(simulation=name).sum().item()
    frac = np.array([flux[g].sum() for g in size_bins(area, N_SIZE_BINS, rng)]) / total
    contrib[name] = dict(frac=frac, area=area)
    ratio = total / objs.total_flux_up.sel(simulation=name).sum().item()
    n_dcs = np.unique(objs.toocan_id.values[sel]).size
    print(f"{SIMS[name]['label']}: M_iso / M_up = {ratio:.2f}; TOOCAN DCS share of M_iso "
          f"{100 * frac.sum():.1f} %; {sel.sum()} DCS snapshots of {n_dcs} distinct DCS")

# %% plot: cumulative contribution of the size bins over size percentile
size_note = "all sizes" if MIN_AREA_TOOCAN <= 0 else f"≥ {MIN_AREA_TOOCAN:.0f} km²"
plot_size_contribution(
    contrib, {n: SIMS[n]["label"] for n in TOOCAN_RUNS}, COLORS,
    ylabel="cumulative fraction of tropical\nisentropic upward mass flux",
    title=f"Isentropic (θ$_e$ bins of {D_THETA:g} K) upward mass flux at {P_MF} hPa, tropics "
          f"({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, {len(TIMES)} snapshots\nDCS tracked by "
          f"TOOCAN, 235 K area at the snapshot hour ({size_note}), cumulative over "
          f"{100 / N_SIZE_BINS:g} % size bins (smallest first)",
    fname=f"isomassflux{P_MF}_toocan_size"
          + ("" if MIN_AREA_TOOCAN <= 0 else f"_min{MIN_AREA_TOOCAN:.0f}km2") + ".png")

# %% plot: tropical isentropic upward mass flux per run, TOOCAN DCS part hatched
# Mean over the snapshots of the tropical total; DCS part: the isentropic flux of
# the tropical cells of all TOOCAN DCS (MIN_AREA_TOOCAN).
fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
for i, name in enumerate(TOOCAN_RUNS):
    sel = (objs.simulation_index.values == i) & (objs.area.values >= MIN_AREA_TOOCAN)
    total = objs.total_flux_iso.sel(simulation=name).mean().item()
    dcs = objs.flux_iso.values[sel].sum() / objs.sizes["time"]
    ax.bar(i, total / 1e9, 0.6, color=COLORS[name], alpha=0.35, edgecolor=COLORS[name])
    ax.bar(i, dcs / 1e9, 0.6, color="none", edgecolor=COLORS[name], hatch="///", lw=1.2)
    ax.text(i, dcs / 1e9, f"{100 * dcs / total:.0f} %", ha="center", va="bottom", fontsize=9)
ax.bar(0, 0, color="none", edgecolor="0.3", hatch="///", label="inside TOOCAN DCS")
ax.set(xticks=range(len(TOOCAN_RUNS)), xticklabels=[SIMS[n]["label"] for n in TOOCAN_RUNS],
       ylabel=f"isentropic upward mass flux\nat {P_MF} hPa / 10$^9$ kg s$^{{-1}}$")
ax.legend(frameon=False, loc="upper left")
despine(ax)
ax.set_title(f"Tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, mean of {len(TIMES)} "
             f"snapshots\nθ$_e$ bins of {D_THETA:g} K", fontsize=9)
savefig(fig, f"isomassflux{P_MF}_toocan_total.png")

# %% plot: isentropic upward mass flux of a DCS as a function of its size
# Log area bins (area at the snapshot hour); left: mean flux per DCS, right:
# flux per unit DCS area (sum of flux / sum of area in the bin). Bins with
# fewer than N_MIN_BIN DCS are left out. ~20 % of the DCS have no isentropic
# flux at the snapshot hour; they count as 0 in the means.
N_MIN_BIN = 10
size_edges = np.logspace(2, 6.2, 22)  # 5 bins per decade
size_mid = np.sqrt(size_edges[1:] * size_edges[:-1])
fig, (ax_f, ax_d) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for i, name in enumerate(TOOCAN_RUNS):
    sel = (objs.simulation_index.values == i) & (objs.area.values >= MIN_AREA_TOOCAN)
    area, flux = objs.area.values[sel], objs.flux_iso.values[sel]
    n = np.histogram(area, size_edges)[0]
    f_sum = np.histogram(area, size_edges, weights=flux)[0]
    a_sum = np.histogram(area, size_edges, weights=area)[0]
    ok = n >= N_MIN_BIN
    kw = dict(color=COLORS[name], lw=1.5, marker="o", ms=3, label=SIMS[name]["label"])
    ax_f.plot(size_mid[ok], f_sum[ok] / n[ok], **kw)
    mean = f_sum.sum() / (a_sum.sum() * 1e6)  # area-weighted mean over all bins
    # km2 -> m2; the legend of this panel lists the means only
    ax_d.plot(size_mid[ok], f_sum[ok] / (a_sum[ok] * 1e6), **{**kw, "label": None})
    ax_d.axhline(mean, color=COLORS[name], lw=1, ls="--",
                 label=f"{SIMS[name]['label']} mean: {mean:.3f} kg m$^{{-2}}$ s$^{{-1}}$")
    print(f"{SIMS[name]['label']}: area-weighted mean per DCS area {mean:.4g}")
ax_f.set(xscale="log", yscale="log", xlabel="DCS area at the snapshot hour / km²",
         ylabel="mean isentropic upward mass flux\nper DCS / kg s$^{-1}$", title="Per DCS")
ax_d.set(xscale="log", ylim=(0, None), xlabel="DCS area at the snapshot hour / km²",
         ylabel="isentropic upward mass flux\nper DCS area / kg m$^{-2}$ s$^{-1}$",
         title="Per unit DCS area")
for ax in (ax_f, ax_d):
    ax.legend(frameon=False)
    despine(ax)
fig.suptitle(f"Isentropic (θ$_e$ bins of {D_THETA:g} K) upward mass flux at {P_MF} hPa of the DCS "
             f"tracked by TOOCAN, tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, "
             f"{len(TIMES)} snapshots;\n5 log bins per decade, bins with ≥ {N_MIN_BIN} DCS",
             fontsize=9)
savefig(fig, f"isomassflux{P_MF}_toocan_vs_size.png")

# %% plot: what sets the DCS isentropic mass flux: total DCS area, number, f
# Per run, means per snapshot: total DCS area, number of DCS, and the isentropic
# flux per unit DCS area f (area-weighted: sum of flux / sum of area). The DCS
# flux (hatched bars above) is total DCS area x f. Presentation version without
# a title in plots/presentation_wivern_1/, titled version in plots/.
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
panels = [("total DCS area / 10$^6$ km²", "{:.1f}"), ("number of DCS", "{:.0f}"),
          ("flux per DCS area / kg m$^{-2}$ s$^{-1}$", "{:.3f}")]
for i, name in enumerate(TOOCAN_RUNS):
    sel = (objs.simulation_index.values == i) & (objs.area.values >= MIN_AREA_TOOCAN)
    n_t = objs.sizes["time"]
    area_tot = objs.area.values[sel].sum() / n_t  # km2 per snapshot
    values = [area_tot / 1e6, sel.sum() / n_t,
              objs.flux_iso.values[sel].sum() / n_t / (area_tot * 1e6)]
    for ax, v, (_, fmt) in zip(axes, values, panels):
        ax.bar(i, v, 0.6, color=COLORS[name])
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
for ax, (ylabel, _) in zip(axes, panels):
    ax.set(xticks=range(len(TOOCAN_RUNS)), xticklabels=[SIMS[n]["label"] for n in TOOCAN_RUNS],
           ylabel=ylabel)
    ax.margins(y=0.12)
    despine(ax)
fig.savefig(f"{PLOT_DIR}/presentation_wivern_1/isomassflux{P_MF}_toocan_area_number_f.png",
            dpi=300)
fig.suptitle(f"DCS tracked by TOOCAN, tropics ({LAT_MAX}°S–{LAT_MAX}°N), zoom {Z_MASK}, means "
             f"of {len(TIMES)} snapshots; isentropic (θ$_e$ bins of {D_THETA:g} K) upward mass "
             f"flux at {P_MF} hPa", fontsize=9)
savefig(fig, f"isomassflux{P_MF}_toocan_area_number_f.png")

# %%
