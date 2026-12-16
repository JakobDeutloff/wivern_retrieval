# %% imports
# Conceptual model of the tropical precipitation and isentropic upward mass flux
# (300 hPa) of DCS tracked by TOOCAN, for TOOCAN_RUNS (ICON = hsc0021, IFS,
# NICAM), from the cached results of toocan_precip.py and dcs_toocan_isoflux.py
# (70 snapshots, DCS area = TOOCAN 235 K area at the snapshot hour).
#
# Model: the precipitation (or flux) per unit DCS area, f, is constant with DCS
# size, so
#     X_DCS = sum over area bins of A * n(A) * f = f * A_DCS,
# A_DCS being the total DCS area. f is the area-weighted mean f = X / A over a
# set of DCS. Fitted and tested on the same DCS the model is exact by
# construction, so the tests below predict what f was not fitted to:
#   1. over time: f from half the snapshots predicts X_DCS(t) of the other half;
#      halves = alternating blocks of 4 snapshots, each block spanning all four
#      UTC hours (even/odd snapshots would split 06/18 from 00/12 UTC)
#   2. over size: f * A per size bin vs the actual contribution of the bin
#      (the totals agree by construction; the shape is the test)
#   3. between models: X_DCS = N * <A> * f (N DCS per snapshot of mean area
#      <A>) splits the model differences into number, size and intensity; and
#      one f for all runs (pooled) predicts each run's X_DCS
# Small caveat: A is the whole DCS area, X only that of its tropical cells
# (30S-30N); DCS crossing 30 deg are rare.
#
# Needs the "hackathon3" env; runs in seconds.
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/home/m/m301049/wivern_retrieval")
from src.dcs import size_bins
from src.hackathon import COLORS, LAT_MAX, SIMS, TIMES, TOOCAN_RUNS
from src.plotting import despine, savefig

PRECIP_FILE = "/work/mh0731/m301049/hackathon/toocan_precip_objects.nc"
FLUX_FILE = "/work/mh0731/m301049/hackathon/toocan_isoflux300_objects.nc"
N_SIZE_BINS = 100  # 1 % wide percentile bins, as in the size-contribution plots
LABELS = [SIMS[n]["label"] for n in TOOCAN_RUNS]
SCALE = {"precipitation": 1e9, "isentropic mass flux": 1e11}  # axis units of test 1
SCALE_LABEL = {"precipitation": "10$^9$", "isentropic mass flux": "10$^{11}$"}
RATIO_TICKS = [0.5, 0.7, 1, 1.5, 2, 2.5]  # test 3

# %% one table of all DCS (the two caches hold the same DCS in the same order)
pr, fl = xr.open_dataset(PRECIP_FILE), xr.open_dataset(FLUX_FILE)
for v in ("toocan_id", "time_index", "simulation_index", "area"):
    assert np.array_equal(pr[v].values, fl[v].values), v
run, t_idx = pr.simulation_index.values, pr.time_index.values
area = pr.area.values * 1e6  # m2
n_t = pr.sizes["time"]
# quantity: (per-DCS values, tropical totals (run, time), plot unit, factor to it)
QUANT = {
    "precipitation": (pr.precip.values, pr.total_precip.values, "mm h$^{-1}$", 3600),
    "isentropic mass flux": (fl.flux_iso.values, fl.total_flux_iso.values,
                             "kg m$^{-2}$ s$^{-1}$", 1),
}


def per_snapshot(x, sel):
    """Sum of ``x`` per snapshot (time index) over the DCS in ``sel``."""
    return np.bincount(t_idx[sel], x[sel], minlength=n_t)


def fit_f(x, sel):
    """Area-weighted mean of x per DCS area over the DCS in ``sel``: sum x / sum A."""
    return x[sel].sum() / area[sel].sum()


TRAIN = (np.arange(len(TIMES)) // 4) % 2 == 0  # per snapshot
train = TRAIN[t_idx]  # per DCS

# %% test 1: over time, f from the training snapshots predicts the others
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
print("test 1: f from the training blocks, prediction of the other blocks")
for ax, (q, (x, total, unit, k)) in zip(axes, QUANT.items()):
    for i, name in enumerate(TOOCAN_RUNS):
        is_run = run == i
        f = fit_f(x, is_run & train)
        actual = per_snapshot(x, is_run)[~TRAIN]
        pred = f * per_snapshot(area, is_run)[~TRAIN]
        r2 = 1 - np.sum((pred - actual) ** 2) / np.sum((actual - actual.mean()) ** 2)
        rel = (pred - actual) / actual
        print(f"  {q:22s} {SIMS[name]['label']:6s}: R2 {r2:.2f}, bias {100 * rel.mean():+.1f} %, "
              f"rms rel. error {100 * np.sqrt(np.mean(rel**2)):.1f} %")
        ax.scatter(actual / SCALE[q], pred / SCALE[q], s=12, color=COLORS[name],
                   label=f"{SIMS[name]['label']}: R² = {r2:.2f}")
    lims = np.array([ax.get_xlim(), ax.get_ylim()])
    lo, hi = lims[:, 0].min(), lims[:, 1].max()
    ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, zorder=0)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
           xlabel=f"actual DCS {q} / {SCALE_LABEL[q]} kg s$^{{-1}}$",
           ylabel=f"predicted f · A$_{{DCS}}$ / {SCALE_LABEL[q]} kg s$^{{-1}}$",
           title=q.capitalize())
    ax.legend(frameon=False, fontsize=9)
    despine(ax)
fig.suptitle(f"Conceptual model X$_{{DCS}}$ = f · A$_{{DCS}}$ per snapshot: f from half the "
             f"snapshots (alternating blocks of 4), prediction of the other {(~TRAIN).sum()}; "
             f"TOOCAN DCS, tropics "
             f"({LAT_MAX}°S–{LAT_MAX}°N)", fontsize=9)
savefig(fig, "dcs_model_time.png")

# %% test 2: over size, contribution of each size bin, actual vs f * A
# Same equal-count size bins and random tie breaking as the size-contribution
# plots; f per run from all snapshots, so the end points agree by construction.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharey=True)
for ax, (q, (x, total, unit, k)) in zip(axes, QUANT.items()):
    for i, name in enumerate(TOOCAN_RUNS):
        is_run = run == i
        f = fit_f(x, is_run)
        groups = size_bins(area[is_run], N_SIZE_BINS, np.random.default_rng(0))
        tot = total[i].sum()
        actual = np.array([x[is_run][g].sum() for g in groups]) / tot
        pred = np.array([f * area[is_run][g].sum() for g in groups]) / tot
        pct = np.linspace(0, 100, N_SIZE_BINS + 1)
        c = COLORS[name]
        ax.plot(pct, np.concatenate([[0], np.cumsum(actual)]), color=c, lw=1.5,
                label=SIMS[name]["label"])
        ax.plot(pct, np.concatenate([[0], np.cumsum(pred)]), color=c, lw=1.5, ls="--")
    ax.set(xlabel="DCS size percentile / %", title=q.capitalize(), xlim=(0, 100), ylim=(0, None))
    despine(ax)
axes[0].set_ylabel("cumulative fraction of the tropical total")
handles, labels = axes[0].get_legend_handles_labels()
handles += [plt.Line2D([], [], color="0.3", lw=1.5), plt.Line2D([], [], color="0.3", lw=1.5, ls="--")]
labels += ["actual", "model f · A"]
axes[0].legend(handles, labels, frameon=False, fontsize=9, loc="upper left")
fig.suptitle(f"Contribution of DCS size bins ({100 / N_SIZE_BINS:g} % percentile bins, smallest "
             f"first), actual vs constant f per run; TOOCAN DCS, tropics ({LAT_MAX}°S–"
             f"{LAT_MAX}°N), {n_t} snapshots", fontsize=9)
savefig(fig, "dcs_model_size.png")

# %% test 3: between models, X_DCS = N * <A> * f, and one pooled f for all runs
# Per run: N DCS per snapshot, mean area <A>, f; all relative to ICON. On a log
# axis the bars of N, <A> and f add up to the bar of X_DCS. Pooled f: sum of X
# over all runs / sum of A over all runs.
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
width = 0.2
print("test 3: decomposition, relative to ICON; prediction with a pooled f")
for ax, (q, (x, total, unit, k)) in zip(axes, QUANT.items()):
    f_pool = x.sum() / area.sum()
    terms = {}
    for i, name in enumerate(TOOCAN_RUNS):
        is_run = run == i
        n_dcs = is_run.sum() / n_t
        mean_a = area[is_run].mean()
        f = fit_f(x, is_run)
        x_dcs = x[is_run].sum() / n_t
        terms[name] = dict(N=n_dcs, A=mean_a, f=f, X=x_dcs)
        err = f_pool * area[is_run].sum() / n_t / x_dcs - 1
        print(f"  {q:22s} {SIMS[name]['label']:6s}: N {n_dcs:.0f}, <A> {mean_a / 1e6:.0f} km2, "
              f"f {f * k:.3g} {unit.replace('$', '')}, DCS share {100 * x[is_run].sum() / total[i].sum():.0f} %, "
              f"pooled-f prediction {100 * err:+.0f} %")
    ref = terms[TOOCAN_RUNS[0]]
    for j, (key, lab) in enumerate([("N", "number N"), ("A", "mean area ⟨A⟩"),
                                    ("f", "intensity f"), ("X", "total X$_{DCS}$")]):
        ratio = [terms[n][key] / ref[key] for n in TOOCAN_RUNS]
        ax.bar(np.arange(len(TOOCAN_RUNS)) + (j - 1.5) * width, ratio, width,
               color=["0.75", "0.55", "0.35", "0.1"][j], label=lab, bottom=0)
    ax.axhline(1, color="0.5", lw=0.8)
    ax.set(xticks=range(len(TOOCAN_RUNS)), xticklabels=LABELS, yscale="log",
           title=q.capitalize())
    ax.set_yticks(RATIO_TICKS, [f"{r:g}" for r in RATIO_TICKS])
    ax.minorticks_off()
    despine(ax)
axes[0].set_ylabel("ratio to ICON")
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle(f"X$_{{DCS}}$ = N · ⟨A⟩ · f per snapshot, relative to ICON; TOOCAN DCS, tropics "
             f"({LAT_MAX}°S–{LAT_MAX}°N), {n_t} snapshots", fontsize=9)
savefig(fig, "dcs_model_models.png")

# %%
