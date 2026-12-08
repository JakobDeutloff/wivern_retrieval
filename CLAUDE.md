# CLAUDE.md

Guidance for Claude Code when working in this repository.

**Keep this file current.** When you add, move or delete a module or script, change an environment or data path, or find a new pitfall, update CLAUDE.md in the same change. Keep it to what the code does not show: purpose, environments, paths, how to run and gotchas. Function-level details belong in docstrings.

## Purpose

Early-stage research code on vertical motion in deep convection, run on DKRZ's Levante HPC. There are three strands:

1. **WIVERN retrieval** (WIVERN is a spaceborne Doppler cloud radar). This strand uses a storm-resolving **ICON** simulation (experiment `jed0001`, 1979-01-01 to 1979-01-02).
   - Native output (R2B9 grid, dimension `ncells`) is regridded to **HEALPix** (zoom 10, nested ordering, dimension `cell`).
   - Divergence, ω and w are then retrieved along a 400 km circle at 163°E, 9°N, which stands in for a WIVERN conical scan.
2. **Global hackathon (DYAMOND3, 2020-03 .. 2021-03)**. These runs are read through the hackathon intake catalog.
   - w PDFs per HEALPix zoom.
   - Deep convective systems (DCS, Tb < 235 K from OLR) and their share of the tropical mass flux at 300 hPa: upward, convective (w > 1 m/s) and isentropic (wave-filtered, after Pauluis & Mrowiec 2013).
   - TOOCAN tracking of DCS (currently on hold).
3. **BEACH / pydropsonde**: a check of how `wvel` is computed from dropsonde circles.

## Layout

Everything shared lives in [src/](src/) and is imported as `from src.<module> import ...`, so the repo root has to be on `PYTHONPATH`. The scripts insert it with `sys.path`.

- `grid_helpers.py`: ICON → HEALPix regridding of `jed0001`.
- `constants.py`: physical constants.
- `circle.py`: the WIVERN circle on HEALPix and the divergence → ω → w retrieval.
- `thermo.py`: thermodynamic and radiative conversions (density, θe, OLR → Tb).
- `healpix_tools.py`: numpy helpers for nested HEALPix fields: coarsening, masks and connected objects.
- `hackathon.py`: hackathon catalog access, run definitions (`SIMS`, `DCS_RUNS`) and shared settings (`TIMES`, `LAT_MAX`, `COLORS`).
- `dcs.py`: DCS detection and the mass-flux methods (isentropic flux, size bins).
- `w_pdf.py`: w histograms per zoom and PDF helpers.
- `plotting.py`: plot folder and shared plot functions.

Scripts are mostly made of `# %%` cells (VS Code / Jupyter style):

- [scripts/regrid/](scripts/regrid/): Slurm regridding of `jed0001`. `master_healpix.py` submits one job per output stream (`<name>_hp.nc`), and `concat_hp.py` merges them into `merged_hp.nc`. The `*.out/.err` files are Slurm logs.
- [scripts/wivern_retrieval/first_look.py](scripts/wivern_retrieval/first_look.py): the WIVERN circle analysis. It loads `outdata/merged_hp_one_ts.nc`; the script that creates that file is not in the repo.
- [scripts/hackathon/](scripts/hackathon/): the analyses below. Each caches its results under `/work/mh0731/m301049/hackathon/`, and `RECOMPUTE = True` forces a rerun.
  - `large_scale_vel.py`: w500 PDFs per zoom.
  - `dcs_vel.py`: w500 PDFs inside DCS.
  - `dcs_massflux.py`: upward and convective mass flux by DCS size.
  - `dcs_isoflux.py`: isentropic mass flux by DCS size, totals and a θe histogram.
- [scripts/toocan/](scripts/toocan/): TOOCAN DCS tracking on the hackathon OLR (Slurm array jobs via `submit.sh`; the paths are in `common.sh`).
- [scripts/beach_improvement/](scripts/beach_improvement/): the BEACH `wvel` check and the figure for the pydropsonde PR.

## Environment and running

- `main` env, `/home/m/m301049/.conda/envs/main/bin/python`: regridding and the WIVERN scripts. Key packages are xarray, dask, healpy, easygems and cartopy.
- `hackathon` env, `/home/m/m301049/.conda/envs/hackathon/bin/python`: everything that reads the hackathon catalog, i.e. `src/hackathon.py`, `src/dcs.py` and `scripts/hackathon/`. It needs intake 0.7, because `main` has intake 2.x and cannot read the catalog.
- The hackathon scripts process snapshots in parallel threads (`N_WORKERS = 24`, ~3 GB each at zoom 11). Run them on a compute node, not the login node.
- Run regridding from the repo root: `python scripts/regrid/master_healpix.py`.
- There are no tests, packaging, linting or build setup.

## Data paths (hard-coded)

- ICON raw output: `/work/mh0731/m301049/icon/experiments/jed0001/work/run_19790101T000000-19790102T235920/`
- Regridded output: `/work/mh0731/m301049/icon/experiments/jed0001/outdata/`
- Remap weights: `/home/m/m301049/aqua_processing/data/weights_z10.nc`. This is outside the repo and specific to R2B9 → HEALPix zoom 10.
- ICON grids: `/pool/data/ICON/grids/public/`
- Hackathon catalog: `https://digital-earths-global-hackathon.github.io/catalog/catalog.yaml`, node `EU`.
- Hackathon analysis output: `/work/mh0731/m301049/hackathon/`

## Gotchas

- HEALPix data uses **nested** ordering everywhere (`nest=True` in healpy calls).
- `jed0001`: vertical levels are model levels, not pressure levels (`height_2` for `wa`). Level 64 is roughly 500 hPa.
- Hackathon runs are on pressure levels, but the names differ: ICON `pressure` is in Pa (mislabelled), IFS uses `level` and NICAM `lev`, both in hPa. `open_3d` unifies them.
- IFS gives ω (Pa/s), not w. IFS has no `rlut`: OLR = −`ttr`/3600 is an **hourly mean**, whereas ICON and NICAM `rlut` are instantaneous.
- The order of `DCS_RUNS` and `SIMS` defines `simulation_index` in the cached netCDF files. Don't reorder them without recomputing.
