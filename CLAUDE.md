# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Purpose

Early-stage research code for a **WIVERN** (spaceborne Doppler cloud radar) retrieval study. It uses output from a storm-resolving **ICON** simulation (experiment `jed0001`, 1979-01-01 to 1979-01-02) on DKRZ's Levante HPC. The current workflow is:

1. Regrid native ICON output (R2B9 icosahedral grid, dimension `ncells`) to a **HEALPix** grid (zoom 10, nested ordering, dimension `cell`).
2. Explore the regridded fields: OLR (`rlut`), vertical velocity (`wa`) and hydrometeors (`clw`, `cli`, `qr`, `qg`, `qs`) around a 400 km circle centred at 163°E, 9°N in the tropical West Pacific. The circle presumably stands in for a WIVERN conical scan.

## Layout

- [src/grid_helpers.py](src/grid_helpers.py): shared helpers, imported as `from src.grid_helpers import ...`. The repo root therefore has to be on `PYTHONPATH`.
  - `get_grid(ds)`: maps the `grid_file_uri` attribute of an ICON dataset to the local copy under `/pool/data/ICON/grids/public`.
  - `merge_grid(ds)`: attaches the grid coordinates (`clon`/`clat` converted to degrees) and renames grid `cell` → `ncells`.
  - `to_healpix(ds, save_path=None, zoom=10)`: remaps with precomputed weights from `easygems.remap.apply_weights` via `xr.apply_ufunc` (dask-parallelized). It writes netCDF if `save_path` is given and otherwise returns the dataset.
  - `fix_time(ds)`: rounds `time` to minute precision.
- [scripts/regrid/](scripts/regrid/): Slurm batch regridding.
  - `master_healpix.py` calls `sbatch submit.sh <in> <out>` once per ICON output file (`atm_2d_all`, `atm_3d_wind`, `atm_3d_cloud`, `atm_3d_termo`).
  - `submit.sh` is the Slurm job script (account `bu1562`, partition `compute`, 256G). It sets `PYTHONPATH` and runs `to_healpix.py`.
  - `to_healpix.py` opens one file, selects the single timestep `1979-01-02T21:00`, drops `height_bnds` and regrids to `<name>_hp.nc`.
  - `concat*.out/.err` files are Slurm logs and are not source code.
- [scripts/first_look.py](scripts/first_look.py): interactive exploration script made of `# %%` cells (VS Code / Jupyter style). It loads `merged_hp.nc`, attaches HEALPix lat/lon, makes maps and selects cells on and inside the circle (`hp.ang2pix`, `hp.query_disc`).

## Environment and running

- Python env: `/home/m/m301049/.conda/envs/main/bin/python`. Key packages are xarray, dask, numpy, healpy, easygems, matplotlib and cartopy.
- Run regridding from the repo root: `python scripts/regrid/master_healpix.py`. This submits the Slurm jobs, and the script `chdir`s into `scripts/regrid` so the logs land there.
- Run `first_look.py` cell-by-cell in an interactive session. It does not currently import from `src`.
- There are no tests, packaging, linting or build setup.

## Data paths (hard-coded)

- ICON raw output: `/work/mh0731/m301049/icon/experiments/jed0001/work/run_19790101T000000-19790102T235920/`
- Regridded output: `/work/mh0731/m301049/icon/experiments/jed0001/outdata/`
- Remap weights: `/home/m/m301049/aqua_processing/data/weights_z10.nc`. This lives outside the repo and is specific to R2B9 → HEALPix zoom 10.
- ICON grids: `/pool/data/ICON/grids/public/`

## Gotchas

- `first_look.py` expects `outdata/merged_hp.nc`, but the regrid jobs write four separate `*_hp.nc` files. The step that merges them is **not in the repo**.
- HEALPix data uses **nested** ordering everywhere (`nest=True` in healpy calls).
- Vertical levels are model levels, not pressure levels (`height_2` for `wa`). Level 64 is roughly 500 hPa, and plots usually show levels 30–89 with the axis inverted.
- `dunmmy.nc` in the root is an empty, stray HDF5/netCDF file.
