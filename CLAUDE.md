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
- `healpix_tools.py`: numpy helpers for nested HEALPix fields: coarsening, masks, connected objects and horizontal divergence (least squares over the 8 neighbours).
- `hackathon.py`: hackathon catalog access (plus the local ICON `hsc0021` store), run definitions (`SIMS`, `DCS_RUNS`, `TOOCAN_RUNS`) and shared settings (`TIMES`: 70 snapshots for the DCS scripts, `TIMES_ALL`: all 1460 six-hourly ones, `LAT_MAX`, `COLORS`).
- `dcs.py`: DCS detection (Tb threshold, or TOOCAN labels via `toocan_objects`) and the mass-flux methods (isentropic flux, size bins).
- `w_pdf.py`: w histograms per zoom and PDF helpers.
- `plotting.py`: plot folder and shared plot functions, incl. global map axes and the DCS overlay (`draw_objects`).

Scripts are mostly made of `# %%` cells (VS Code / Jupyter style):

- [scripts/regrid/](scripts/regrid/): Slurm regridding of `jed0001`. `master_healpix.py` submits one job per output stream (`<name>_hp.nc`), and `concat_hp.py` merges them into `merged_hp.nc`. The `*.out/.err` files are Slurm logs.
- [scripts/wivern_retrieval/first_look.py](scripts/wivern_retrieval/first_look.py): the WIVERN circle analysis on `jed0001` for the second presentation (`plots/presentation_wivern_1/jed0001_*`): global w300 maps with the TOOCAN DCS, w300 at the circle, the condensate along the circle, and the divergence retrieval. The reference divergence is −dω/dp of the circle-mean w, compared with the line integral from all circle cells and with WIVERN-like noise (3 m s-1, 200 realisations) from all 500 circle cells, 10 points or the cloudy cells. It loads `outdata/merged_hp_one_ts.nc`; the script that creates that file is not in the repo. It runs in `hackathon3` (TOOCAN labels are Zarr v3), in about 1 min.
- [scripts/wivern_retrieval/global_w_hsc.py](scripts/wivern_retrieval/global_w_hsc.py): global w300 snapshots from `hsc0021`: zoom 11 next to zoom 3, without and with the TOOCAN DCS, plus a zoom on the largest DCS (without and with the 800 km WIVERN circle centred on it), and the reference profiles of the area-mean divergence (computed per level, checked against the line integral) and w over that circle, for the WIVERN presentation. It runs in `hackathon3`, and the plots go to `plots/presentation_wivern_1/`. The WIVERN work is moving from `jed0001` to `hsc0021`.
- [scripts/hackathon/](scripts/hackathon/): the analyses below. Each caches its results under `/work/mh0731/m301049/hackathon/`, and `RECOMPUTE = True` forces a rerun.
  - `large_scale_vel.py`: w300 PDFs per zoom from all 1460 six-hourly snapshots (`TIMES_ALL`), read one time chunk at a time (`time_blocks`, run in parallel by `sum_over_blocks`). It needs `hackathon3` (hsc0021) and runs one run at a time in forked processes: threads stall the reads, and opening every run costs ~12 GB per process. Finished runs are saved, so an interrupted job resumes. Submit it as a fresh script (sbatch line in its header).
  - `dcs_vel.py`: w500 PDFs inside DCS.
  - `dcs_massflux.py`: upward and convective mass flux by DCS size.
  - `dcs_isoflux.py`: isentropic mass flux by DCS size, totals and a θe histogram.
  - `toocan_w_pdf.py`: the w300 PDFs of zooms 3–9 for `TOOCAN_RUNS`, with the share of each w bin inside TOOCAN DCS: each cell is weighted by the fraction of its zoom-9 pixels in any DCS. It runs one Slurm job per run (`--run <name>`) and then a combine/plot run; the sbatch lines are in its header. Once the histograms are cached, the plot run takes seconds; it also writes the zoom-3 presentation version to `plots/presentation_wivern_1/`.
  - `dcs_toocan_isoflux.py`: the same isentropic mass flux by size, but for the DCS tracked by TOOCAN (size = TOOCAN 235 K area at the snapshot hour), for `TOOCAN_RUNS` (ICON, i.e. hsc0021, IFS, NICAM). Snapshots are independent; lifetime accumulation is not yet considered. Its last cell makes a bar plot of the total isentropic flux per run with the DCS part hatched.
  - `toocan_precip.py`: the same size-contribution plot as `dcs_toocan_isoflux.py`, but for the tropical precipitation (mean over the hour ending at the snapshot, `precip_snapshot`), same 70 snapshots and TOOCAN DCS.
  - `dcs_conceptual_model.py`: tests the conceptual model X_DCS = Σ A·n(A)·f = f·A_DCS (constant precipitation or isentropic flux per DCS area f) on the caches of `toocan_precip.py` and `dcs_toocan_isoflux.py`: over time (f from alternating blocks of 4 snapshots; even/odd snapshots would split the UTC hours), over size bins, and between models (N·⟨A⟩·f, pooled f). Runs in seconds.
  - `dcs_flux_categories.py`: splits the tropical isentropic flux at 300 hPa (70 snapshots, `TOOCAN_RUNS`) into four zoom-9 cell categories: TOOCAN DCS; short-lived deep (Tb < 235 K outside a DCS, Tb from the OLR TOOCAN tracked, `toocan_tb`); shallow (Tb ≥ 235 K, hydrometeor water path > 1e-3 kg m-2, `water_path_snapshot`); and cloud-free. It makes a stacked bar plot.
  - `toocan_dcs_stats.py`: distributions of the DCS lifetime-maximum 235 K area and of the lifetime, from the TOOCAN tracking files (`toocan_tracks`), for DCS initiated within ±30° and not touching the 40° domain edge.
- [scripts/toocan/](scripts/toocan/): TOOCAN DCS tracking on the hackathon OLR (Slurm array jobs via `submit.sh`; the paths are in `common.sh`).
- [scripts/beach_improvement/](scripts/beach_improvement/): the BEACH `wvel` check and the figure for the pydropsonde PR.
- [notes/vn_regression/](notes/vn_regression/) (gitignored, local only): LaTeX note on the divergence regression using only v_n (WIVERN HLoS) and its error propagation; `make_figures.py` (main env) makes its figures, and the PDF is built with `module load texlive/live2025-gcc-13.3.0` and `pdflatex` (run twice).

## Environment and running

- `main` env, `/home/m/m301049/.conda/envs/main/bin/python`: regridding. Key packages are xarray, dask, healpy, easygems and cartopy.
- `hackathon` env, `/home/m/m301049/.conda/envs/hackathon/bin/python`: everything that reads the hackathon catalog, i.e. `src/hackathon.py`, `src/dcs.py` and `scripts/hackathon/`. It needs intake 0.7, because `main` has intake 2.x and cannot read the catalog.
- `hackathon3` env, `/home/m/m301049/.conda/envs/hackathon3/bin/python`: a clone of `hackathon` with zarr 3. It is needed for anything that reads Zarr v3 stores (ICON `hsc0021`, the TOOCAN label Zarrs), e.g. `dcs_toocan_isoflux.py`.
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
- ICON `hsc0021` (not in the catalog, Zarr v3): `/work/mh1498/m300876/icon_ver13052026/icon-mpim/experiments/hsc0021/outdata/hsc0021.zarr/` (groups such as `PT6H_point_z11` for 3D fields, w is `wa_phy`).
- TOOCAN output: `/work/mh0731/m301049/hackathon/toocan/<run>/` (label Zarr `TOOCAN_<run>_2020_nside512.zarr` and monthly `FileTracking_NETCDF/`). For `jed0001`: `.../jed0001/outdata/toocan/` (`TOOCAN_jed0001_1979_nside1024.zarr`, zoom 10, half-hourly on 1979-01-02; read with `toocan_objects(..., store=, zoom=10)`).

## Gotchas

- HEALPix data uses **nested** ordering everywhere (`nest=True` in healpy calls).
- `jed0001`: vertical levels are model levels, not pressure levels (`height_2` for `wa`). Level 64 is roughly 500 hPa, full level 55 roughly 300 hPa (9.6 km, tropical mean).
- `merged_hp_one_ts.nc` is not chunked: a variable is one contiguous (level, cell) block. Read whole levels (`isel(height_2=k)`, seconds); a sparse cell subset over all levels reads the whole variable (minutes).
- Hackathon runs are on pressure levels, but the names differ: ICON `pressure` is in Pa (mislabelled), IFS uses `level` and NICAM `lev`, both in hPa. `open_3d` unifies them.
- IFS gives ω (Pa/s), not w. IFS has no `rlut`: OLR = −`ttr`/3600 is an **hourly mean**, whereas ICON and NICAM `rlut` are instantaneous.
- `hsc0021` Zarr: the `pressure` coordinate is stored in reverse order to the data (the level labelled 1000 hPa has zg ≈ 47 km). `open_sim` flips it (`flip_levels` in `SIMS`); check zg if you read the store directly.
- TOOCAN label Zarr: `DCS_number` (0 = none), hourly, zoom 9, only the cells within 40°S–40°N (`healpix_index`). Its labels at an hour are exactly the tracked DCS alive then, and pixel count × cell area = `LC_surfkm2_235K`. `minAreaSeed` (625 km²) applies to the seed only, so DCS can be 1 pixel at a given hour.
- The order of `DCS_RUNS` and `SIMS` defines `simulation_index` in the cached netCDF files. Don't reorder them without recomputing.
- Zarr reads whole chunks: ICON d3hp003 and NICAM hold 4 time steps per chunk, ARP-GEM 28 (× 10 levels), hsc0021 all 25 levels. Reading single snapshots wastes most of the I/O; group times with `time_blocks`.
- IFS has only zooms 7 and 11 in the catalog, and zoom 7 is interpolated, not a block mean, so don't coarsen from it. It is fine for the density (`w_block(..., rho_zoom=7)`). The ICON (d3hp003, hsc0021) coarse zooms are exact block means.
- Naming: "ICON" in plots is `hsc0021`, our main ICON run from now on; the hackathon ICON run `icon_d3hp003` is "ICON gh". `DCS_RUNS` still uses ICON gh.
- `hackathon3` + cartopy: PROJ picks up the system `proj.db`, which is too old. Before importing cartopy, set `PROJ_DATA` and `PROJ_LIB` to `/home/m/m301049/.conda/envs/hackathon3/share/proj`.
- `easygems.healpix_show` samples the field at the figure dpi it has when it draws. Create the figure with `dpi=300`, or zoom-11 maps come out blocky even when saved at 300 dpi.
- Water path (`WATER_PATH` in `src/hackathon.py`): hsc0021 sums the hourly means of liquid, ice, rain, snow and graupel; IFS sums the instantaneous liquid, ice, rain and snow; NICAM has only liquid + ice, 3-hourly at :30, so the steps ±1.5 h around the snapshot are averaged.
- Precipitation (`PRECIP` in `src/hackathon.py`) is an hourly mean in all three TOOCAN runs, but labelled differently: hsc0021 `PT1H_mean` at the end of the hour, IFS `tp` (m) accumulated over the hour ending at the step, NICAM `pr` at the middle of the hour (:30). NICAM's full-hour steps are all NaN.
