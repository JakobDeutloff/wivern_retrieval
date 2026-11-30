# %%
import xarray as xr
from src.grid_helpers import merge_grid, to_healpix, fix_time
import sys

# %% load dataset
path = sys.argv[1]
save_path = sys.argv[2]
ds = xr.open_mfdataset(path, chunks={})
# drop bounds and native grid coordinates, merge_grid re-attaches the grid
ds = ds.drop_vars(
    [v for v in ["height_bnds", "height_2_bnds", "clon_bnds", "clat_bnds", "clon", "clat"] if v in ds.variables]
)
ds = ds.pipe(merge_grid)
# time-invariant files (e.g. the vertical grid) have no time dimension
if "time" in ds.dims:
    ds = ds.pipe(fix_time)
ds = ds.chunk(dict(ncells=-1))


# %% regrid to healpix
to_healpix(ds, save_path=save_path)
# %%
