"""Write rlut of the 2D HEALPix files to one Zarr store that TOOCAN can read (zarr_url)."""

import sys

import xarray as xr

outdata = "/work/mh0731/m301049/icon/experiments/jed0001/outdata/"
files = [
    outdata + "jed0001_atm_2d_all_19790102T000000Z_hp.nc",
    outdata + "jed0001_atm_2d_all_19790103T000000Z_hp.nc",
]
out = sys.argv[1] if len(sys.argv) > 1 else outdata + "jed0001_rlut_hp.zarr"

ds = xr.concat(
    [xr.open_dataset(f, chunks={})[["rlut"]] for f in files], dim="time"
)
ds = ds.drop_vars([c for c in ds.coords if c != "time"])
ds = ds.sortby("time")
assert ds.indexes["time"].is_unique, "duplicate time steps"
assert ds.sizes["cell"] == 12 * 1024**2, "not a global zoom-10 grid"

# scalar crs variable with the HEALPix attributes TOOCAN checks
ds["crs"] = xr.DataArray(
    0, attrs={"grid_mapping_name": "healpix", "healpix_nside": 1024, "healpix_order": "nest"}
)
ds["rlut"].attrs["grid_mapping"] = "crs"
ds["rlut"].encoding = {}

ds = ds.chunk({"time": 1, "cell": -1})
print(ds)
ds.to_zarr(out, mode="w")
print(f"written {out}")
