"""Deep convective systems (DCS) from OLR and their mass fluxes.

DCS objects at zoom Z_MASK (9, ~13 km):
  1. OLR at zoom 9 (block mean of the OLR zoom) -> IR brightness temperature Tb
     with the TOOCAN 2.08 polynomial.
  2. cold cells: Tb < TB_MAX (235 K, the warmest TOOCAN threshold, TabBT_Ts).
  3. objects: cold cells connected through their 8 HEALPix neighbours; objects
     smaller than MIN_AREA (625 km2, TOOCAN minAreaSeed) are dropped.

Or the DCS tracked by TOOCAN (scripts/toocan), read from its label Zarr at the
same zoom (``toocan_objects``).
"""
import glob
from functools import cache

import numpy as np
import xarray as xr

from src.hackathon import (LAT_MAX, SIMS, TOOCAN_DIR, level_snapshot, olr_snapshot,
                           w_snapshot)
from src.healpix_tools import cell_area, coarsen, drop_objects, label_objects, lat_band
from src.thermo import olr_to_tb, theta_e

Z_MASK = 9
TB_MAX = 235.0  # K
MIN_AREA = 625.0  # km2
CELL_AREA = cell_area(Z_MASK)  # km2


def dcs_objects(name, time):
    """DCS objects at Z_MASK (global).

    Returns ``labels`` (per zoom-9 cell: -1 outside DCS, else object index
    0 .. n-1) and ``area`` (km2 per object).
    """
    cold = olr_to_tb(olr_snapshot(name, time, Z_MASK)) < TB_MAX
    labels, n_cells = label_objects(cold, Z_MASK)
    area = n_cells * CELL_AREA
    keep = area >= MIN_AREA
    return drop_objects(labels, keep), area[keep]


def dcs_mask(name, time):
    """Boolean DCS mask at Z_MASK (global)."""
    return dcs_objects(name, time)[0] >= 0


@cache
def toocan_labels(name):
    """TOOCAN label store of one run (lazy): DCS_number (time, healpix_index),
    hourly, zoom 9 nested, only the cells within 40S-40N; 0 = no DCS. Zarr v3."""
    return xr.open_zarr(f"{TOOCAN_DIR}/{name}/TOOCAN_{name}_2020_nside512.zarr").DCS_number


def toocan_tracks(name, variables=("INT_duration", "INT_surfmaxkm2_235K", "INT_latInit",
                                    "INT_DCS_qualitycontrol")):
    """Per-DCS (lifetime) variables of all TOOCAN tracks of a run, from the
    monthly FileTracking files (each DCS is in exactly one file)."""
    files = sorted(glob.glob(f"{TOOCAN_DIR}/{name}/FileTracking_NETCDF/*/*.nc"))
    parts = [xr.open_dataset(f)[list(variables)].load().drop_vars("DCS") for f in files]
    return xr.concat(parts, "DCS")


@cache
def toocan_olr(name):
    """Hourly zoom-9 OLR (W m-2) that TOOCAN tracked (lazy, global, Zarr v3)."""
    return xr.open_zarr(f"{TOOCAN_DIR}/olr/{name}_rlut_PT1H_z9.zarr").rlut


def toocan_tb(name, time):
    """Global zoom-9 brightness temperature (K) from the OLR TOOCAN tracked, so
    that Tb < TB_MAX is consistent with the TOOCAN labels at the same hour."""
    return olr_to_tb(toocan_olr(name).sel(time=time).values.astype("f8"))


def toocan_mask(name, time):
    """Boolean mask of all DCS tracked by TOOCAN at one hour, at Z_MASK (global;
    False outside 40S-40N, where TOOCAN has no data)."""
    da = toocan_labels(name)
    mask = np.zeros(12 * 4**Z_MASK, bool)
    mask[da.healpix_index.values] = da.sel(time=time).values > 0
    return mask


def toocan_objects(name, time, store=None, zoom=Z_MASK):
    """DCS tracked by TOOCAN at one time step (global label field).

    Returns ``labels`` (per cell: -1 outside DCS, else object index 0 .. n-1),
    ``area`` (km2 per object) and the TOOCAN ids (INT_DCSnumber) of the
    objects. The area is the TOOCAN 235 K cold-cloud area at that time step
    (pixel count x cell area, equal to LC_surfkm2_235K of the tracking files).
    It can be below TOOCAN's minAreaSeed, which only applies to the seed.

    By default the hackathon run ``name`` (zoom Z_MASK); for another run pass
    its label Zarr ``store`` and ``zoom`` (e.g. jed0001: zoom 10).
    """
    da = toocan_labels(name) if store is None else xr.open_zarr(store).DCS_number
    lab = da.sel(time=time).values
    ids, inv, n_cells = np.unique(lab, return_inverse=True, return_counts=True)
    labels = np.full(12 * 4**zoom, -1)
    has0 = int(ids[0] == 0)
    labels[da.healpix_index.values] = inv - has0  # 0 (no DCS) -> -1
    return labels, n_cells[has0:] * cell_area(zoom), ids[has0:]


def theta_e_tropics(name, time, p):
    """theta_e (K) at ``p`` (hPa) of the tropical zoom-9 cells, from block means of T and q."""
    zmax = SIMS[name]["zoom"]
    tropics = lat_band(Z_MASK, LAT_MAX)
    tq = [coarsen(x, zmax, Z_MASK)[tropics] for x in level_snapshot(name, time, p)]
    return theta_e(*tq, p)


def tropical_fields(name, time, labels, p):
    """Signed mass flux f (kg s-1), theta_e (K) and object label of the tropical
    zoom-9 cells at ``p`` (hPa); ``labels`` are the global object labels.

    f is the block mean of rho w from the highest zoom times the cell area.
    Cells without valid data get f = 0 and the median theta_e.
    """
    tropics = lat_band(Z_MASK, LAT_MAX)
    w, rho = w_snapshot(name, time, p, with_rho=True)
    f = coarsen(rho * w, SIMS[name]["zoom"], Z_MASK)[tropics] * CELL_AREA * 1e6
    th = theta_e_tropics(name, time, p)
    ok = np.isfinite(f) & np.isfinite(th)
    return np.where(ok, f, 0), np.where(ok, th, np.nanmedian(th)), labels[tropics]


def iso_flux(f, th, d_theta):
    """Per-cell share of the isentropic upward mass flux.

    After Pauluis & Mrowiec (2013), at one level: the signed mass fluxes ``f``
    are summed per bin of width ``d_theta`` of the equivalent potential
    temperature ``th``: Psi_b = sum of f in bin b. Up- and downward motion at
    the same theta_e (waves) cancel; the isentropic upward flux is
    sum_b max(Psi_b, 0). It is shared out among the rising cells of a bin in
    proportion to their flux: max(f_i, 0) * max(Psi_b, 0) / U_b, U_b = sum of
    max(f_i, 0) in bin b. The result adds up to the isentropic upward flux.
    """
    b = np.floor(th / d_theta).astype(int)
    b -= b.min()
    psi = np.bincount(b, weights=f)
    up = np.bincount(b, weights=np.maximum(f, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.where(up > 0, np.maximum(psi, 0) / up, 0)
    return np.maximum(f, 0) * factor[b]


def size_bins(area, n_bins, rng):
    """Split objects into ``n_bins`` groups of equal size, from small to large.

    Returns a list of index arrays into ``area``. Areas are multiples of the
    cell area, so ties at a group edge are broken in random order.
    """
    order = np.lexsort((rng.random(area.size), area))
    return np.array_split(order, n_bins)
