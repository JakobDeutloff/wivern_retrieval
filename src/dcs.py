"""Deep convective systems (DCS) from OLR and their mass fluxes.

DCS objects at zoom Z_MASK (9, ~13 km):
  1. OLR at zoom 9 (block mean of the OLR zoom) -> IR brightness temperature Tb
     with the TOOCAN 2.08 polynomial.
  2. cold cells: Tb < TB_MAX (235 K, the warmest TOOCAN threshold, TabBT_Ts).
  3. objects: cold cells connected through their 8 HEALPix neighbours; objects
     smaller than MIN_AREA (625 km2, TOOCAN minAreaSeed) are dropped.
"""
import numpy as np

from src.hackathon import olr_snapshot
from src.healpix_tools import cell_area, drop_objects, label_objects
from src.thermo import olr_to_tb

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
