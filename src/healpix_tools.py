"""Helpers for fields on a nested HEALPix grid (1D numpy arrays over all cells)."""
from functools import cache

import healpy as hp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.constants import EARTH_RADIUS


def cell_area(zoom):
    """Area of one cell at ``zoom`` (km2)."""
    return hp.nside2pixarea(hp.order2nside(zoom)) * (EARTH_RADIUS / 1e3) ** 2


def resolution(zoom):
    """Approximate cell size at ``zoom`` (km), the square root of the cell area."""
    return hp.nside2resol(hp.order2nside(zoom)) * EARTH_RADIUS / 1e3


def block_mean(x, zoom_from, zoom_to):
    """Mean over the nested children of each cell at ``zoom_to`` (no NaN handling)."""
    return x.reshape(-1, 4 ** (zoom_from - zoom_to)).mean(1)


def coarsen_all(x, zoom):
    """NaN-aware block means of a field at ``zoom`` and at all coarser zooms.

    Returns {zoom: field}; a cell is NaN where all its children are NaN.
    """
    ok = np.isfinite(x)
    s, n = np.where(ok, x, 0.0), ok.astype("f8")
    out = {}
    for z in range(zoom, -1, -1):
        with np.errstate(invalid="ignore"):
            out[z] = s / n
        s, n = s.reshape(-1, 4).sum(1), n.reshape(-1, 4).sum(1)
    return out


def coarsen(x, zoom_from, zoom_to):
    """NaN-aware block mean of a field from ``zoom_from`` to ``zoom_to``."""
    return coarsen_all(x, zoom_from)[zoom_to]


@cache
def land_mask(zoom):
    """Boolean mask of the cells whose centre lies on land (Natural Earth 1:110m land,
    cartopy's offline copy), within 45S-45N only (False poleward). Computed at
    min(zoom, 9); finer zooms inherit the mask of their parent."""
    import shapely
    from cartopy.io import shapereader

    z = min(zoom, 9)
    land = shapely.union_all(list(shapereader.Reader(
        shapereader.natural_earth("110m", "physical", "land")).geometries()))
    lon, lat = hp.pix2ang(hp.order2nside(z), np.arange(12 * 4**z), nest=True, lonlat=True)
    lon = np.where(lon > 180, lon - 360, lon)
    mask = np.zeros(lon.size, bool)
    band = np.abs(lat) <= 45
    mask[band] = shapely.contains_xy(land, lon[band], lat[band])
    return np.repeat(mask, 4 ** (zoom - z))


@cache
def lat_band(zoom, lat_max):
    """Boolean mask of the cells whose centre lies within +-lat_max (deg)."""
    nside = hp.order2nside(zoom)
    _, lat = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=True, lonlat=True)
    return np.abs(lat) <= lat_max


def masks_all(mask, zoom, zmax, min_frac=0.5):
    """A boolean mask at ``zoom`` carried to all zooms 0 .. zmax.

    Finer zooms inherit the mask of their parent; at coarser zooms a cell is
    True if at least ``min_frac`` of its children at ``zoom`` are True.
    """
    out = {}
    for z in range(zmax + 1):
        if z >= zoom:
            out[z] = np.repeat(mask, 4 ** (z - zoom))
        else:
            out[z] = block_mean(mask.astype("f8"), zoom, z) >= min_frac
    return out


@cache
def neighbours(zoom):
    """The 8 neighbours of every cell, shape (8, npix); -1 where a cell has only 7."""
    nside = hp.order2nside(zoom)
    return hp.get_all_neighbours(nside, np.arange(hp.nside2npix(nside)), nest=True)


def label_objects(mask, zoom):
    """Connected objects of a boolean mask (cells linked through their 8 neighbours).

    Returns ``labels`` (per cell: -1 outside the mask, else object 0 .. n-1)
    and the number of cells of each object.
    """
    idx = np.flatnonzero(mask)
    pos = np.full(mask.size, -1)
    pos[idx] = np.arange(idx.size)
    nb = neighbours(zoom)[:, idx]
    ok = (nb >= 0) & mask[np.where(nb >= 0, nb, 0)]
    rows = np.broadcast_to(np.arange(idx.size), nb.shape)[ok]
    graph = coo_matrix((np.ones(rows.size, bool), (rows, pos[nb[ok]])),
                       shape=(idx.size, idx.size))
    n, lab = connected_components(graph, directed=False)
    labels = np.full(mask.size, -1)
    labels[idx] = lab
    return labels, np.bincount(lab, minlength=n)


def drop_objects(labels, keep):
    """Remove the objects where ``keep`` is False and renumber the rest 0 .. n-1."""
    new = np.where(keep, np.cumsum(keep) - 1, -1)
    return np.where(labels >= 0, new[labels], -1)


def per_object(labels, n, weights=None):
    """Sum of ``weights`` (or the number of cells) per object 0 .. n-1."""
    sel = labels >= 0
    return np.bincount(labels[sel], None if weights is None else weights[sel], minlength=n)


def _lsq_gradients(cells, zoom, at):
    """Least-squares gradient operator at the cells ``at`` from their (7 or) 8 neighbours
    in a local east/north plane (dx = a cos(lat) dlon, dy = a dlat).

    Returns G (n, 2, 8): d/dx and d/dy of a field x are G[:, 0] and G[:, 1] applied to
    the differences x[neighbour] - x[at]; the positions of ``at`` (n,) and of the
    neighbours (n, 8) in ``cells``; and the latitudes of ``at`` (deg).
    """
    nside = hp.order2nside(zoom)
    nb = hp.get_all_neighbours(nside, at, nest=True)  # (8, n)
    ok = nb >= 0
    nb = np.where(ok, nb, at)  # missing neighbour: itself, weight 0 below
    lon0, lat0 = hp.pix2ang(nside, at, nest=True, lonlat=True)
    lon, lat = hp.pix2ang(nside, nb, nest=True, lonlat=True)
    a = EARTH_RADIUS
    dx = a * np.cos(np.deg2rad(lat0)) * np.deg2rad((lon - lon0 + 180) % 360 - 180)
    dy = a * np.deg2rad(lat - lat0)
    # weighted least squares without intercept: g = (A^T A)^-1 A^T d, A = [dx dy]
    A = np.stack([dx, dy], -1).transpose(1, 0, 2) * ok.T[..., None]  # (n, 8, 2)
    G = np.linalg.solve(A.transpose(0, 2, 1) @ A, A.transpose(0, 2, 1))  # (n, 2, 8)

    i0, inb = np.searchsorted(cells, at), np.searchsorted(cells, nb.T)  # (n,), (n, 8)
    if not (np.array_equal(cells[i0], at) and np.array_equal(cells[inb], nb.T)):
        raise ValueError("cells must contain `at` and all their neighbours")
    return G, i0, inb, lat0


def _derivative(x, G, i0, inb, k):
    """d/dx (k=0) or d/dy (k=1) of x (cell, ...) at the cells of ``_lsq_gradients``,
    shape (n, prod of the other dims)."""
    dx = (x[inb] - x[i0][:, None]).reshape(*inb.shape, -1)  # (n, 8, m)
    return np.einsum("nj,njk->nk", G[:, k], dx)


def divergence(u, v, cells, zoom, at):
    """Horizontal divergence (s-1) of a wind field at the cells ``at``.

    Per cell, the gradients of u and v come from a least-squares fit of the
    differences to its (7 or) 8 neighbours in a local east/north plane
    (dx = a cos(lat) dlon, dy = a dlat); then

        div = du/dx + dv/dy - v tan(lat) / a,

    the last term being the convergence of the meridians (spherical divergence).

    u, v: winds (m s-1) at ``cells`` (sorted HEALPix indices, nested), shape
    (cell, ...). ``cells`` must contain ``at`` and all their neighbours.
    Returns shape (len(at), ...).
    """
    G, i0, inb, lat0 = _lsq_gradients(cells, zoom, at)
    metric = v[i0].reshape(len(at), -1) * np.tan(np.deg2rad(lat0))[:, None] / EARTH_RADIUS
    out = _derivative(u, G, i0, inb, 0) + _derivative(v, G, i0, inb, 1) - metric
    return out.reshape(len(at), *u.shape[1:])


def vorticity(u, v, cells, zoom, at):
    """Relative vorticity (s-1) of a wind field at the cells ``at``, with the
    gradients of ``divergence``:

        zeta = dv/dx - du/dy + u tan(lat) / a.

    Same arguments and shape as ``divergence``.
    """
    G, i0, inb, lat0 = _lsq_gradients(cells, zoom, at)
    metric = u[i0].reshape(len(at), -1) * np.tan(np.deg2rad(lat0))[:, None] / EARTH_RADIUS
    out = _derivative(v, G, i0, inb, 0) - _derivative(u, G, i0, inb, 1) + metric
    return out.reshape(len(at), *u.shape[1:])


def edge_neighbours(cells, zoom):
    """Positions in ``cells`` (sorted nested indices) of the 4 neighbours of every
    cell that share an edge with it, shape (4, n); -1 where the neighbour is not in
    ``cells``. In HEALPix the edge neighbours are the diagonal ones of
    hp.get_all_neighbours (SW, NW, NE, SE); W, N, E, S only share a corner."""
    nb = hp.get_all_neighbours(hp.order2nside(zoom), cells, nest=True)[[0, 2, 4, 6]]
    pos = np.clip(np.searchsorted(cells, nb), 0, cells.size - 1)
    return np.where((nb >= 0) & (cells[pos] == nb), pos, -1)


def grow_objects(core, nb, dilate=False):
    """``core`` (bool, per cell of a cell subset) plus the cells it encloses and (if
    ``dilate``) the cells that share an edge with a core cell.

    ``nb``: edge neighbours from ``edge_neighbours``. Enclosed: the non-core cells
    connected through shared edges into a region that does not touch the edge of the
    subset (a cell with an edge neighbour outside it). Both are taken from ``core``
    alone, so the order does not matter.
    """
    ok = nb >= 0
    has_core_nb = (ok & core[np.where(ok, nb, 0)]).any(0)
    # regions of non-core cells, linked through shared edges
    bg = ~core
    link = ok & bg[np.where(ok, nb, 0)] & bg
    rows = np.broadcast_to(np.arange(core.size), nb.shape)[link]
    n, lab = connected_components(coo_matrix((np.ones(rows.size, bool), (rows, nb[link])),
                                             shape=(core.size, core.size)), directed=False)
    at_edge = np.zeros(n, bool)
    at_edge[lab[~ok.all(0)]] = True
    enclosed = bg & ~at_edge[lab]
    return core | enclosed | (has_core_nb if dilate else False)
