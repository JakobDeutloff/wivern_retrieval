"""Line integrals along circles on the HEALPix grid (nested ordering)."""
import numpy as np
import healpy as hp
import xarray as xr

EARTH_RADIUS = 6_371_000  # m


def get_circle(nside, lon0=163, lat0=9, radius=400_000):
    """HEALPix cells (nested) overlapped by a circle on the sphere.

    The circle is sampled at ~1/50 of the grid spacing and every sample is
    assigned to its cell. Per cell, the arc length of the circle inside it and
    the arc-length-weighted mean outward normal are accumulated, so that a line
    integral reduces to a weighted sum over cells.

    Parameters
    ----------
    nside : int
        HEALPix nside of the grid.
    lon0, lat0 : float
        Centre of the circle in degrees.
    radius : float
        Radius of the circle in m (great-circle distance).

    Returns
    -------
    xr.Dataset
        Along dim ``cell`` (ordered clockwise around the circle, starting north):
        ``cell`` (HEALPix index), ``dl`` (arc length in the cell, m), ``n_east``,
        ``n_north`` (unit outward normal), ``weight`` (fraction of the circle
        represented by the cell, dl / perimeter), ``lon``, ``lat`` (cell centres).
        Attributes ``perimeter`` and ``area`` (m, m^2) of the circle.
    """
    delta = radius / EARTH_RADIUS  # angular radius
    perimeter = 2 * np.pi * EARTH_RADIUS * np.sin(delta)
    area = 2 * np.pi * EARTH_RADIUS**2 * (1 - np.cos(delta))

    # dense samples on the circle: destination from centre along bearing theta
    n_samples = int(np.ceil(50 * perimeter / (hp.nside2resol(nside) * EARTH_RADIUS)))
    theta = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    phi0, lam0 = np.deg2rad(lat0), np.deg2rad(lon0)
    phi = np.arcsin(
        np.sin(phi0) * np.cos(delta) + np.cos(phi0) * np.sin(delta) * np.cos(theta)
    )
    lam = lam0 + np.arctan2(
        np.sin(theta) * np.sin(delta) * np.cos(phi0),
        np.cos(delta) - np.sin(phi0) * np.sin(phi),
    )

    # outward normal = bearing from the circle point to the centre + 180°
    bearing_to_centre = np.arctan2(
        np.sin(lam0 - lam) * np.cos(phi0),
        np.cos(phi) * np.sin(phi0) - np.sin(phi) * np.cos(phi0) * np.cos(lam0 - lam),
    )
    bearing_out = bearing_to_centre + np.pi

    # assign samples to cells, keep the order around the circle
    pix = hp.ang2pix(nside, np.rad2deg(lam), np.rad2deg(phi), nest=True, lonlat=True)
    cells, first, inverse = np.unique(pix, return_index=True, return_inverse=True)
    order = np.argsort(first)
    dl_sample = perimeter / n_samples
    dl = np.bincount(inverse, minlength=cells.size) * dl_sample
    n_east = np.bincount(inverse, weights=np.sin(bearing_out)) * dl_sample / dl
    n_north = np.bincount(inverse, weights=np.cos(bearing_out)) * dl_sample / dl

    cells = cells[order]
    lon, lat = hp.pix2ang(nside, cells, nest=True, lonlat=True)
    return xr.Dataset(
        {
            "dl": ("cell", dl[order]),
            "n_east": ("cell", n_east[order]),
            "n_north": ("cell", n_north[order]),
            "weight": ("cell", dl[order] / perimeter),
        },
        coords={"cell": cells, "lon": ("cell", lon), "lat": ("cell", lat)},
        attrs={"perimeter": perimeter, "area": area},
    )


def subsample_circle(circ, n):
    """Reduce the circle from ``get_circle`` to ``n`` evenly spread cells.

    The ordered cells are split into ``n`` contiguous arcs; the middle cell of
    each arc is kept and gets the summed weight of its arc, i.e. the fraction
    of the circle it represents. ``position`` is the index of each kept cell
    along ``circ``, for selecting the same points from data on the circle.
    """
    blocks = np.array_split(np.arange(circ.sizes["cell"]), n)
    keep = np.array([b[len(b) // 2] for b in blocks])
    weight = [circ["weight"].values[b].sum() for b in blocks]
    sub = circ.isel(cell=keep)
    return sub.assign(weight=("cell", np.asarray(weight)), position=("cell", keep))


def _position(lon, lat, lon0, lat0):
    """Distance (m) and bearings (rad) of points relative to the circle centre.

    Returns the great-circle distance from the centre, the bearing of each
    point as seen from the centre and the outward bearing at each point
    (direction pointing away from the centre).
    """
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    phi0, lam0 = np.deg2rad(lat0), np.deg2rad(lon0)
    cos_d = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(lam - lam0)
    dist = EARTH_RADIUS * np.arccos(np.clip(cos_d, -1, 1))
    bearing_from_centre = np.arctan2(
        np.sin(lam - lam0) * np.cos(phi),
        np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(lam - lam0),
    )
    bearing_to_centre = np.arctan2(
        np.sin(lam0 - lam) * np.cos(phi0),
        np.cos(phi) * np.sin(phi0) - np.sin(phi) * np.cos(phi0) * np.cos(lam0 - lam),
    )
    return dist, bearing_from_centre, bearing_to_centre + np.pi


RD = 287.04  # gas constant of dry air, J kg-1 K-1
G = 9.80665  # gravitational acceleration, m s-2


MIN_POINTS = 6  # minimum number of valid points per level (as in pydropsonde)


def _point_weights(ds, weights, bearing, mask=None, min_points=MIN_POINTS):
    """Weights of the points per level, shape (cell, n_other).

    Without a mask the given weights are used at every level. With a mask, the
    weights of the valid points are recomputed at each level from their
    angular position on the circle: each valid point represents the arc
    halfway to its valid neighbours on either side (weights sum to 1).
    Masked points get weight 0; levels with fewer than ``min_points`` valid
    points get NaN.
    """
    template = ds["ua"].transpose("cell", ...)
    n_cell = template.sizes["cell"]
    n_other = int(np.prod(template.shape[1:]))
    base = np.asarray(weights, dtype=float)[:, None]
    if mask is None:
        return np.broadcast_to(base, (n_cell, n_other)).copy()

    valid_all = mask.broadcast_like(template).transpose("cell", ...).values
    valid_all = valid_all.reshape(n_cell, n_other).astype(bool)
    theta = np.mod(bearing, 2 * np.pi)
    order = np.argsort(theta)

    w = np.zeros((n_cell, n_other))
    for j in range(n_other):
        valid = valid_all[order, j]
        idx, th = order[valid], theta[order][valid]
        if idx.size < min_points:
            w[:, j] = np.nan
            continue
        gaps = np.diff(np.append(th, th[0] + 2 * np.pi))  # gap to the next point
        w[idx, j] = (gaps + np.roll(gaps, 1)) / (4 * np.pi)
    return w


def _template(ds):
    """Empty profile with the non-``cell`` dims of ``ua``."""
    return (
        ds["ua"].transpose("cell", ...).isel(cell=0, drop=True)
        .drop_vars(["lon", "lat"], errors="ignore")
    )


def line_int_div(ds, weights, lon0=163, lat0=9, radius=400_000, mask=None):
    """Area-mean horizontal divergence from the line integral around a circle.

    Divergence theorem (Bony and Stevens 2019, Eq. 3):

        D = 1/A * closed_integral(V_n dl)
          = P/A * sum_i w_i (u_i n_east,i + v_i n_north,i),

    with P, A perimeter and area of the spherical circle, w_i the fraction of
    the circle represented by point i and n the outward normal at the point.

    Parameters
    ----------
    ds : xr.Dataset
        Points on the circle along dim ``cell`` with ``ua``, ``va`` and
        coordinates ``lon``, ``lat`` (deg).
    weights : array-like, (cell,)
        Fraction of the circle each point represents (should sum to 1).
    lon0, lat0 : float
        Centre of the circle in degrees.
    radius : float
        Radius of the circle in m.
    mask : xr.DataArray of bool, optional
        True where a point is used (same dims as ``ua``, e.g. cloudy points).
        Weights are then recomputed per level from the positions of the valid
        points (see ``_point_weights``).

    Returns
    -------
    xr.DataArray
        Horizontal divergence D = du/dx + dv/dy in s-1 along the remaining
        dims of ``ua`` (e.g. height); NaN where too few points are valid.
    """
    delta = radius / EARTH_RADIUS
    perimeter = 2 * np.pi * EARTH_RADIUS * np.sin(delta)
    area = 2 * np.pi * EARTH_RADIUS**2 * (1 - np.cos(delta))

    _, bearing, bearing_out = _position(ds["lon"].values, ds["lat"].values, lon0, lat0)
    w = _point_weights(ds, weights, bearing, mask)

    u = ds["ua"].transpose("cell", ...).values.reshape(w.shape)
    v = ds["va"].transpose("cell", ...).values.reshape(w.shape)
    v_out = u * np.sin(bearing_out)[:, None] + v * np.cos(bearing_out)[:, None]
    # masked points have weight 0; avoid 0 * nan if their winds are missing
    flux = np.where(w == 0, 0.0, w * v_out).sum(axis=0)
    template = _template(ds)
    div = flux.reshape(template.shape) * perimeter / area
    return template.copy(data=div).rename("div").assign_attrs(units="s-1")


def lin_reg_div(ds, weights, lon0=163, lat0=9, mask=None):
    """Area-mean horizontal divergence from a linear regression of the wind.

    Following Lenschow et al. (2007) and Bony and Stevens (2019, Eq. 4), the
    wind at each level is fitted as

        u = u0 + du/dx * dx + du/dy * dy   (same for v)

    by weighted least squares, with dx, dy the eastward and northward
    displacements (m) of the points from the circle centre (local tangent
    plane). Then D = du/dx + dv/dy.

    Parameters
    ----------
    ds : xr.Dataset
        Points along dim ``cell`` with ``ua``, ``va`` and coordinates ``lon``,
        ``lat`` (deg).
    weights : array-like, (cell,)
        Fraction of the circle each point represents (regression weights).
    lon0, lat0 : float
        Centre of the circle in degrees.
    mask : xr.DataArray of bool, optional
        True where a point is used (same dims as ``ua``, e.g. cloudy points).
        Weights are then recomputed per level from the positions of the valid
        points (see ``_point_weights``).

    Returns
    -------
    xr.DataArray
        Horizontal divergence D in s-1 along the remaining dims of ``ua``;
        NaN where too few points are valid.
    """
    dist, bearing, _ = _position(ds["lon"].values, ds["lat"].values, lon0, lat0)
    dx, dy = dist * np.sin(bearing), dist * np.cos(bearing)
    w = _point_weights(ds, weights, bearing, mask)
    design = np.stack([np.ones_like(dx), dx, dy], axis=-1)

    u = ds["ua"].transpose("cell", ...).values.reshape(w.shape)
    v = ds["va"].transpose("cell", ...).values.reshape(w.shape)
    div = np.full(w.shape[1], np.nan)
    if mask is None:  # same weights at all levels: one solve for all levels
        sw = np.sqrt(w[:, :1])
        coef_u = np.linalg.lstsq(sw * design, sw * u, rcond=None)[0]
        coef_v = np.linalg.lstsq(sw * design, sw * v, rcond=None)[0]
        div = coef_u[1] + coef_v[2]
    else:
        for j in range(w.shape[1]):
            use = w[:, j] > 0
            if not use.any():  # NaN weights (too few points)
                continue
            sw = np.sqrt(w[use, j])[:, None]
            a = sw * design[use]
            coef_u = np.linalg.lstsq(a, sw[:, 0] * u[use, j], rcond=None)[0]
            coef_v = np.linalg.lstsq(a, sw[:, 0] * v[use, j], rcond=None)[0]
            div[j] = coef_u[1] + coef_v[2]

    template = _template(ds)
    return template.copy(data=div.reshape(template.shape)).rename("div").assign_attrs(units="s-1")


def density(ds):
    """Moist air density p / (Rd * Tv), Tv = T * (1 + 0.608 q), kg m-3."""
    return ds["pfull"] / (RD * ds["ta"] * (1 + 0.608 * ds["hus"]))


def to_half_levels(x, zghalf, log=False, surface=None):
    """Interpolate a full-level profile linearly in height to the half levels.

    Profiles are ordered top to bottom (ICON convention); full levels lie
    midway between half levels. The top and bottom half levels take the
    nearest full-level value unless ``surface`` is given.

    Parameters
    ----------
    x : array-like, (n,)
        Profile on full levels.
    zghalf : array-like, (n + 1,)
        Half-level heights, m (last = surface).
    log : bool
        Interpolate log(x) instead of x (use for pressure).
    surface : float, optional
        Value at the lowest half level (e.g. surface pressure).

    Returns
    -------
    np.ndarray, (n + 1,)
    """
    x, zghalf = np.asarray(x, dtype=float), np.asarray(zghalf, dtype=float)
    y = np.log(x) if log else x
    dz = zghalf[:-1] - zghalf[1:]
    y_half = np.empty(y.size + 1)
    y_half[1:-1] = (y[:-1] * dz[1:] + y[1:] * dz[:-1]) / (dz[:-1] + dz[1:])
    y_half[0], y_half[-1] = y[0], y[-1]
    x_half = np.exp(y_half) if log else y_half
    if surface is not None:
        x_half[-1] = surface
    return x_half


def omega(div, p_half):
    """Pressure velocity from horizontal divergence (hydrostatic continuity).

    d(omega)/dp = -D, integrated from omega = 0 at the surface
    (as in pydropsonde, Bony and Stevens 2019):

        omega(p) = -integral_{p_sfc}^{p} D dp'

    Parameters
    ----------
    div : array-like, (n,)
        Horizontal divergence on full levels (top to bottom), s-1.
    p_half : array-like, (n + 1,)
        Pressure on half levels (top to bottom, last = surface), Pa.

    Returns
    -------
    np.ndarray, (n + 1,)
        omega on half levels, Pa s-1 (positive = downward motion).
    """
    div, p_half = np.asarray(div, dtype=float), np.asarray(p_half, dtype=float)
    dp = p_half[1:] - p_half[:-1]  # layer pressure thickness (> 0)
    return np.append(np.cumsum((div * dp)[::-1])[::-1], 0.0)


def w_from_omega(omega, rho_half):
    """Vertical velocity w = -omega / (rho g) (hydrostatic), m s-1.

    Neglects the local pressure tendency and horizontal pressure advection
    contained in omega = Dp/Dt.
    """
    return -np.asarray(omega, dtype=float) / (np.asarray(rho_half, dtype=float) * G)
