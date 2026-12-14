"""Histograms of w per HEALPix zoom on fixed fine bins, and PDFs from them.

Stored bins: symmetric and logarithmic in |w| (1 % wide) so one set covers
km-scale updrafts (m s-1) and the large-scale mean (mm s-1) alike. Values
beyond W_MAX are put into the outermost bins. For plotting the counts are
redistributed into coarser linear bins (``binned``), assuming a uniform
distribution within each fine bin.
"""
import numpy as np

W_MIN, W_MAX, N_LOG = 1e-5, 100, 1400  # m s-1
_pos = np.logspace(np.log10(W_MIN), np.log10(W_MAX), N_LOG + 1)
W_EDGES = np.concatenate([-_pos[::-1], _pos])
N_FINE = W_EDGES.size - 1


def zoom_counts(fields, masks, n_zooms, weights=None):
    """Counts (zoom, bin) of the finite values of ``fields[z][masks[z]]``.

    ``fields``: {zoom: field}, e.g. from ``coarsen_all``; zooms that are not
    in ``fields`` are NaN, zooms >= n_zooms are skipped. ``weights``: {zoom:
    field} of weights per cell (e.g. a DCS cover fraction) instead of 1.
    """
    counts = np.full((n_zooms, N_FINE), np.nan)
    for z, x in fields.items():
        if z >= n_zooms:
            continue
        x = x[masks[z]]
        ok = np.isfinite(x)
        wt = None if weights is None else weights[z][masks[z]][ok]
        counts[z] = np.histogram(np.clip(x[ok], -W_MAX, W_MAX), W_EDGES, weights=wt)[0]
    return counts


def cdf_at_edges(c):
    """Cumulative fraction at the stored bin edges."""
    return np.concatenate([[0], np.cumsum(c)]) / c.sum()


def quantile(c, q):
    """Quantile q of w from stored counts."""
    return np.interp(q, cdf_at_edges(c), W_EDGES)


def binned_counts(c, edges):
    """Counts per bin of ``edges`` (uniform within each stored bin)."""
    return np.diff(np.interp(edges, W_EDGES, np.concatenate([[0], np.cumsum(c)])))


def binned(c, edges):
    """Bin centres and fraction of all samples per bin of ``edges`` (NaN if empty)."""
    frac = np.diff(np.interp(edges, W_EDGES, cdf_at_edges(c)))
    frac[frac <= 0] = np.nan
    return 0.5 * (edges[1:] + edges[:-1]), frac


def plot_edges(counts, q_lo, q_hi, n_bins):
    """``n_bins + 1`` linear edges from the smallest q_lo to the largest q_hi
    quantile of several count arrays."""
    lo = min(quantile(c, q_lo) for c in counts)
    hi = max(quantile(c, q_hi) for c in counts)
    return np.linspace(lo, hi, n_bins + 1)


def tail_limits(c, n_tail):
    """w beyond which ``n_tail`` samples lie on each side (lower, upper)."""
    q = n_tail / c.sum()
    return quantile(c, q), quantile(c, 1 - q)


def binned_cut(c, edges, n_tail):
    """``binned``, NaN in the bins whose centre lies beyond ``tail_limits``."""
    x, frac = binned(c, edges)
    lo, hi = tail_limits(c, n_tail)
    frac[(x < lo) | (x > hi)] = np.nan
    return x, frac


def tail_edges(counts, n_tail, n_bins):
    """Linear edges spanning the ``tail_limits`` of several count arrays, with
    one bin centred on w = 0 (edges at +-dw/2, +-3dw/2, ...). The width is that
    of ``n_bins`` bins over the span; the half bins at the ends are rounded
    outwards, so there are n_bins or n_bins + 1 bins."""
    lims = np.array([tail_limits(c, n_tail) for c in counts])
    lo, hi = lims[:, 0].min(), lims[:, 1].max()
    dw = (hi - lo) / n_bins
    k = np.arange(np.floor(lo / dw - 0.5), np.ceil(hi / dw - 0.5) + 1)
    return (k + 0.5) * dw
