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


def zoom_counts(fields, masks, n_zooms):
    """Counts (zoom, bin) of the finite values of ``fields[z][masks[z]]``.

    ``fields``: {zoom: field}, e.g. from ``coarsen_all``; zooms that are not
    in ``fields`` are NaN.
    """
    counts = np.full((n_zooms, N_FINE), np.nan)
    for z, x in fields.items():
        x = x[masks[z]]
        counts[z] = np.histogram(np.clip(x[np.isfinite(x)], -W_MAX, W_MAX), W_EDGES)[0]
    return counts


def cdf_at_edges(c):
    """Cumulative fraction at the stored bin edges."""
    return np.concatenate([[0], np.cumsum(c)]) / c.sum()


def quantile(c, q):
    """Quantile q of w from stored counts."""
    return np.interp(q, cdf_at_edges(c), W_EDGES)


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
