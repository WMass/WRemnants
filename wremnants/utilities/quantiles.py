"""Fine-histogram conditional CDFs for the CS angle quantile axes."""

import numpy as np


def marginal_cdf(weights, *, monotone=False):
    """CDF on the upper edges of axis 0. Empty slices return zero."""
    cumulative = np.cumsum(weights, axis=0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cumulative /= cumulative[-1:]
    cumulative = np.clip(np.nan_to_num(cumulative, nan=0.0), 0.0, 1.0)
    if monotone:
        from scipy.optimize import isotonic_regression

        if weights.ndim != 1 or weights.sum() <= 0:
            raise ValueError("A monotone CDF needs a positive 1D total weight")
        if np.any(np.diff(cumulative) < 0):
            cumulative = isotonic_regression(cumulative).x
        cumulative[-1] = 1.0
    return cumulative


def conditional_weights(weights, marginal, n, *, interpolate=False):
    """Sum the first angle distribution in each quantile of the second.

    Axes are first angle, second angle, and optional conditioning dimensions.
    With an interpolated marginal, split fine bins crossing a quantile boundary
    by the fraction of their probability interval lying inside each slab.
    """
    if interpolate:
        lower = np.concatenate([np.zeros_like(marginal[:1]), marginal[:-1]], axis=0)
        width = marginal - lower
    for index in range(n):
        lo, hi = index / n, (index + 1) / n
        mask = (marginal >= lo) & ((marginal < hi) if hi < 1 else True)
        if interpolate:
            overlap = np.maximum(0.0, np.minimum(marginal, hi) - np.maximum(lower, lo))
            fraction = np.divide(
                overlap, width, out=mask.astype(float), where=width > 0
            )
            projected = np.sum(weights * fraction[None, ...], axis=1)
        else:
            projected = np.sum(np.where(mask[None, ...], weights, 0.0), axis=1)
        yield mask, projected
