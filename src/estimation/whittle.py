"""Profiled Whittle estimator for fractional Gaussian noise and its confidence set."""

from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.special import zeta

from estimation.hurst import H_MAX, H_MIN


# Allow room to interpolate around both ends of the model's parameter range.
_GRID = np.arange(8, 200) / 200
_STEP = 0.005


@lru_cache(maxsize=8)
def _kernel(window):
    """Spectral shape with variance profiled out, one column per trial H."""
    x = np.arange(1, window // 2 + 1) / window
    power = 1 + 2 * _GRID[:, None]
    shape = np.sin(np.pi * x) ** 2 * (zeta(power, x) + zeta(power, 1 - x))
    # Positive and negative frequencies form pairs except at Nyquist.
    weights = np.full(len(x), 2.0)
    if window % 2 == 0:
        weights[-1] = 1.0
    scale = np.exp(np.average(np.log(shape), axis=1, weights=weights))
    return np.ascontiguousarray((weights * scale[:, None] / shape).T)


def _minimum(cost):
    """Refine the grid minimum with three Newton steps on a local quartic."""
    k = cost.argmin(axis=1).clip(2, len(_GRID) - 3)
    a, b, c, d, e = cost[np.arange(len(k))[:, None], k[:, None] + np.arange(-2, 3)].T
    linear = (a - 8 * b + 8 * d - e) / 12
    quadratic = (-a + 16 * b - 30 * c + 16 * d - e) / 24
    cubic = (-a + 2 * b - 2 * d + e) / 12
    quartic = (a - 4 * b + 6 * c - 4 * d + e) / 24
    u = np.zeros(len(k))
    for _ in range(3):
        slope = linear + u * (2 * quadratic + u * (3 * cubic + 4 * quartic * u))
        curvature = 2 * quadratic + u * (6 * cubic + 12 * quartic * u)
        step = np.divide(slope, curvature, out=np.zeros_like(u), where=curvature > 0)
        u = np.clip(u - step, -1, 1)
    return np.clip(_GRID[k] + _STEP * u, H_MIN, H_MAX)


def whittle(returns, dates, window):
    """Use the last window on each path or the returns ending at each price index."""
    if dates is None:
        windows = returns[:, -window:]
        count = len(windows)
    else:
        windows = sliding_window_view(returns, window)
        indices = np.asarray(dates) - window
        count = len(indices)
        if np.any((indices < 0) | (indices >= len(windows))):
            raise ValueError("Недостаточно приращений для Whittle")
    if windows.shape[1] != window:
        raise ValueError("Недостаточно приращений для Whittle")
    result = np.empty(count)
    kernel = _kernel(window)
    for start in range(0, count, 1000):
        batch = slice(start, start + 1000)
        x = windows[batch if dates is None else indices[batch]]
        # Excluding the zero frequency removes any constant drift.
        power = np.abs(rfft(x, axis=1)[:, 1:]) ** 2
        if not np.isfinite(power).all() or np.any(np.ptp(x, axis=1) == 0):
            raise ValueError("Для Whittle нужны конечные непостоянные приращения")
        result[batch] = _minimum(power @ kernel)
    return result


def invert_whittle(observed, calibration):
    """Invert piecewise-linear acceptance bands, retaining gaps and grid-edge flags."""
    grid, bands = calibration
    values = np.asarray(observed, dtype=float)
    low = np.full(len(values), np.inf)
    high = np.full(len(values), -np.inf)
    parts = np.zeros(len(values), dtype=int)
    for i, (left, right) in enumerate(zip(bands[:-1], bands[1:], strict=True)):
        # Restrict the position u in [0,1] to lower(u) <= value <= upper(u).
        start = np.zeros(len(values))
        end = np.ones(len(values))
        for j, sign in enumerate((1, -1)):
            change = sign * (right[j] - left[j])
            gap = sign * (values - left[j])
            if change > 0:
                end = np.minimum(end, gap / change)
            elif change < 0:
                start = np.maximum(start, gap / change)
            else:
                start[gap < 0] = np.inf
        valid = start <= end
        width = grid[i + 1] - grid[i]
        lower = grid[i] + width * start[valid]
        upper = grid[i] + width * end[valid]
        parts[valid] += lower > high[valid] + 1e-12
        low[valid] = np.minimum(low[valid], lower)
        high[valid] = upper
    low[parts == 0] = high[parts == 0] = np.nan
    edge = (low <= grid[0] + 1e-12) | (high >= grid[-1] - 1e-12)
    status = np.select(
        [parts == 0, edge & (parts > 1), edge, parts > 1],
        ["empty", "edge+disconnected", "edge", "disconnected"],
        default="ok",
    )
    return low, high, status
