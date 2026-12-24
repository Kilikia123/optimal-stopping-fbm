"""Corrected R/S and shared fGn bootstrap for R/S and Whittle."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import toeplitz

from estimation.hurst import H_MAX, H_MIN, _block_sizes, expected_rs
from estimation.whittle import whittle
from infrastructure.identity import digest
from infrastructure.storage import atomic_npz


def corrected_rs(returns, dates, window):
    """Share the R/S fit across historical dates or a batch of simulated endpoints."""
    sizes = _block_sizes(window, 8, None, 20)
    levels = []
    for size in sizes:
        if dates is None:
            # One trailing window per path. Discard its incomplete last block.
            count = window // size
            blocks = returns[:, -window:][:, : count * size].reshape(-1, size)
        else:
            # Overlapping historical windows reuse the same block statistics.
            blocks = sliding_window_view(returns, size)
        partial = (blocks - blocks.mean(axis=1, keepdims=True)).cumsum(axis=1)
        span = partial.max(axis=1) - np.minimum(0.0, partial.min(axis=1))
        std = blocks.std(axis=1)
        rs = np.divide(span, std, out=np.full_like(std, np.nan), where=std > 0)
        if dates is None:
            selected = rs.reshape(len(returns), count)
        else:
            idx = dates[:, None] - window + np.arange(window // size) * size
            selected = rs[idx]
        levels.append(np.log(np.nanmean(selected, axis=1)) - np.log(expected_rs(size)))
    centered = np.log(sizes) - np.log(sizes).mean()
    return 0.5 + (centered @ levels) / (centered @ centered)


def fractional_noise(h, window, count, rng):
    """Unit-variance fGn. Fall back to the exact covariance if embedding fails."""
    powers = np.arange(window + 1, dtype=float) ** (2 * h)
    covariance = np.r_[1.0, np.diff(powers, n=2) / 2]
    embedding = np.r_[covariance, 0.0, covariance[:0:-1]]
    spectrum = np.fft.rfft(embedding).real
    if spectrum.min() < -1e-10:
        factor = np.linalg.cholesky(toeplitz(covariance))
        return rng.standard_normal((count, window)) @ factor.T
    white = rng.standard_normal((count, 2 * window))
    transformed = np.fft.rfft(white) * np.sqrt(spectrum.clip(min=0))
    return np.fft.irfft(transformed)[:, :window].copy()


def estimate_h(returns, dates, window, method):
    if method == "whittle":
        return whittle(returns, dates, window)
    if method == "rs":
        return corrected_rs(returns, dates, window)
    raise ValueError("Неизвестный метод оценки H")


def _draws(h, window, count, seed, method):
    """Apply the same estimator to simulated returns as to historical windows."""
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, count, 1000):
        noise = fractional_noise(h, window, min(1000, count - start), rng)
        estimates.append(estimate_h(noise, None, window, method))
    return np.concatenate(estimates)


def rs_draws(h, window, count, seed):
    return _draws(h, window, count, seed, "rs")


def whittle_draws(h, window, count, seed):
    return _draws(h, window, count, seed, "whittle")


def _date_error(task):
    t, h, window, count, seed, method = task
    draw = whittle_draws if method == "whittle" else rs_draws
    values = draw(h, window, count, [seed, int(t)])
    return np.clip(values, H_MIN, H_MAX).std(ddof=1)


def _saved_errors(path, dates, fitted):
    """A date index fixes the random stream, and the fitted H fixes the noise law."""
    if path is None or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["t"], dates) or not np.array_equal(data["h"], fitted):
            return None
        errors = data["se"]
    if errors.shape != dates.shape or not np.isfinite(errors).all() or (errors < 0).any():
        return None
    return errors


def standard_errors(dates, raw, settings, *, cache_dir=None, progress=None, workers=None):
    """Checkpoint by signal index and fitted H. Changes in k reuse all simulations."""
    dates = np.asarray(dates)
    fitted = np.clip(raw, H_MIN, H_MAX)
    if dates.shape != fitted.shape or not np.isfinite(raw).all():
        raise ValueError("Для бутстрепа нужна конечная оценка H")
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("Число процессов должно быть положительным целым")
    params = (settings.h_window, settings.h_bootstrap_paths, settings.h_bootstrap_seed)
    version = digest([f"{settings.h_estimator}-se-v1", *params, H_MIN, H_MAX, np.__version__])[:20]
    folder = Path(cache_dir) / version if cache_dir is not None else None
    errors = np.empty(len(dates))
    pending = []
    for i in range(0, len(dates), 64):
        part = slice(i, i + 64)
        path = folder / f"{dates[i]}.npz" if folder else None
        saved = _saved_errors(path, dates[part], fitted[part])
        if saved is None:
            pending.append((part, path))
        else:
            errors[part] = saved
    done = len(dates) - sum(len(dates[part]) for part, _ in pending)
    if progress:
        progress(done, len(dates))
    if workers is None:
        workers = min(8, max(1, (os.cpu_count() or 2) - 1)) if len(dates) - done >= 64 else 1
    pool = ProcessPoolExecutor(max_workers=workers) if pending and workers > 1 else None
    try:
        compute = pool.map if pool else map
        for part, path in pending:
            tasks = [(t, h, *params, settings.h_estimator) for t, h in zip(dates[part], fitted[part], strict=True)]
            errors[part] = list(compute(_date_error, tasks))
            if not np.isfinite(errors[part]).all():
                raise ValueError("Не удалось оценить стандартную ошибку H")
            if path:
                atomic_npz(path, dict(t=dates[part], h=fitted[part], se=errors[part]))
            done += len(tasks)
            if progress:
                progress(done, len(dates))
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    return errors


def rs_calibration(window, cache_dir=None, *, paths=5000, seed=421):
    return _calibration(window, cache_dir, paths, seed, "rs", rs_draws)


def whittle_calibration(window, cache_dir=None, *, paths=10_000, seed=421):
    return _calibration(window, cache_dir, paths, seed, "whittle", whittle_draws)


def _calibration(window, cache_dir, paths, seed, method, draw):
    """Central 95% acceptance bands for the statistic before regularization."""
    grid = np.arange(round(H_MIN * 100), round(H_MAX * 100) + 1) / 100
    version = digest([f"{method}-quantiles-v1", window, paths, seed, grid.tolist(), np.__version__])[:20]
    path = Path(cache_dir) / f"quantiles_{version}.npz" if cache_dir is not None else None
    if path and path.exists():
        with np.load(path, allow_pickle=False) as data:
            bands = data["bands"]
    else:
        bands = np.empty((len(grid), 2))
        for i, h in enumerate(grid):
            draws = draw(h, window, paths, [seed, i, 1])
            bands[i] = np.quantile(draws, (0.025, 0.975))
        if path:
            atomic_npz(path, dict(bands=bands))
    if bands.shape != (len(grid), 2) or not np.isfinite(bands).all() or np.any(bands[:, 0] > bands[:, 1]):
        raise ValueError("Повреждена таблица квантилей H")
    return grid, bands


def invert_rs(observed, calibration):
    """Envelope of grid points accepting the observation, with explicit limitations."""
    grid, bands = calibration
    accepted = np.flatnonzero((bands[:, 0] <= observed) & (observed <= bands[:, 1]))
    if not len(accepted):
        return np.nan, np.nan, "empty"
    flags = []
    if accepted[0] == 0 or accepted[-1] == len(grid) - 1:
        flags.append("edge")
    if np.any(np.diff(accepted) > 1):
        flags.append("disconnected")
    return grid[accepted[0]], grid[accepted[-1]], "+".join(flags) or "ok"
