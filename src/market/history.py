"""Date-specific uncertainty and regime history for the daily strategy in 05."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from estimation.candidate4 import SignalSettings, estimate_endpoints
from estimation.hurst import H_MAX, H_MIN
from estimation.rs_bootstrap import fractional_noise, invert_rs, rs_calibration, whittle_calibration
from estimation.simulation import simulate_log_prices
from estimation.whittle import invert_whittle
from market.data import cache_path, load_prices
from market.diagnostics import PARAMETERS, read_decisions


N_PATHS = 200  # Original fixed-weight reports
REPEAT_PATHS = 1000


@dataclass
class SignalHistory:
    directory: Path
    settings: SignalSettings
    signals: pd.DataFrame
    intervals: pd.DataFrame
    h_intervals: pd.DataFrame | None = None


def interval_dates(dates):
    """Include both endpoints and leave no gap longer than 252 trading sessions."""
    count = min(len(dates), max(60, 1 + int(np.ceil((len(dates) - 1) / 252))))
    return dates[np.linspace(0, len(dates) - 1, num=count, dtype=int)]


def _fixed_intervals(anchors, logp, positions, settings, d):
    """Pointwise percentiles under the fitted local fBm model, with the older history fixed."""
    length = settings.local_history
    rows = []
    # The vendor simulator seeds NumPy's global generator. Do not affect other notebook cells.
    state = np.random.get_state()  # noqa: NPY002
    try:
        for t, point in zip(positions, anchors.itertuples(), strict=True):
            paths = simulate_log_prices(
                point.a,
                point.sigma,
                point.H,
                length,
                d,
                seed=int(t),
                n_paths=N_PATHS,
                log_s0=logp[t - length],
            )
            samples = estimate_endpoints(paths, settings, d, first_log_price=logp[0], t=t)
            row = {"decision_date": point.Index, "n_paths": N_PATHS, "seed": t}
            for name in PARAMETERS:
                row[name] = getattr(point, name)
                row[name + "_low"], row[name + "_high"] = np.quantile(samples[name], [0.025, 0.975])
            rows.append(row)
    finally:
        np.random.set_state(state)  # noqa: NPY002
    return pd.DataFrame(rows)


def _h_intervals(signals, settings, cache_dir):
    """The calibrated statistic uses all dates, independently of the repeat-simulation anchors."""
    seed = settings.h_bootstrap_seed
    if settings.h_estimator == "whittle":
        calibration = whittle_calibration(settings.h_window, cache_dir, seed=seed)
        low, high, status = invert_whittle(signals.H_raw.to_numpy(), calibration)
    else:
        calibration = rs_calibration(settings.h_window, cache_dir, seed=seed)
        low, high, status = zip(*(invert_rs(x, calibration) for x in signals.H_raw), strict=True)
    return signals[["H_raw"]].assign(H_raw_low=low, H_raw_high=high, H_status=status, seed=seed)


def parameter_intervals(anchors, prices, settings, d, *, cache_dir=None, h_intervals=None):
    """Separate model confidence sets for H from repeat estimates of a, sigma and mu."""
    logp = np.log(prices.to_numpy())
    positions = prices.index.get_indexer(anchors.index)
    length = settings.local_history
    if (positions < max(length, settings.drift_window + 1)).any():
        raise ValueError("Отсутствуют даты сигналов или история цен до них")
    if settings.h_regularization == "fixed" and settings.h_estimator == "rs":
        return _fixed_intervals(anchors, logp, positions, settings, d)

    seed = settings.h_bootstrap_seed
    if h_intervals is None:
        h_intervals = _h_intervals(anchors, settings, cache_dir)
    rows = []
    for t, point in zip(positions, anchors.itertuples(), strict=True):
        # Recover the daily scale before the H-dependent time conversion.
        daily_sd = point.sigma / d**point.H
        rng = np.random.default_rng([seed, int(t), 2])
        noise = fractional_noise(np.clip(point.H_raw, H_MIN, H_MAX), length, REPEAT_PATHS, rng)
        increments = point.a / d + daily_sd * noise
        paths = logp[t - length] + np.c_[np.zeros(REPEAT_PATHS), increments.cumsum(axis=1)]
        samples = estimate_endpoints(paths, settings, d, first_log_price=logp[0], t=t, h_se=getattr(point, "H_se", None))
        row = dict(
            decision_date=point.Index,
            n_paths=REPEAT_PATHS,
            t=t,
            H=point.H,
            **h_intervals.loc[point.Index].to_dict(),
        )
        for name in ("a", "sigma", "mu"):
            row[name] = getattr(point, name)
            row[name + "_low"], row[name + "_high"] = np.quantile(samples[name], [0.025, 0.975])
        rows.append(row)
    return pd.DataFrame(rows)


def _check_intervals(intervals, anchors, settings):
    model_ci = settings.h_regularization == "adaptive" or settings.h_estimator == "whittle"
    keys = ("a", "sigma", "mu") if model_ci else PARAMETERS
    low = intervals[[name + "_low" for name in keys]].to_numpy()
    high = intervals[[name + "_high" for name in keys]].to_numpy()
    if (
        not pd.DatetimeIndex(intervals.decision_date).equals(anchors.index)
        or not intervals.n_paths.eq(REPEAT_PATHS if model_ci else N_PATHS).all()
        or not (np.isfinite(low) & np.isfinite(high) & (low <= high)).all()
        or not np.allclose(intervals[list(PARAMETERS)], anchors[list(PARAMETERS)])
    ):
        raise ValueError("Интервалы не соответствуют текущим сигналам. Задайте PREPARE_INTERVALS = True.")
    if model_ci:
        _check_h_intervals(intervals, anchors, settings)


def _check_h_intervals(intervals, anchors, settings):
    if not pd.DatetimeIndex(intervals.decision_date).equals(anchors.index):
        raise ValueError("Даты интервалов H не совпадают с сигналами")
    empty = intervals.H_status.eq("empty")
    valid = intervals.H_raw_low.between(H_MIN, H_MAX) & intervals.H_raw_high.between(H_MIN, H_MAX)
    if (
        not np.allclose(intervals.H_raw, anchors.H_raw)
        or not intervals.seed.eq(settings.h_bootstrap_seed).all()
        or not intervals.H_status.isin(["empty", "ok", "edge", "disconnected", "edge+disconnected"]).all()
        or not (valid & (intervals.H_raw_low <= intervals.H_raw_high))[~empty].all()
        or not intervals.loc[empty, ["H_raw_low", "H_raw_high"]].isna().all().all()
    ):
        raise ValueError("Проверьте сохранённые интервалы H. Задайте PREPARE_INTERVALS = True.")


def signal_history(report, *, start=None, end=None, prepare=False, prices=None):
    """Open cached intervals or explicitly prepare them without running the strategy."""
    meta = json.loads((report.directory / "config.json").read_text())
    config = meta["config"]
    settings = SignalSettings(**config["signals"])
    signals, _ = read_decisions(report, config)
    signals = signals.loc[start:end]
    if signals.empty:
        raise ValueError("В выбранном интервале нет сигналов. Проверьте ANALYSIS_START и ANALYSIS_END.")
    dates = signals.index
    folder = report.directory / "diagnostics" / "signals" / f"{dates[0]:%Y-%m-%d}_{dates[-1]:%Y-%m-%d}"
    path = folder / "parameter_intervals.csv"
    anchors = signals.loc[interval_dates(dates)]
    h_path = folder / "h_intervals.csv"
    daily_h = settings.h_estimator == "whittle"
    h_intervals = None
    if prepare:
        if prices is None:
            prices = load_prices(cache_path(config["ticker"])).loc[: meta["last_close"]]
        if hashlib.sha256(prices.rename("close").to_csv().encode()).hexdigest() != meta["prices_hash"]:
            raise ValueError("Котировки для интервалов не совпадают с версией цен бэктеста")
        cache = report.directory.parents[1] / f"{settings.h_estimator}_bootstrap"
        if daily_h:
            h_intervals = _h_intervals(signals, settings, cache)
        intervals = parameter_intervals(
            anchors, prices, settings, config["D"], cache_dir=cache, h_intervals=h_intervals
        )
        _check_intervals(intervals, anchors, settings)
        folder.mkdir(parents=True, exist_ok=True)
        intervals.to_csv(path, index=False)
        if daily_h:
            h_intervals = h_intervals.rename_axis("decision_date").reset_index()
            h_intervals.to_csv(h_path, index=False)
    else:
        if not path.exists() or (daily_h and not h_path.exists()):
            raise FileNotFoundError(
                "Нет интервалов для этих дат. В разделе 7 один раз задайте PREPARE_INTERVALS = True. "
                "Повторять бэктест не нужно."
            )
        intervals = pd.read_csv(path, parse_dates=["decision_date"], float_precision="round_trip")
        _check_intervals(intervals, anchors, settings)
        if daily_h:
            h_intervals = pd.read_csv(h_path, parse_dates=["decision_date"], float_precision="round_trip")
    if daily_h:
        _check_h_intervals(h_intervals, signals, settings)
    elif settings.h_regularization == "adaptive":
        h_intervals = intervals
    return SignalHistory(folder, settings, signals.rename_axis("decision_date").reset_index(), intervals, h_intervals)
