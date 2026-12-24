"""Causal daily inputs to the directional drift strategy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from estimation.hurst import H_MAX, H_MIN
from estimation.rs_bootstrap import estimate_h, standard_errors


@dataclass(frozen=True)
class SignalSettings:
    h_window: int = 504
    h_weight: float = 0.4
    vol_window: int = 252
    drift_window: int = 204
    trend_window: int = 126
    trend_power: float = 4
    h_regularization: str = "fixed"
    h_regularization_k: float = 1.0
    h_bootstrap_paths: int = 1000
    h_bootstrap_seed: int = 421
    h_estimator: str = "rs"

    def __post_init__(self):
        if self.h_estimator not in ("rs", "whittle"):
            raise ValueError("Для оценки H выберите rs или whittle")
        if self.h_regularization not in ("fixed", "adaptive"):
            raise ValueError("Для H выберите fixed или adaptive")
        if (
            not np.isfinite(self.h_regularization_k)
            or self.h_regularization_k <= 0
            or type(self.h_bootstrap_paths) is not int
            or self.h_bootstrap_paths < 2
            or type(self.h_bootstrap_seed) is not int
            or self.h_bootstrap_seed < 0
        ):
            raise ValueError("Для H нужны k > 0, минимум две траектории и целый seed ≥ 0")
        if (
            any(type(w) is not int for w in (self.h_window, self.vol_window, self.drift_window, self.trend_window))
            or min(self.vol_window, self.drift_window, self.trend_window) < 2
            or self.h_window < 32
            or not 0 <= self.h_weight <= 1
            or not np.isfinite(self.trend_power)
            or self.trend_power <= 0
        ):
            raise ValueError("Недопустимые параметры окон, веса H или степени тренда")

    @property
    def local_history(self):
        return max(self.h_window, self.vol_window, self.drift_window + self.trend_window - 2)

    @property
    def warmup(self):
        return max(1008, self.local_history)


def regularize_h(h_raw, settings, h_se=None):
    """Keep more of the observed departure from 0.5 when the estimator is precise."""
    deviation = np.clip(h_raw, H_MIN, H_MAX) - 0.5
    if settings.h_regularization == "fixed":
        return 0.5 + settings.h_weight * deviation, np.full_like(deviation, settings.h_weight)
    if h_se is None or not np.isfinite(h_se).all() or np.any(np.asarray(h_se) < 0):
        raise ValueError("Для adaptive нужна конечная неотрицательная стандартная ошибка H")
    signal = np.square(deviation)
    total = signal + settings.h_regularization_k * np.square(h_se)
    strength = np.divide(signal, total, out=np.zeros_like(total), where=total > 0)
    return 0.5 + strength * deviation, strength


def _combine_estimates(settings, d, h_raw, vol, local, old, p, h_se):
    h, strength = regularize_h(h_raw, settings, h_se)
    sigma = vol * d**h
    if not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Не удалось оценить H или положительную волатильность")
    weight = np.maximum((2 * p - 1) * np.sign(local), 0.0) ** settings.trend_power
    a = old + weight * (local - old)
    return h, strength, sigma, weight, a, a / sigma


def estimate_endpoints(paths, settings, d, *, first_log_price, t, h_se=None):
    """Re-estimate the signal at index t, keeping the prefix before each simulated tail."""
    w, trend = settings.drift_window, settings.trend_window
    if paths.ndim != 2 or paths.shape[1] <= settings.local_history or t <= w:
        raise ValueError("Недостаточно приращений для повторной оценки параметров")
    returns = np.diff(paths, axis=1)
    h_raw = estimate_h(returns, None, settings.h_window, settings.h_estimator)
    vol = returns[:, -settings.vol_window :].std(axis=1, ddof=1)
    local = d * (paths[:, -1] - paths[:, -w - 1]) / w
    old = d * (paths[:, -w - 1] - first_log_price) / (t - w)
    prices = np.exp(paths[:, -(trend + w - 1) :])
    sma = sliding_window_view(prices, w, axis=1).mean(axis=-1)
    p = (prices[:, -trend:] > sma).mean(axis=1)
    h, _, sigma, _, a, mu = _combine_estimates(settings, d, h_raw, vol, local, old, p, h_se)
    return pd.DataFrame({"H": h, "a": a, "sigma": sigma, "mu": mu})


def estimate_signals(prices, settings, bank, boundaries, delay=1, *, cache_dir=None, progress=None, workers=None):
    """Return one row per possible block start with at least one observable payoff."""
    if (
        not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError("Нужны положительные цены в строгом порядке дат")
    if type(delay) is not int or delay < 1:
        raise ValueError("Задержка исполнения должна быть целым числом от 1")
    d = bank.D
    if d != 21 or not bank.cfg.signature_window or bank.cfg.n_fine != d:
        raise ValueError("Для кандидата №4 нужен банк 03 с 21 дневным шагом и скользящим окном")
    start = max(settings.warmup, bank.cfg.signature_window)
    t = np.arange(start, len(prices) - delay - 1)
    if len(t) < d:
        raise ValueError("Недостаточно данных для прогрева и формирования портфеля")
    logp = np.log(prices.to_numpy(dtype=float))
    r = np.diff(logp)
    h_raw = estimate_h(r, t, settings.h_window, settings.h_estimator)
    h_se = None
    if settings.h_regularization == "adaptive":
        h_se = standard_errors(t, h_raw, settings, cache_dir=cache_dir, progress=progress, workers=workers)
    vol = pd.Series(r).rolling(settings.vol_window).std(ddof=1).to_numpy()[t - 1]
    w = settings.drift_window
    local = d * (logp[t] - logp[t - w]) / w
    old = d * (logp[t - w] - logp[0]) / (t - w)
    above = prices > prices.rolling(w).mean()
    p = above.rolling(settings.trend_window).mean().to_numpy()[t]
    h, strength, sigma, weight, a, mu = _combine_estimates(settings, d, h_raw, vol, local, old, p, h_se)
    if h.min() < boundaries.H[0] or h.max() > boundaries.H[-1]:
        raise ValueError("Оценка H вне области таблицы границ")
    low, high = boundaries.mu1_at(h), boundaries.mu2_at(h)
    regime = np.where(mu <= low, "cash", np.where(mu >= high, "hold", "policy"))
    signals = pd.DataFrame(
        dict(
            t=t,
            signal_date=prices.index[t],
            execution_date=prices.index[t + delay],
            H_raw=h_raw,
            H_se=h_se if h_se is not None else np.nan,
            H_lambda=strength,
            H=h,
            sigma=sigma,
            local=local,
            old=old,
            p=p,
            weight=weight,
            a=a,
            mu=mu,
            mu1=low,
            mu2=high,
            regime=regime,
            node_H=np.nan,
            node_mu=np.nan,
        )
    )
    middle = regime == "policy"
    if middle.any():
        signals.loc[middle, ["node_H", "node_mu"]] = [
            bank.policy_node(hh, m) for hh, m in zip(h[middle], mu[middle], strict=True)
        ]
    return signals
