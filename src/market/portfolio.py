"""Daily accounting for D staggered, independently compounded sleeves."""

import numpy as np
import pandas as pd

from experiments.policy import rolling_signatures


def stopping_days(prices, signals, models, cfg, delay):
    """First nonpositive predicted gain for each run and start. NaN denotes an open position."""
    d, w = cfg.n_exercise, cfg.history_steps
    logp = np.log(prices.to_numpy(dtype=float))
    ticks = signals.t.to_numpy()
    days = np.tile(np.where(signals.regime == "cash", 0.0, float(d)), (len(models), 1))
    # Signatures are local to a decision day. Drop all unobservable decisions
    # before finding the first stop, including on the last unfinished blocks.
    policy_rows = np.flatnonzero(signals.regime.eq("policy"))
    nodes = signals[["node_H", "node_mu"]].iloc[policy_rows]
    if nodes.isna().any().any():
        raise ValueError("Для решения регрессии нужен узел банка")
    for node, indices_in_policy in nodes.groupby(["node_H", "node_mu"]).indices.items():
        rows = policy_rows[indices_in_policy]
        starts = ticks[rows]
        indices = starts[:, None] + np.arange(-w, d + 1)
        paths = logp[np.minimum(indices, len(logp) - 1)] - logp[starts, None]
        features = rolling_signatures(paths / signals.sigma.to_numpy()[rows, None], cfg)
        available = starts[:, None] + np.arange(d) + delay < len(logp)
        for k, policies in enumerate(models.values()):
            policy = policies[node]
            if policy.stopped_at_zero:
                days[k, rows] = 0
                continue
            gain = np.einsum("mjd,jd->mj", features, policy.coefficients) + policy.intercepts
            stop = (gain <= 0.0) & available
            days[k, rows] = np.where(stop.any(axis=1), stop.argmax(axis=1), d)
    days[ticks[None, :] + delay + days >= len(logp)] = np.nan
    return days


def decisions(prices, signals, days, delay):
    """Record actual exits only. Positions open at the cutoff are marked separately."""
    frame = signals.copy()
    frame["tau_day"] = pd.array(days, dtype="Int64")
    frame["stopped_at_zero"] = (frame.regime == "policy") & (days == 0)
    frame["status"] = np.select(
        [np.isnan(days), days == 0], ["open_at_end", "no_entry"], default="completed"
    )
    frame["sale_date"] = pd.NaT
    sold = np.isfinite(days) & (days > 0)
    exits = frame.t.to_numpy()[sold] + delay + days[sold].astype(int)
    frame.loc[sold, "sale_date"] = prices.index[exits]
    return frame


def period_start(prices, signals, start, d, delay):
    """First close with D live schedules. Keep pre-start history for all estimates."""
    first = int(signals.t.iloc[0]) + d - 1 + delay
    if start is not None:
        first = max(first, int(prices.index.searchsorted(pd.Timestamp(start))))
    if first >= len(prices) - 1:
        raise ValueError(f"Нет доступных доходностей для периода {start}")
    return first


def _net_returns(held, returns, cost):
    position = held.astype(float)
    turnover = np.abs(np.diff(position, axis=-1, prepend=0.0))
    turnover[..., -1] += position[..., -1]
    return position * returns - turnover * cost


def daily_portfolio(prices, signals, days, runs, first, d, delay, cost):
    """Daily wealth from 100. Include initial cash, charge entry and final liquidation once."""
    execution = np.arange(first, len(prices) - 1)
    ticks = execution - delay - int(signals.t.iloc[0])
    age = (ticks[None, :] - np.arange(d)[:, None]) % d
    starts = ticks[None, :] - age
    if starts.min() < 0 or starts.max() >= len(signals) or days.shape != (len(runs), len(signals)):
        raise ValueError("Неполная история решений для выбранного периода")
    returns = np.diff(np.log(prices.to_numpy(dtype=float)[first:]))
    daily = pd.DataFrame(index=prices.index[first:])
    daily.index.name = "date"
    bh = _net_returns(np.ones_like(returns), returns, cost)
    daily["buy_hold"] = 100 * np.exp(np.r_[0.0, bh.cumsum()])
    for run, tau in zip(runs, days, strict=True):
        held = age < np.nan_to_num(tau, nan=d)[starts]
        net = _net_returns(held, returns, cost)
        # Compound each original 1/D stake independently. Averaging daily
        # returns instead would implicitly rebalance the portfolio.
        wealth = np.exp(net.cumsum(axis=1)).mean(axis=0)
        daily[f"model_{run}"] = 100 * np.r_[1.0, wealth]
    return daily


def metrics_from_moments(mean, std, d=21):
    """Same metric definitions for historical returns and paired bootstrap samples."""
    return {
        "mean_log_21d": d * mean,
        "cagr": np.expm1(252 * mean),
        "sharpe": np.divide(np.sqrt(252) * mean, std, out=np.full_like(mean, np.nan), where=std > 0),
    }


def portfolio_metrics(daily, d=21):
    """Three metrics in raw units. Annualization uses 252 close-to-close returns."""
    if len(daily) < 2 or not np.isfinite(daily).all().all() or (daily <= 0).any().any():
        raise ValueError("Нужны положительные стоимости портфеля минимум на две даты")
    r = np.diff(np.log(daily.to_numpy()), axis=0)
    mean = r.mean(axis=0)
    std = r.std(axis=0, ddof=1) if len(r) > 1 else np.full_like(mean, np.nan)
    return pd.DataFrame({"strategy": daily.columns, **metrics_from_moments(mean, std, d)}).set_index(
        "strategy"
    )
