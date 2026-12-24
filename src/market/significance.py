"""Paired stationary bootstrap for the three notebook 05 performance differences."""

import numpy as np
import pandas as pd

from market.portfolio import metrics_from_moments
from market.statistics import stationary_bootstrap_sums


PRIMARY_BLOCK = 63
BLOCKS = (PRIMARY_BLOCK, 21, 126, 252, 504)
N_BOOT = 10_000
SEED = 42


def holm(p_values):
    """Adjust two-sided p-values within one family, retaining undefined entries."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def paired_draws(daily, mean_block, n_boot, seed):
    """Draw dates jointly across all runs and the benchmark. Average metrics after scoring."""
    models = daily.columns.drop("buy_hold")
    r = np.diff(np.log(daily[["buy_hold", *models]].to_numpy()), axis=0)
    n, width = r.shape
    if n < 2 or not len(models) or not np.isfinite(r).all():
        raise ValueError("Для сравнения нужны парные доходности модели и Buy & Hold")
    totals = stationary_bootstrap_sums(np.c_[r, r * r], n_boot, mean_block, np.random.default_rng(seed))
    mean = totals[:, :width] / n
    variance = (totals[:, width:] - n * mean**2) / (n - 1)
    scores = metrics_from_moments(mean, np.sqrt(np.maximum(variance, 0)))
    return {name: values[:, 1:].mean(axis=1) - values[:, 0] for name, values in scores.items()}


def _test(delta, samples):
    """Invert the centered two-sided test to form a marginal 95% interval."""
    if not np.isfinite(delta) or not np.isfinite(samples).all():
        return np.nan, np.nan, np.nan
    error = np.abs(samples - delta)
    radius = np.quantile(error, 0.95)
    p = (1 + np.count_nonzero(error >= abs(delta))) / (len(samples) + 1)
    return delta - radius, delta + radius, p


def metric_significance(report, *, plots_only=False):
    """Save all sensitivity checks, or restore them without any new draws."""
    path = report.directory / "significance.csv"
    expected = pd.MultiIndex.from_product(
        [BLOCKS, report.daily.keys(), report.difference.columns], names=["mean_block", "period", "metric"]
    )
    if plots_only:
        if not path.exists():
            raise FileNotFoundError(
                "Нет significance.csv. Один раз вызовите metric_significance(report) в разделе 5."
            )
        table = pd.read_csv(path, index_col=expected.names, float_precision="round_trip")
        if (
            not table.index.equals(expected)
            or not table.n_boot.eq(N_BOOT).all()
            or not table.seed.eq(SEED).all()
            or not np.allclose(
                table.delta, np.tile(report.difference.to_numpy().ravel(), len(BLOCKS)), equal_nan=True
            )
        ):
            raise ValueError("Сохранённые тесты не соответствуют отчёту или настройкам бутстрэпа")
        return table

    rows = []
    for block in BLOCKS:
        for period, panel in report.daily.items():
            draws = paired_draws(panel, block, N_BOOT, SEED)
            for name in report.difference.columns:
                delta = report.difference.loc[period, name]
                low, high, p = _test(delta, draws[name])
                rows.append(
                    {
                        "model": report.comparison.loc[(period, "model"), name],
                        "buy_hold": report.comparison.loc[(period, "buy_hold"), name],
                        "delta": delta,
                        "low": low,
                        "high": high,
                        "p_value": p,
                    }
                )
    table = pd.DataFrame(rows, index=expected)
    # Each block length repeats the same comparisons as a sensitivity check.
    table["p_holm"] = table.groupby(level="mean_block").p_value.transform(holm)
    table["significant"] = table.p_holm < 0.05
    table["n_boot"] = N_BOOT
    table["seed"] = SEED
    table.to_csv(path)
    return table
