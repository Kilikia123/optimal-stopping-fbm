"""Historical sale-day and reward sensitivity; no hindsight policy selection."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from visualization.hurst_sensitivity import COLORS, LABELS, REGIMES


def plot_execution_chronology(blocks):
    dates = pd.to_datetime(blocks.decision_date)
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True, layout="constrained")
    axes[0].fill_between(dates, blocks.tau_min, blocks.tau_max, alpha=.25,
                         label="Диапазон дней продажи внутри интервала H")
    axes[0].scatter(dates, blocks.tau_baseline, s=5, color="black", label="Исходная продажа")
    weak = blocks.touches_weak_boundaries.to_numpy(bool)
    axes[0].scatter(dates[weak], np.full(weak.sum(), -1), marker="|", color="#c94c4c",
                    label="Затронуты слабые границы")
    axes[0].set(ylabel="Торговый день продажи", title="Меняет ли неопределённость H фактическую продажу?")
    axes[1].fill_between(dates, blocks.delta_min, blocks.delta_max, alpha=.3,
                         label="Диапазон отличий лог-награды от исходного результата")
    axes[1].axhline(0, color="black", lw=.8)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(xlabel="Начало блока", ylabel="Разность лог-наград, п.п.",
                title="Чувствительность результата; это не измеренная потеря из-за ошибки H")
    for ax in axes:
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=.15)
    return fig


def plot_execution_block(blocks, grid, date):
    selected = blocks[blocks.decision_date == pd.Timestamp(date)]
    if len(selected) != 1:
        raise ValueError("Выберите decision_date из таблицы blocks")
    row = selected.iloc[0]
    part = grid[grid.decision_idx == row.decision_idx].sort_values("H")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [1, 2, 2]})
    for regime, label, color in zip(REGIMES, LABELS, COLORS):
        mask = part.regime.eq(regime)
        subset = part[mask]
        axes[0].scatter(subset.H, np.zeros(len(subset)), color=color, marker="s", label=label)
        axes[1].scatter(subset.H, subset.tau_day, color=color, s=14)
        axes[2].scatter(subset.H, subset.reward, color=color, s=14)
    weak = part[part.weak_boundary]
    axes[0].scatter(weak.H, np.full(len(weak), .25), marker="x", color="#c94c4c",
                    label="Слабые границы")
    for ax in axes:
        ax.axvspan(row.H_low, row.H_high, color="#2869ac", alpha=.07)
        ax.axvline(row.H, color="#2869ac", lw=1.5)
        ax.grid(alpha=.15)
    axes[0].set(yticks=[], ylabel="Режим", title=f"Блок {row.decision_date.date()} — {row.end_date.date()}; синяя линия — исходный H")
    axes[0].legend(fontsize=8, loc="upper left", ncol=2)
    axes[1].axhline(row.tau_baseline, color="black", ls="--", lw=.8)
    axes[1].set(ylabel="День продажи")
    axes[2].axhline(row.reward_baseline, color="black", ls="--", lw=.8, label="Исходная награда")
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set(xlabel="Проверяемое значение H", ylabel="Лог-награда за блок")
    axes[2].legend(fontsize=8)
    return fig
