"""Chronology and block-level plots for finite-grid H sensitivity."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

REGIMES = ("cash", "policy", "hold")
LABELS = ("Не входить", "Оптимальная остановка", "Держать до конца")
COLORS = ("#9098a4", "#e9a23b", "#258c77")


def plot_chronology(blocks, grid):
    dates = pd.to_datetime(blocks.decision_date)
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), layout="constrained")
    ax = axes[0]
    ax.fill_between(dates, blocks.H_low, blocks.H_high, alpha=.22, label="95% интервал H (модельный бутстреп)")
    ax.plot(dates, blocks.H, lw=.9, label="Исходная оценка H")
    ax.axhline(.5, color="black", ls="--", lw=1, label="H = 0,5")
    changed = blocks.changes_on_grid.to_numpy(bool)
    ax.scatter(dates[changed], blocks.H.to_numpy()[changed], s=7, color="#c94c4c", label="На сетке обнаружена смена режима", zorder=3)
    ax.set(ylabel="H", title="Неопределённость H и чувствительность выбранного режима")
    ax.legend(fontsize=8, loc="upper left")
    # Each column contains exactly the uniform grid; reference points are excluded.
    columns = []
    for idx in blocks.decision_idx:
        part = grid[(grid.decision_idx == idx) & grid.is_uniform].sort_values("H")
        codes = pd.Categorical(part.regime, categories=REGIMES).codes
        if len(codes) == 1:  # degenerate bootstrap interval
            codes = np.repeat(codes, 101)
        columns.append(codes)
    matrix = np.column_stack(columns)
    cmap = ListedColormap(COLORS)
    axes[1].imshow(matrix, origin="lower", aspect="auto", cmap=cmap,
                   norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3),
                   extent=(-.5, len(blocks)-.5, 0, 100), interpolation="nearest")
    ticks = np.unique(np.linspace(0, len(blocks)-1, min(12, len(blocks))).astype(int))
    axes[1].set(xticks=ticks, xticklabels=dates.iloc[ticks].dt.strftime("%Y-%m").tolist(),
                xlabel="Начало 21-дневного блока", ylabel="Положение H внутри интервала, %",
                title="Как меняется режим от нижней (0%) до верхней (100%) границы интервала")
    axes[1].legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, LABELS)],
                   loc="upper left", fontsize=8)
    return fig


def plot_block(blocks, grid, boundaries, date):
    selected = blocks[blocks.decision_date == pd.Timestamp(date)]
    if len(selected) != 1:
        raise ValueError("Выберите decision_date из таблицы blocks")
    row = selected.iloc[0]
    part = grid[grid.decision_idx == row.decision_idx].sort_values("H")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [3, 1]})
    h = part.H.to_numpy()
    axes[0].plot(h, part.mu, color="black", label="μ при изменении H")
    axes[0].plot(h, boundaries.mu1_at(h), color=COLORS[0], label="Граница «не входить»")
    axes[0].plot(h, boundaries.mu2_at(h), color=COLORS[2], label="Граница «держать»")
    weak = part.weak_boundary.to_numpy(bool)
    axes[0].scatter(h[weak], part.mu.to_numpy()[weak], marker="x", color="#c94c4c",
                    label="Интерполированная / неподтверждённая граница", zorder=4)
    for r, label, color in zip(REGIMES, LABELS, COLORS):
        mask = part.regime.eq(r)
        axes[1].scatter(part.loc[mask, "H"], np.zeros(mask.sum()), marker="s", color=color,
                        s=50, label=label)
    for ax in axes:
        ax.axvspan(row.H_low, row.H_high, alpha=.08, color="#2869ac")
        ax.axvline(row.H, color="#2869ac", lw=1.5, label="Исходная оценка H" if ax is axes[0] else None)
        ax.axvline(.5, color="gray", ls="--", lw=.8)
        ax.grid(alpha=.15)
    axes[0].set(ylabel="Нормированный снос μ", title=f"Блок {row.decision_date.date()} — {row.end_date.date()}")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Проверяемое значение H", yticks=[], ylabel="Режим")
    axes[1].legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(.5, -.4))
    return fig
