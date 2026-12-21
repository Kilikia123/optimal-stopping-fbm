"""Plots of incremental continuation predictions and conditional references."""

import matplotlib.pyplot as plt
import numpy as np


def plot_metrics(metrics, view='all'):
    selected = metrics[metrics.view.eq(view)]
    mus = sorted(selected.mu.unique())
    fig, axes = plt.subplots(2, len(mus), figsize=(5*len(mus), 7), squeeze=False, layout='constrained')
    for col, mu in enumerate(mus):
        part = selected[selected.mu.eq(mu)]
        for h, group in part.groupby('H'):
            group = group.sort_values('date')
            axes[0, col].plot(group.date, group.rmse, label=f'H={h:g}')
            axes[1, col].plot(group.date, group.rmse/group.zero_rmse.replace(0, np.nan), label=f'H={h:g}')
        axes[0, col].set(title=f'μ={mu:g}; выборка: {view}', ylabel='RMSE дополнительной награды')
        axes[1, col].axhline(1, color='black', ls='--', lw=.8)
        axes[1, col].set(xlabel='Дата решения', ylabel='RMSE / RMSE нулевого прогноза')
        for ax in axes[:, col]:
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
    return fig


def plot_calibration(calibration, H, mu, date, view='all'):
    data = calibration[np.isclose(calibration.H, H) & np.isclose(calibration.mu, mu)
                       & calibration.date.eq(date) & calibration.view.eq(view)]
    fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    if data.empty:
        ax.text(.5, .5, 'Нет наблюдений в выбранной группе', ha='center', transform=ax.transAxes)
    else:
        ax.errorbar(data.pred_mean, data.target_mean, yerr=1.96*data.target_se.fillna(0), fmt='o', capsize=3)
        limits = np.r_[data.pred_mean, data.target_mean]
        lo, hi = limits.min(), limits.max()
        pad = max((hi-lo)*.05, 1e-4)
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], '--', color='gray', label='Идеальная калибровка')
        ax.legend()
    ax.set(title=f'Калибровка: H={H:g}, μ={mu:g}, дата {date}, {view}',
           xlabel='Средний прогноз дополнительной награды', ylabel='Средняя реализованная дополнительная награда')
    ax.grid(alpha=.2)
    return fig


def plot_conditional(conditional, H, date, view='all'):
    data = conditional[np.isclose(conditional.H, H) & conditional.date.eq(date)]
    if view == 'active':
        data = data[data.active]
    fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    if data.empty:
        ax.text(.5, .5, 'Нет активных историй', ha='center', transform=ax.transAxes)
    else:
        errors = np.vstack([data.reference_gain-data.gain_low, data.gain_high-data.reference_gain])
        ax.errorbar(data.reference_gain, data.predicted_gain, xerr=errors, fmt='none', ecolor='lightgray', zorder=1)
        for resolved, label, color in [(False, 'Решение неразличимо', 'gray'), (True, 'Решение различимо', '#2869ac')]:
            subset = data[data.resolved.eq(resolved)]
            ax.scatter(subset.reference_gain, subset.predicted_gain, color=color, label=label, s=24)
        limits = np.r_[data.reference_gain, data.predicted_gain, data.gain_low, data.gain_high]
        lo, hi = limits.min(), limits.max()
        pad = max((hi-lo)*.05, 1e-4)
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], '--', color='black', lw=.8)
        ax.legend(fontsize=8)
    ax.axhline(0, color='gray', lw=.6)
    ax.axvline(0, color='gray', lw=.6)
    ax.set(title=f'Условная проверка: H={H:g}, μ=0, дата {date}, {view}',
           xlabel='Среднее преимущество продолжения (Monte Carlo интервал)',
           ylabel='Прогноз преимущества продолжения регрессией')
    ax.grid(alpha=.2)
    return fig
