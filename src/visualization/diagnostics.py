"""Notebook 05 tables and figures drawn from saved decision histories."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

from market.diagnostics import PARAMETERS, REGIMES
from visualization.candidate4 import _period
from visualization.style import COLORS, _style, _time


NAMES = {"cash": "Cash", "policy": "Регрессия", "hold": "Hold"}
TITLES = {"H": "Херст H", "sigma": "Волатильность σ", "a": "Снос a", "mu": "Снос μ = a / σ"}
BLUE = "#2869ac"
INK = "#263c53"


def _dates(frame):
    return f"{frame.index[0]:%d.%m.%Y} — {frame.index[-1]:%d.%m.%Y}"


def _labels(data):
    labels = {}
    for key, row in data.periods.iterrows():
        if key == "selected":
            labels[key] = "Выборка"
        elif key.startswith("decade_"):
            labels[key] = f"{row.start.year}–{row.end.year}"
        else:
            labels[key] = _period(key)
    return labels


def _save(data, fig, name):
    data.directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(data.directory / f"{name}.png", dpi=160)
    return fig


def regime_table(data):
    table = data.periods[["signals", "switches"]].rename(
        columns={"signals": "Сигналов", "switches": "Смен"}
    )
    for key, label in NAMES.items():
        table[label] = [
            f"{count} · {share:.1%}"
            for count, share in zip(data.periods[key], data.periods[key + "_share"], strict=True)
        ]
    return table.rename(index=_labels(data)).rename_axis("Период")


def duration_table(data):
    table = data.durations.rename(index=_labels(data), level="period").rename(index=NAMES, level="regime")
    table = table.rename_axis(["Период", "Режим"]).rename(
        columns={"size": "Серий", "mean": "Среднее", "median": "Медиана", "max": "Максимум"}
    )
    return table.style.format({"Среднее": "{:.1f}", "Медиана": "{:g}", "Максимум": "{:g}"}, na_rep="—")


def recent_episodes(data):
    rows = data.episodes.loc[data.settings["focus"]].tail(5).copy()
    rows["regime"] = rows.regime.map(NAMES)
    for column in ("start", "end"):
        rows[column] = rows[column].dt.strftime("%d.%m.%Y")
    rows.columns = ["Режим", "Начало", "Конец в выборке", "Торговых дней"]
    return rows.style.hide(axis="index").set_caption("Последние серии в выбранном периоде")


def regression_table(data):
    labels = _labels(data)
    d = data.settings["D"]
    outcomes = {
        "no_entry": "Отказ в день 0",
        "early": f"Дни 1–{d - 1}",
        "maturity": f"День {d}",
        "open": "Открыты",
    }
    rows = {}
    for key, period in data.periods.iterrows():
        for prefix, measure in [("", "Число"), ("share_", "Доля")]:
            row = {}
            for name, title in outcomes.items():
                stats = data.regression.loc[key, name]
                avg, lo, hi = (stats[prefix + field] for field in ("mean", "min", "max"))
                if prefix:
                    row[title] = f"{avg:.1%} [{lo:.1%}–{hi:.1%}]" if period.policy else "—"
                else:
                    row[title] = f"{avg:.1f} [{lo:g}–{hi:g}]"
            rows[labels[key], measure] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["Период", "Мера"])


def parameter_table(data):
    table = data.periods[["signals"]].rename(columns={"signals": "Дней"})
    for name in PARAMETERS:
        fmt = ".2%" if name in ("sigma", "a") else ".4f"
        cells = []
        for _, row in data.parameters.iterrows():
            low, high = row[name + "_low"], row[name + "_high"]
            bounds = f"{low:{fmt}} … {high:{fmt}}" if np.isfinite(low) else "—"
            cells.append(f"{row[name]:{fmt}} [{bounds}]")
        table[TITLES[name]] = cells
    return table.rename(index=_labels(data)).rename_axis("Период")


def plot_regimes(data):
    frame = data.annual
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    base = np.zeros(len(frame))
    for name in REGIMES:
        share = frame[name + "_share"].to_numpy()
        ax.bar(frame.index, share, bottom=base, color=COLORS[name], label=NAMES[name], width=0.88)
        base += share
    step = max(1, int(np.ceil(len(frame) / 18)))
    ax.set_xticks(frame.index[::step])
    ax.set_ylim(0, 1)
    ax.margins(x=0.01)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Доля сигналов каждого режима по годам", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=3)
    _style(ax)
    return _save(data, fig, "annual_regimes")


def plot_transitions(data):
    periods = [key for key in data.periods.index if not key.startswith("decade_")]
    fig, axes = plt.subplots(
        1, len(periods), figsize=(4.6 * len(periods), 3.6), layout="constrained", squeeze=False
    )
    labels = _labels(data)
    for ax, key in zip(axes[0], periods, strict=True):
        table = data.transitions.loc[key]
        probs = table.probability.unstack().reindex(index=REGIMES, columns=REGIMES)
        ax.imshow(probs, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for (i, j), prob in np.ndenumerate(probs.to_numpy()):
            n = table.loc[(REGIMES[i], REGIMES[j]), "count"]
            label = f"{n}\n{prob:.2%}" if np.isfinite(prob) else "0\n—"
            ax.text(j, i, label, ha="center", va="center", color="white" if prob > 0.6 else INK)
        ax.set_xticks(range(3), NAMES.values())
        ax.set_yticks(range(3), NAMES.values())
        ax.set_title(labels[key] if key != "selected" else _dates(data.signals), fontsize=11)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.suptitle("Режим сегодня (строка) → следующий торговый день (столбец)", fontsize=12)
    return _save(data, fig, "transitions")


def plot_stops(data):
    """Keep the much taller bars at day zero and maturity on a separate scale."""
    focus, d = data.settings["focus"], data.settings["D"]
    total = data.periods.loc[focus, "policy"]
    if not total:
        fig, ax = plt.subplots(figsize=(10, 1.4), layout="constrained")
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"{_dates(data.signals)}   ·   Сигналов регрессии нет", ha="center")
        return _save(data, fig, "stopping_days")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), width_ratios=(4, 1), layout="constrained")
    shares = data.stops.loc[focus] / total
    for ax, days, title in zip(
        axes, [list(range(1, d)), [0, d]], ["Досрочные выходы", "Отказ и горизонт"], strict=True
    ):
        sample = shares[days]
        x = np.arange(len(days))
        mean = sample.mean()
        bars = ax.bar(x, mean, width=0.72, color=BLUE if days[0] else [COLORS["cash"], COLORS["hold"]])
        ax.vlines(x, sample.min(), sample.max(), color=INK, lw=1.6)
        ax.bar_label(bars, labels=[f"{v:.1%}" if v else "" for v in mean], padding=5, fontsize=8)
        ax.set_xticks(x, days)
        ax.set_ylim(0, max(0.01, sample.max().max() * 1.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title, fontsize=10)
        _style(ax)
    fig.suptitle(
        f"День остановки   ·   {_dates(data.signals)}   ·   {total} сигналов регрессии", fontsize=12
    )
    return _save(data, fig, "stopping_days")


def plot_intervals(data):
    frame = data.parameters
    labels = _labels(data)
    fig, axes = plt.subplots(1, 4, figsize=(13, 1.9 + 0.47 * len(frame)), sharey=True, layout="constrained")
    y = np.arange(len(frame))
    for ax, key in zip(axes, PARAMETERS, strict=True):
        ax.set_title(TITLES[key], fontsize=11)
        if key != "sigma":
            ax.axvline(0.5 if key == "H" else 0, color="#899bad", lw=1, ls="--")
        for i, row in enumerate(frame.itertuples()):
            color = BLUE if row.Index.startswith("decade_") else "#bd572c"
            ax.hlines(i, getattr(row, key + "_low"), getattr(row, key + "_high"), color=color, lw=2)
            ax.scatter(getattr(row, key), i, color=color, s=35, zorder=3)
        if key in ("a", "sigma"):
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.09, y=0.09)
        ax.set_yticks(y, [labels[k] for k in frame.index])
        _style(ax)
    axes[0].invert_yaxis()
    fig.suptitle("Средние ежедневных оценок и 95%-е доверительные интервалы", fontsize=13)
    return _save(data, fig, "parameter_intervals")


def plot_estimates(data):
    s = data.signals
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True, layout="constrained")
    h, vol, drift, weight = axes
    h.plot(s.index, s.H_raw, lw=1, color="#9babc1", label="Исходный R/S")
    h.plot(s.index, s.H, lw=1.3, color=BLUE, label="H в стратегии")
    h.axhline(0.5, ls="--", lw=0.9, color=INK)
    vol.plot(s.index, s.sigma, lw=1.2, color="#7762ac", label="Волатильность σ за 21 день")
    drift.plot(s.index, s.local, lw=1, color="#9babc1", label="Локальный")
    drift.plot(s.index, s.old, lw=1.2, color="#be602f", label="Исторический")
    drift.plot(s.index, s.a, lw=1.1, color=BLUE, label="Итоговый снос a за 21 день")
    drift.axhline(0, color=INK, lw=0.6)
    weight.fill_between(s.index, 0, s.weight, color=COLORS["hold"], alpha=0.2)
    weight.plot(s.index, s.weight, lw=1, color=COLORS["hold"], label="Вес локального сноса w")
    weight.set_ylim(-0.02, 1.02)
    for ax in axes:
        ax.legend(
            loc="lower left", bbox_to_anchor=(0, 1), ncol=3, borderaxespad=0, fontsize=9, frameon=False
        )
        if ax != h:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if len(s) == 1:
            for line in ax.lines:
                if len(line.get_xdata()) == 1:
                    line.set_marker("o")
        ax.margins(x=0.002)
        _style(ax)
    if len(s) == 1:
        weight.set_xticks(s.index, [s.index[0].strftime("%d.%m.%Y")])
    else:
        _time(weight)
    fig.suptitle(f"Оценки на дату сигнала   ·   {_dates(s)}", fontsize=13)
    return _save(data, fig, "daily_estimates")


def plot_boundaries(data):
    s = data.signals
    fig, (ax, strip) = plt.subplots(
        2, 1, figsize=(13, 5), sharex=True, height_ratios=(10, 1), layout="constrained"
    )
    dates = mdates.date2num(s.index)
    edges = np.r_[dates, dates[-1] + 1]
    codes = pd.Categorical(s.regime, categories=REGIMES).codes
    palette = ListedColormap([COLORS[key] for key in REGIMES])
    strip.pcolormesh(edges, [0, 1], codes[None, :], cmap=palette, vmin=-0.5, vmax=2.5)
    strip.set_yticks([0.5], ["Режим"])
    strip.spines[:].set_visible(False)
    strip.set_xlim(edges[0], edges[-1])
    if len(s) == 1:
        strip.set_xticks([edges[0] + 0.5], [s.index[0].strftime("%d.%m.%Y")])
    else:
        _time(strip)
    lo, hi = min(s.mu.min(), s.mu1.min()), max(s.mu.max(), s.mu2.max())
    pad = max(0.01, 0.06 * (hi - lo))
    low, high = np.r_[s.mu1, s.mu1.iloc[-1]], np.r_[s.mu2, s.mu2.iloc[-1]]
    for key, bottom, top in (("cash", lo - pad, low), ("policy", low, high), ("hold", high, hi + pad)):
        ax.fill_between(edges, bottom, top, color=COLORS[key], alpha=0.23, label=NAMES[key], step="post")
    ax.step(edges, low, where="post", lw=0.9, color="#656b79", label="μ₁(H)")
    ax.step(edges, high, where="post", lw=0.9, color="#15705d", label="μ₂(H)")
    ax.step(edges, np.r_[s.mu, s.mu.iloc[-1]], where="post", lw=1.1, color=INK, label="μ = a / σ")
    ax.set_ylim(lo - pad, hi + pad)
    ax.legend(ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=9)
    _style(ax)
    fig.suptitle(f"Нормированный снос и выбор режима   ·   {_dates(s)}", fontsize=13)
    return _save(data, fig, "boundaries_and_regimes")
