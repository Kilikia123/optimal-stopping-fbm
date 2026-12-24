"""Report tables and figures shared by a new 05 run and PLOTS_ONLY."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter

from estimation.types import EstimationWindows
from market.diagnostics import regularization_summary
from market.significance import PRIMARY_BLOCK
from visualization.market import plot_boundary_diagnostics, plot_parameters, plot_regime_shares
from visualization.style import STRATEGIES, _style, _time


LABELS = {"model": "Наша стратегия", "buy_hold": "Buy & Hold"}
METRICS = {"mean_log_21d": "Средняя лог-доходность за 21 день", "cagr": "CAGR", "sharpe": "Sharpe"}
GREEN = "background-color: #d6f1e4; color: #15583f; font-weight: bold"


def _period(period):
    if period == "full_history":
        return "Вся история"
    return "С " + period.removeprefix("since_")


def report_tables(report):
    """Style winners within each period. Percentage differences are in percentage points."""
    main = report.comparison.rename(index=_period, level="period").rename(index=LABELS, level="strategy")
    main = main.rename(columns=METRICS).rename_axis(["Период", "Стратегия"])
    winners = main.eq(main.groupby(level=0).transform("max"))
    styles = winners.replace({True: "font-weight: bold", False: ""})
    formats = {title: "{:.3f}" if k == "sharpe" else "{:.3%}" for k, title in METRICS.items()}
    table = main.style.format(formats, na_rep="—").apply(lambda _: styles, axis=None)
    diff = report.difference.rename(index=_period).rename_axis("Период").copy()
    diff[["mean_log_21d", "cagr"]] *= 100
    diff.columns = ["Δ лог-доходности за 21 день, п. п.", "Δ CAGR, п. п.", "Δ Sharpe"]
    advantage = diff.style.format("{:+.3f}", na_rep="—")
    return table, advantage


def significance_table(results):
    """Only mark positive differences passing the Holm-adjusted primary test in green."""
    rows = {}
    for (period, name), row in results.loc[PRIMARY_BLOCK].iterrows():
        scale = 1 if name == "sharpe" else 100
        metric_fmt = ".3f" if name == "sharpe" else ".3%"
        unit = "" if name == "sharpe" else " п.п."
        valid = np.isfinite(row.p_holm)
        verdict = "Нет" if valid else "—"
        if valid and row.p_holm < 0.05:
            verdict = "Выше" if row.delta > 0 else "Ниже"
        rows[_period(period), METRICS[name]] = {
            "Стратегия": format(row.model, metric_fmt) if np.isfinite(row.model) else "—",
            "Buy & Hold": format(row.buy_hold, metric_fmt) if np.isfinite(row.buy_hold) else "—",
            "Разница": f"{scale * row.delta:+.3f}{unit}" if np.isfinite(row.delta) else "—",
            "95% ДИ разницы": f"[{scale * row.low:+.3f} … {scale * row.high:+.3f}]{unit}" if valid else "—",
            "p": row.p_value,
            "p Холма": row.p_holm,
            "Значимо": verdict,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index").rename_axis(["Период", "Метрика"])
    return frame.style.format({"p": "{:.4f}", "p Холма": "{:.4f}"}, na_rep="—").map(
        lambda value: GREEN if value == "Выше" else "", subset=["Значимо"]
    )


def regularization_tables(report, settings, reference=None):
    """Compare like-for-like runs. Each count refers to distinct signal dates."""
    label = "Адаптивный" if settings.h_regularization == "adaptive" else f"λ = {settings.h_weight:g}"
    reports = {label: report}
    if reference is not None:
        reports["λ = 0.4"] = reference
    counts, metrics = {}, {}
    for mode, current in reports.items():
        counts[mode] = regularization_summary(current)
        metrics[mode] = current.comparison.xs("model", level="strategy")

    def combine(tables):
        table = pd.concat(tables, names=["Вес H"]).swaplevel().sort_index(level=0, sort_remaining=False)
        return table.rename(index=_period, level="period").rename_axis(["Период", "Вес H"])

    scores = combine(metrics).rename(columns=METRICS)
    stats = combine(counts).rename(
        columns={
            "signals": "Дат",
            "policy": "Внутри границ",
            "node_below": "Узел < 0.5",
            "node_above": "Узел > 0.5",
            "node_nonhalf": "Узел ≠ 0.5",
            "far_policy": "|H − 0.5| > 0.05",
            "no_entry": "Отказы в день 0",
            "early": "Ранние продажи",
            "lambda_mean": "Среднее λ",
            "lambda_median": "Медиана λ",
        }
    )
    formats = {title: "{:.4f}" if k == "sharpe" else "{:.4%}" for k, title in METRICS.items()}
    return scores.style.format(formats), stats.style.format(precision=3)


def plot_h_history(history):
    """Show the model confidence set for raw H alongside the trading estimate."""
    frame, ci = history.signals, history.h_intervals
    dates = frame.decision_date
    fig, ax = plt.subplots(figsize=(13, 4.6), layout="constrained")
    method = "Whittle" if history.settings.h_estimator == "whittle" else "R/S"
    label = "Модельный 95% ДИ для H"
    valid = ci.H_status.isin(["ok", "edge"])
    if len(ci) == 1 and valid.iloc[0]:
        ax.vlines(ci.decision_date, ci.H_raw_low, ci.H_raw_high, color="#8fc8fa", lw=5, label=label)
    else:
        ax.fill_between(
            ci.decision_date,
            ci.H_raw_low,
            ci.H_raw_high,
            where=valid,
            color="#75b9f1",
            alpha=0.28,
            lw=0,
            label=label,
        )
        if method == "R/S":
            for bound in (ci.H_raw_low, ci.H_raw_high):
                ax.scatter(ci.decision_date[valid], bound[valid], s=7, color="#75b9f1")
    marker = "o" if len(dates) == 1 else None
    ax.axhline(0.5, color="#6e7782", ls="--", lw=1, label="H = 0,5")
    ax.plot(dates, frame.H_raw, color="#388ace", lw=0.9, marker=marker, label=f"Исходная оценка {method}")
    ax.plot(dates, frame.H, color="#142f54", lw=1.15, marker=marker, label="H для стратегии")
    flagged = ci.loc[ci.H_status != "ok"]
    if not flagged.empty:
        ax.scatter(flagged.decision_date, flagged.H_raw, marker="x", color="#993d29", label="Особый случай", zorder=5)
    ax.set(title=f"Показатель Херста   ·   окно {history.settings.h_window} сессий", ylabel="H")
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    _style(ax)
    if len(dates) > 1:
        _time(ax)
        ax.margins(x=0.02)
    else:
        ax.set_xticks(dates, dates.dt.strftime("%d.%m.%Y"))
    fig.savefig(history.directory / "hurst_history.png", dpi=160)
    return fig


def plot_parameter_history(history):
    settings = history.settings
    windows = EstimationWindows(settings.h_window, settings.drift_window, settings.vol_window)
    fig = plot_parameters(
        history.signals,
        windows=windows,
        intervals=history.intervals,
        title="Ежедневные оценки и разброс при повторном оценивании",
        include_h=history.h_intervals is None,
        interval_band=history.h_intervals is not None,
        interval_label="Центральные 95% повторных оценок",
        drift_title=f"â — снос за 21 день, локальная оценка за {windows.drift} дней и более ранняя история",
    )
    fig.savefig(history.directory / "parameter_history.png", dpi=160)
    return fig


def plot_regime_map(history, boundaries):
    fig = plot_boundary_diagnostics(history.signals, boundaries)
    fig.savefig(history.directory / "boundary_diagnostics.png", dpi=160)
    return fig


def plot_decades(history):
    fig = plot_regime_shares(history.signals)
    fig.savefig(history.directory / "regime_shares.png", dpi=160)
    return fig


def plot_report(report):
    """Draw and save wealth and drawdown per period and one comparison per metric."""
    figures = {}
    out = report.directory / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for period, frame in report.daily.items():
        fig, (ax, risk) = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True, height_ratios=(2, 1), layout="constrained")
        models = frame.drop(columns="buy_hold")
        ax.fill_between(
            frame.index,
            models.min(axis=1),
            models.max(axis=1),
            color="#2869ac",
            alpha=0.2,
            label=f"Диапазон {models.shape[1]} обучений",
        )
        wealth = np.exp(np.log(models).mean(axis=1))
        ax.plot(
            frame.index,
            wealth,
            color="#2869ac",
            label="Наша стратегия, геометрическое среднее",
            lw=1.5,
        )
        ax.plot(frame.index, frame.buy_hold, color="#df713e", label=LABELS["buy_hold"], lw=1.3)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=18))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
        ax.set_xlim(frame.index[0], frame.index[-1])
        ax.set(
            title=f"Капитал от 100 единиц   ·   {frame.index[0]:%d.%m.%Y} — {frame.index[-1]:%d.%m.%Y}",
            ylabel="Капитал, логарифмическая шкала",
        )
        for name, curve in (("buy_hold", frame.buy_hold), ("model", wealth)):
            loss = curve / curve.cummax() - 1
            color = STRATEGIES[name][1]
            risk.plot(frame.index, loss, color=color, lw=0.95)
            risk.fill_between(frame.index, loss, 0, color=color, alpha=0.1, lw=0)
        risk.set(ylabel="Просадка", ylim=(None, 0))
        risk.yaxis.set_major_formatter(PercentFormatter(1))
        _time(risk)
        _style(risk)
        _style(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
        folder = report.directory / period / "plots"
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / "capital.png", dpi=160)
        figures[period] = fig
    for metric, title in METRICS.items():
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        positions = np.arange(len(report.daily))
        for offset, strategy in [(-0.18, "model"), (0.18, "buy_hold")]:
            vals = report.comparison[metric].xs(strategy, level="strategy").reindex(report.daily)
            bars = ax.bar(
                positions + offset,
                vals,
                width=0.34,
                color=STRATEGIES[strategy][1],
                label=LABELS[strategy],
            )
            fmt = ".3f" if metric == "sharpe" else ".3%"
            ax.bar_label(bars, labels=[format(v, fmt) if np.isfinite(v) else "—" for v in vals], padding=3)
        if metric != "sharpe":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(positions, [_period(key) for key in report.daily])
        ax.set_title(title, pad=12)
        ax.axhline(0, color="#617284", lw=0.7)
        ax.margins(y=0.2)
        _style(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
        fig.savefig(out / f"{metric}.png", dpi=160)
        figures[metric] = fig
    return figures


GROUP_LABELS = {"below": "H < 0,45", "middle": "0,45 ≤ H ≤ 0,55", "above": "H > 0,55", "far": "Вдали от 0,5"}
GROUP_COLORS = {"below": "#087e87", "middle": "#a7b3bf", "above": "#7961b1"}


def regime_table(analysis):
    counts = analysis.regimes.rename(index=_period).rename_axis("Период")
    table = counts[["signals"]].rename(columns={"signals": "Всего сигналов"})
    for key, label in (("cash", "Cash"), ("policy", "Внутри границ"), ("hold", "Hold")):
        table[label] = [f"{n} ({n / total:.1%})" for n, total in zip(counts[key], counts.signals, strict=True)]
    return table


def block_table(analysis):
    """The last row of each period pools the two outer groups."""
    columns = {
        "signals": "Блоки",
        "share": "От всех",
        "complete": "Полные",
        "entries": "Входы",
        "early_share": "Досрочно",
        "days": "Дни",
        "model": "Стратегия",
        "buy_hold": "Buy & Hold",
        "delta": "Δ, п. п.",
    }
    table = analysis.groups[list(columns)].copy()
    table["delta"] *= 100
    table = table.rename(index=_period, level="period").rename(index=GROUP_LABELS, level="group")
    table = table.rename(columns=columns).rename_axis(["Период", "Группа"])
    formats = {
        "От всех": "{:.1%}",
        "Входы": "{:.1f}",
        "Досрочно": "{:.1%}",
        "Дни": "{:.1f}",
        "Стратегия": "{:+.3%}",
        "Buy & Hold": "{:+.3%}",
        "Δ, п. п.": "{:+.3f}",
    }
    return table.style.format(formats, na_rep="—").set_properties(
        subset=pd.IndexSlice[(slice(None), GROUP_LABELS["far"]), :], **{"font-weight": "bold"}
    )


def plot_h_blocks(analysis, folder):
    """Compare the same signal dates and count overlapping calendar periods just once by decade."""
    groups = analysis.groups
    periods = analysis.regimes.index
    fig, axes = plt.subplots(
        len(periods),
        2,
        squeeze=False,
        figsize=(12, 2.8 * len(periods)),
        width_ratios=(1, 1.55),
        sharex="col",
        layout="constrained",
    )
    limits = groups[["model", "buy_hold"]].to_numpy()
    lo, hi = np.nanmin(limits, initial=0), np.nanmax(limits, initial=0)
    pad = max(hi - lo, 0.001) * 0.25
    for period, (counts, gains) in zip(periods, axes, strict=True):
        frame = groups.loc[period]
        bars = counts.barh(
            range(3), frame.loc[list(GROUP_COLORS), "signals"], color=list(GROUP_COLORS.values()), height=0.56
        )
        counts.bar_label(bars, padding=4)
        counts.set_yticks(range(3), [GROUP_LABELS[g] for g in GROUP_COLORS])
        counts.set_title(f"{_period(period)}   ·   блоков вдали от 0,5 — {frame.loc['far', 'signals']}", loc="left")
        counts.set_xlim(0, max(1, groups.signals.max()) * 1.16)
        counts.invert_yaxis()
        gains.axvline(0, lw=0.7, color="#687786")
        for offset, key in ((-0.18, "model"), (0.18, "buy_hold")):
            values = frame[key]
            bars = gains.barh(np.arange(4) + offset, values, height=0.32, color=STRATEGIES[key][1], label=LABELS[key])
            gains.bar_label(bars, labels=[f"{v:+.2%}" if np.isfinite(v) else "" for v in values], padding=3, fontsize=9)
        for pos in np.flatnonzero(frame.complete.eq(0)):
            gains.text(0, pos, "  Нет полных блоков", fontsize=9, va="center", color="#647080")
        gains.set_yticks(range(4), list(GROUP_LABELS.values()))
        gains.get_yticklabels()[-1].set_weight("bold")
        gains.axhline(2.5, color="#b4bfc8", ls=":", lw=0.9)
        gains.set_xlim(lo - pad, hi + pad)
        gains.set_ylim(3.55, -0.55)
        gains.xaxis.set_major_formatter(PercentFormatter(1))
        gains.set_title(f"{_period(period)}   ·   средняя лог-доходность за 21 сессию", loc="left")
        for ax in (counts, gains):
            _style(ax)
            ax.grid(False, axis="y")
    axes[-1, 0].set_xlabel("Даты сигнала внутри границ")
    axes[-1, 1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.savefig(folder / "h_groups.png", dpi=160)

    decade_fig, ax = plt.subplots(figsize=(12, 3.2), layout="constrained")
    decade = analysis.decades
    labels = [f"{year}-е" for year in decade.index]
    for key, base in (("below", 0), ("above", decade.below)):
        bars = ax.bar(labels, decade[key], bottom=base, color=GROUP_COLORS[key], width=0.6, label=GROUP_LABELS[key])
    ax.bar_label(bars, labels=decade.far.astype(str), padding=4)
    ax.set_ylim(0, max(1, decade.far.max()) * 1.2)
    ax.set_title("Блоки вдали от 0,5 по десятилетиям", loc="left")
    ax.set_ylabel("Число блоков")
    _style(ax)
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    decade_fig.savefig(folder / "h_decades.png", dpi=160)
    return fig, decade_fig
