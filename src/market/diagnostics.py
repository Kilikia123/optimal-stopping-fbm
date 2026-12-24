"""Signal, stopping and parameter diagnostics for saved notebook 05 reports."""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from infrastructure.storage import atomic_json
from market.statistics import stationary_bootstrap_sums


REGIMES = ("cash", "policy", "hold")
H_LOW, H_HIGH = 0.45, 0.55
PARAMETERS = ("H", "sigma", "a", "mu")
SIGNALS = [*PARAMETERS, "H_raw", "local", "old", "weight", "mu1", "mu2", "regime"]


@dataclass
class Diagnostics:
    directory: Path
    settings: dict
    signals: pd.DataFrame
    periods: pd.DataFrame
    annual: pd.DataFrame
    episodes: pd.DataFrame
    durations: pd.DataFrame
    transitions: pd.DataFrame
    stops: pd.DataFrame
    regression: pd.DataFrame
    parameters: pd.DataFrame

    def save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        for name, table in vars(self).items():
            if isinstance(table, pd.DataFrame):
                table.to_csv(self.directory / f"{name}.csv", index=not isinstance(table.index, pd.RangeIndex))
        atomic_json(self.directory / "settings.json", self.settings)


def read_decisions(report, config):
    """Keep one market history, checking that every run and overlapping report agrees."""
    runs = sorted(config["runs"])
    fields = SIGNALS.copy()
    adaptive = config.get("signals", {}).get("h_regularization") == "adaptive"
    if adaptive:
        fields.extend(["H_se", "H_lambda"])
    if config.get("model") in ("candidate4-v1", "candidate4-v2"):
        fields.append("node_H")
    columns = ["signal_date", "run", *fields, "tau_day", "status"]
    reference = None
    for period, panel in sorted(report.daily.items(), key=lambda item: item[1].index[0]):
        path = report.directory / period / "decisions.csv"
        frame = pd.read_csv(
            path,
            usecols=columns,
            parse_dates=["signal_date"],
            dtype={"tau_day": float},
            float_precision="round_trip",
        )
        # A signal needs both its execution close and a subsequent return.
        dates = panel.index[: -config["delay"] - 1]
        frame = frame.loc[frame.signal_date >= panel.index[0]].set_index(["signal_date", "run"]).sort_index()
        if not frame.index.equals(pd.MultiIndex.from_product([dates, runs])):
            raise ValueError(f"{path} — проверьте даты сигналов, дубли и номера обучений")
        if reference is None:
            reference = frame
        elif not frame.equals(reference.loc[frame.index]):
            raise ValueError(f"{path} — решения на общих датах расходятся")

    if reference is None or reference.empty:
        raise ValueError("В отчёте нет сигналов с наблюдаемой доходностью")
    signals = reference.xs(runs[0], level="run")[fields]
    if any(not signals.equals(reference.xs(run, level="run")[fields]) for run in runs[1:]):
        raise ValueError("Оценки параметров или режимы не совпадают между обучениями")
    if not np.isfinite(signals.drop(columns=["regime", "node_H"], errors="ignore")).all().all():
        raise ValueError("Пропуски в оценках параметров или границах")
    if "node_H" in signals and not np.isfinite(signals.loc[signals.regime == "policy", "node_H"]).all():
        raise ValueError("Пропуск узла H внутри границ")
    if adaptive and ((signals.H_se < 0).any() or not signals.H_lambda.between(0, 1).all()):
        raise ValueError("Проверьте стандартные ошибки и веса H")
    regimes = np.select([signals.mu <= signals.mu1, signals.mu >= signals.mu2], ["cash", "hold"], "policy")
    if not signals.regime.eq(regimes).all():
        raise ValueError("Режимы не согласуются с сохранёнными границами")
    tau = reference.tau_day
    status = np.select([tau.isna(), tau.eq(0)], ["open_at_end", "no_entry"], "completed")
    if not reference.status.eq(status).all() or not tau.dropna().isin(range(config["D"] + 1)).all():
        raise ValueError("Проверьте дни остановки и статусы решений")
    return signals, tau.unstack("run")


def regularization_summary(report):
    """Count dates once. Average realized early exits over training runs."""
    config = json.loads((report.directory / "config.json").read_text())["config"]
    signals, tau = read_decisions(report, config)
    rows = {}
    for period, panel in report.daily.items():
        frame = signals.loc[panel.index[0] : panel.index[-1]]
        policy = frame.loc[frame.regime == "policy"]
        different = policy.loc[~np.isclose(policy.node_H, 0.5)]
        exits = tau.loc[policy.index]
        strength = frame.H_lambda if "H_lambda" in frame else pd.Series([config["signals"]["h_weight"]])
        rows[period] = {
            "signals": len(frame),
            "policy": len(policy),
            "node_below": int((different.node_H < 0.5).sum()),
            "node_above": int((different.node_H > 0.5).sum()),
            "node_nonhalf": len(different),
            "far_policy": int((~policy.H.between(H_LOW, H_HIGH)).sum()),
            "no_entry": exits.eq(0).sum().mean(),
            "early": ((exits > 0) & (exits < config["D"])).sum().mean(),
            "lambda_mean": strength.mean(),
            "lambda_median": strength.median(),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("period")


def _counts(regimes):
    counts = regimes.value_counts()
    row = {"signals": len(regimes)}
    for name in REGIMES:
        row[name] = counts.get(name, 0)
        row[name + "_share"] = row[name] / len(regimes)
    return row


def _episodes(regimes):
    starts = np.flatnonzero(regimes.ne(regimes.shift()))
    ends = np.r_[starts[1:], len(regimes)] - 1
    return pd.DataFrame(
        {
            "regime": regimes.to_numpy()[starts],
            "start": regimes.index[starts],
            "end": regimes.index[ends],
            "days": ends - starts + 1,
        }
    )


def _transitions(regimes):
    counts = pd.crosstab(regimes.shift().rename("source"), regimes.rename("target"))
    counts = counts.reindex(index=REGIMES, columns=REGIMES, fill_value=0)
    probability = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    return pd.DataFrame({"count": counts.stack(), "probability": probability.stack()})


def _regression_outcomes(tau, d):
    """Rows are policy signals only. Keep an unobserved exit separate from days 0 and D."""
    days = pd.DataFrame({day: tau.eq(day).sum() for day in range(d + 1)})
    days["open"] = tau.isna().sum()
    counts = pd.DataFrame(
        {
            "no_entry": days[0],
            "early": days.loc[:, 1 : d - 1].sum(axis=1),
            "maturity": days[d],
            "open": days["open"],
        }
    )
    summary = counts.agg(["mean", "min", "max"]).T.rename_axis("outcome")
    shares = (summary / len(tau) if len(tau) else summary * np.nan).add_prefix("share_")
    return days, summary.join(shares)


def _parameter_means(frame, *, mean_block, n_boot, seed):
    """Stationary bootstrap of joint daily estimates using sums of circular blocks."""
    values = frame.loc[:, list(PARAMETERS)].to_numpy()
    n = len(values)
    result = dict(zip(PARAMETERS, values.mean(axis=0), strict=True))
    bounds = np.full((2, len(PARAMETERS)), np.nan)
    if n >= 3 * mean_block:
        total = stationary_bootstrap_sums(values, n_boot, mean_block, np.random.default_rng(seed))
        bounds = np.quantile(total / n, [0.025, 0.975], axis=0)
    for name, (low, high) in zip(PARAMETERS, bounds.T, strict=True):
        result[name + "_low"] = low
        result[name + "_high"] = high
    return result


def build_diagnostics(report, *, start=None, end=None, n_boot=2000, mean_block=504, seed=42):
    """Read only the report's local files. Date filters add a cohort, preserving the comparisons."""
    if n_boot < 2 or mean_block < 1:
        raise ValueError("Проверьте число повторений и среднюю длину блока")
    config = json.loads((report.directory / "config.json").read_text())["config"]
    signals, tau = read_decisions(report, config)
    windows = {key: signals.loc[panel.index[0] :] for key, panel in report.daily.items()}
    focus = min(report.daily, key=lambda key: report.daily[key].index[0])
    directory = report.directory / "diagnostics"
    if start is not None or end is not None:
        focus = "selected"
        first = pd.Timestamp(start) if start is not None else signals.index[0]
        last = pd.Timestamp(end) if end is not None else signals.index[-1]
        windows[focus] = signals.loc[first:last]
        if windows[focus].empty:
            raise ValueError("В выбранном интервале нет сигналов. Проверьте ANALYSIS_START и ANALYSIS_END.")
        directory /= f"{first:%Y-%m-%d}_{last:%Y-%m-%d}"
    for decade, frame in signals.groupby(signals.index.year // 10 * 10):
        windows[f"decade_{decade}"] = frame

    annual = pd.DataFrame.from_dict(
        {year: _counts(g) for year, g in signals.regime.groupby(signals.index.year)}, orient="index"
    ).rename_axis("year")
    periods, episodes, durations, transitions = {}, {}, {}, {}
    stops, regression, parameters = {}, {}, {}
    bootstrap = {"n_boot": n_boot, "mean_block": mean_block, "seed": seed}
    for key, frame in windows.items():
        if frame.empty:
            raise ValueError(f"В периоде {key} нет сигналов с наблюдаемой доходностью")
        episodes[key] = _episodes(frame.regime)
        periods[key] = dict(
            start=frame.index[0],
            end=frame.index[-1],
            switches=len(episodes[key]) - 1,
            **_counts(frame.regime),
        )
        lengths = episodes[key].groupby("regime").days.agg(["size", "mean", "median", "max"]).reindex(REGIMES)
        lengths["size"] = lengths["size"].fillna(0).astype(int)
        durations[key] = lengths
        transitions[key] = _transitions(frame.regime)
        policy_dates = frame.index[frame.regime == "policy"]
        stops[key], regression[key] = _regression_outcomes(tau.loc[policy_dates], config["D"])
        parameters[key] = _parameter_means(frame, **bootstrap)
    periods = pd.DataFrame.from_dict(periods, orient="index").rename_axis("period")
    short = periods.loc[periods.signals < 3 * mean_block]
    if not short.empty:
        warnings.warn(
            f"По правилу трёх блоков 95%-е ДИ пропущены для периодов короче {3 * mean_block} сигналов. "
            "Показаны только средние за "
            + ", ".join(f"{r.start:%d.%m.%Y} — {r.end:%d.%m.%Y}" for r in short.itertuples()),
            stacklevel=2,
        )
    return Diagnostics(
        directory=directory,
        settings=dict(**bootstrap, confidence=0.95, focus=focus, D=config["D"]),
        signals=windows[focus],
        periods=periods,
        annual=annual,
        episodes=pd.concat(episodes, names=["period", "episode"]),
        durations=pd.concat(durations, names=["period", "regime"]),
        transitions=pd.concat(transitions, names=["period", "source", "target"]),
        stops=pd.concat(stops, names=["period", "run"]),
        regression=pd.concat(regression, names=["period", "outcome"]),
        parameters=pd.DataFrame.from_dict(parameters, orient="index").rename_axis("period"),
    )
