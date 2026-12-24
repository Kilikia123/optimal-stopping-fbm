"""Two-period comparison for notebook 05, independent of synthetic tuning."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from estimation.candidate4 import SignalSettings
from experiments.control_variate import train_required
from infrastructure.identity import dependency_versions, digest
from infrastructure.storage import atomic_json
from market.portfolio import daily_portfolio, decisions, period_start, portfolio_metrics, stopping_days


@dataclass(frozen=True)
class Study:
    ticker: str = "^GSPC"
    starts: tuple = ("1970-01-01", "2000-01-01")
    signals: SignalSettings = SignalSettings()
    cost: float = 0.0005
    delay: int = 1
    runs: tuple = tuple(range(11, 21))

    def __post_init__(self):
        if not np.isfinite(self.cost) or self.cost < 0 or type(self.delay) is not int or self.delay < 1:
            raise ValueError("Проверьте комиссию и задержку исполнения")
        if (
            not self.runs
            or len(set(self.runs)) != len(self.runs)
            or any(type(run) is not int or not 1 <= run <= 4_000_000 for run in self.runs)
        ):
            raise ValueError("Укажите уникальные положительные номера обучений")
        if not self.starts or len(set(self.starts)) != len(self.starts):
            raise ValueError("Укажите разные даты начала проверки")


@dataclass
class Report:
    directory: Path
    daily: dict
    comparison: pd.DataFrame
    difference: pd.DataFrame


def _profile(root, grid, study):
    fixed = study.signals.h_regularization == "fixed"
    config = dict(
        model="candidate4-v1" if fixed else "candidate4-v2",
        grid=grid.identity,
        bank=grid.bank.identity,
        run_id=grid.bank.run_dir.name,
        alpha=grid.boundaries.alpha,
        D=grid.bank.D,
        signature_window=grid.bank.cfg.signature_window,
        K=grid.bank.cfg.K,
        M_train=grid.bank.cfg.M_train,
        ridge=grid.bank.cfg.ridge,
        dependencies=dependency_versions(),
        **asdict(study),
    )
    if study.signals.h_estimator == "rs":
        # R/S reports predate the estimator field. Preserve both legacy digests.
        config["signals"].pop("h_estimator")
        if fixed:
            original = ("h_window", "h_weight", "vol_window", "drift_window", "trend_window", "trend_power")
            config["signals"] = {key: config["signals"][key] for key in original}
    return Path(root) / digest(config)[:20], config


def train_and_decide(root, grid, study, prices, signals, progress=None):
    nodes = signals[["node_H", "node_mu"]].dropna().drop_duplicates()
    policies = train_required(
        grid.bank,
        nodes.itertuples(index=False, name=None),
        study.runs,
        Path(root) / "policies",
        progress,
    )
    return stopping_days(prices, signals, policies, grid.bank.cfg, study.delay)


def _period_name(start):
    if start is None:
        return "full_history"
    return "since_" + pd.Timestamp(start).date().isoformat().removesuffix("-01-01")


def _report(directory, daily):
    rows = {}
    for period, frame in daily.items():
        scores = portfolio_metrics(frame)
        rows[period, "model"] = scores.drop(index="buy_hold").mean()
        rows[period, "buy_hold"] = scores.loc["buy_hold"]
    table = pd.DataFrame(rows).T.rename_axis(["period", "strategy"])
    delta = table.xs("model", level="strategy") - table.xs("buy_hold", level="strategy")
    return Report(directory, daily, table, delta)


def compare(root, grid, study, prices, signals, days):
    """Use the same decisions with a fresh, equally weighted investment at each start."""
    base, config = _profile(root, grid, study)
    prices_hash = hashlib.sha256(prices.rename("close").to_csv().encode()).hexdigest()
    directory = base / prices_hash[:20]
    daily = {}
    for start in study.starts:
        period = _period_name(start)
        first = period_start(prices, signals, start, grid.bank.D, study.delay)
        panel = daily_portfolio(
            prices,
            signals,
            days,
            study.runs,
            first,
            grid.bank.D,
            study.delay,
            study.cost,
        )
        daily[period] = panel
        out = directory / period
        out.mkdir(parents=True, exist_ok=True)
        panel.to_csv(out / "daily.csv")
        portfolio_metrics(panel).to_csv(out / "metrics.csv")
        # Carry in the D-1 preceding starts whose schedules cover the first close.
        keep = signals.t >= first - study.delay - grid.bank.D + 1
        for n, (run, tau) in enumerate(zip(study.runs, days, strict=True)):
            frame = decisions(prices, signals.loc[keep], tau[keep], study.delay)
            frame.insert(0, "run", run)
            frame.to_csv(out / "decisions.csv", mode="a" if n else "w", header=n == 0, index=False)
    report = _report(directory, daily)
    report.comparison.to_csv(directory / "comparison.csv")
    report.difference.to_csv(directory / "difference.csv")
    metadata = dict(
        config=config,
        prices_hash=prices_hash,
        last_close=str(prices.index[-1].date()),
        periods={key: str(frame.index[0].date()) for key, frame in daily.items()},
    )
    atomic_json(directory / "config.json", metadata)
    atomic_json(base / "latest.json", metadata)
    return report


def load_report(root, grid, study, *, prices_hash=None):
    """PLOTS_ONLY reads the latest completed report matching all settings."""
    base, config = _profile(root, grid, study)
    path = base / prices_hash[:20] / "config.json" if prices_hash else base / "latest.json"
    if not path.exists():
        raise FileNotFoundError("Нет готового расчёта для этих параметров. Задайте PLOTS_ONLY = False.")
    meta = json.loads(path.read_text())
    directory = base / meta["prices_hash"][:20]
    if (
        (prices_hash is not None and prices_hash != meta["prices_hash"])
        or digest(meta["config"]) != digest(config)
        or json.loads((directory / "config.json").read_text()) != meta
    ):
        raise ValueError("Параметры отчёта не совпадают с текущими")
    daily = {}
    for start in study.starts:
        period = _period_name(start)
        frame = pd.read_csv(directory / period / "daily.csv", index_col="date", parse_dates=["date"])
        if (
            list(frame) != ["buy_hold", *[f"model_{run}" for run in study.runs]]
            or not frame.index.is_monotonic_increasing
            or not frame.index.is_unique
            or str(frame.index[0].date()) != meta["periods"][period]
            or str(frame.index[-1].date()) != meta["last_close"]
        ):
            raise ValueError(f"Проверьте сохранённый результат {period}")
        daily[period] = frame
    return _report(directory, daily)


def fixed_reference(root, grid, study, report):
    """Only compare the same market sample, boundaries, costs and training runs."""
    settings = replace(study.signals, h_regularization="fixed", h_weight=0.4)
    fixed = replace(study, signals=settings)
    prices_hash = json.loads((report.directory / "config.json").read_text())["prices_hash"]
    base, _ = _profile(root, grid, fixed)
    if not (base / prices_hash[:20] / "config.json").exists():
        return None
    return load_report(root, grid, fixed, prices_hash=prices_hash)
