"""Conditional outcomes for 21-session starts inside the stopping boundaries."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from market.diagnostics import H_HIGH, H_LOW, REGIMES, read_decisions


@dataclass
class BlockAnalysis:
    regimes: pd.DataFrame
    groups: pd.DataFrame
    decades: pd.DataFrame


def _groups(signals):
    # Compare the continuous decision estimate directly, including both endpoints in the middle.
    policy = signals.regime.eq("policy")
    below = policy & signals.H.lt(H_LOW)
    above = policy & signals.H.gt(H_HIGH)
    return {
        "below": below,
        "middle": policy & signals.H.between(H_LOW, H_HIGH),
        "above": above,
        "far": below | above,
    }


def _outcomes(index, tau, panel, d, delay, cost):
    """Compare standalone blocks on identical dates, excluding incomplete horizons even after early sales."""
    start = panel.index.get_indexer(index)
    if (start < 0).any():
        raise ValueError("Дата сигнала отсутствует в истории капитала")
    entry = start + delay
    complete = entry + d < len(panel)
    row = {"signals": len(index), "complete": int(complete.sum())}
    entry = entry[complete]
    if not len(entry):
        return dict(row, entries=0.0, early_share=np.nan, days=np.nan, model=np.nan, buy_hold=np.nan, delta=np.nan)

    stops = tau.loc[index[complete]].to_numpy(dtype=float)
    if not np.isfinite(stops).all():
        raise ValueError("У полного блока отсутствует день выхода")
    stops = stops.astype(int)
    # The saved benchmark has just two fees. Undo them to recover log price ratios offline.
    market = np.log(panel.buy_hold.to_numpy())
    market[1:] += cost
    market[-1] += cost
    invested = stops > 0
    gains = market[entry[:, None] + stops] - market[entry, None]
    model = np.where(invested, gains - 2 * cost, 0.0).mean()
    buy_hold = (market[entry + d] - market[entry] - 2 * cost).mean()
    durations = stops[invested]
    return dict(
        row,
        entries=invested.sum(axis=0).mean(),
        early_share=(durations < d).mean() if durations.size else np.nan,
        days=durations.mean() if durations.size else np.nan,
        model=model,
        buy_hold=buy_hold,
        delta=model - buy_hold,
    )


def h_block_analysis(report):
    """One signal per date. Average outcomes across trainings, never sum their block counts."""
    config = json.loads((report.directory / "config.json").read_text())["config"]
    signals, tau = read_decisions(report, config)
    regimes, groups = {}, {}
    for period, panel in report.daily.items():
        frame = signals.loc[panel.index[0] : panel.index[-1]]
        counts = frame.regime.value_counts()
        regimes[period] = {"signals": len(frame), **{key: int(counts.get(key, 0)) for key in REGIMES}}
        for group, mask in _groups(frame).items():
            stats = _outcomes(frame.index[mask], tau, panel, config["D"], config["delay"], config["cost"])
            groups[period, group] = dict(stats, share=stats["signals"] / len(frame))

    # Overlapping periods use the same underlying history, including in the decade chart.
    flags = pd.DataFrame(_groups(signals))
    decades = flags.groupby(signals.index.year // 10 * 10).sum().rename_axis("decade")
    return BlockAnalysis(
        pd.DataFrame.from_dict(regimes, orient="index").rename_axis("period"),
        pd.DataFrame.from_dict(groups, orient="index").rename_axis(["period", "group"]),
        decades,
    )


def save_block_analysis(analysis, directory):
    folder = directory / "diagnostics" / "h_blocks"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("regimes", "groups", "decades"):
        getattr(analysis, name).to_csv(folder / f"{name}.csv")
    return folder
