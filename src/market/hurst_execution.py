"""Replay frozen sales on a fixed historical path across the H grid from 07."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from infrastructure.identity import dependency_versions, digest, node_key
from infrastructure.provenance import source_digest
from infrastructure.storage import atomic_json
from market.backtest import decide_block
from market.data import load_prices
from market.hurst_sensitivity import run_hurst_sensitivity

REWARD_ATOL = 1e-7  # same tolerance as the archived replay for rounded cached prices
CHANGE_ATOL = 1e-10


def replay_grid(logp_block, grid, *, bank, boundaries):
    """Use each point's fixed parameters; never choose H from realised rewards."""
    logp_block = np.asarray(logp_block, dtype=float)
    w = bank.cfg.signature_window or 0
    if (logp_block.ndim != 1 or len(logp_block) != w + bank.D + 1
            or not np.isfinite(logp_block).all()):
        raise ValueError("Require one finite D-day log-price block")
    if (grid.empty or grid.H.duplicated().any()
            or not np.isfinite(grid[["H", "mu", "sigma"]].to_numpy(float)).all()
            or (grid.sigma <= 0).any()):
        raise ValueError("Invalid H sensitivity grid")
    result = grid.copy().reset_index(drop=True)
    sales = []
    for point in result.itertuples(index=False):
        est = SimpleNamespace(H=float(point.H), mu=float(point.mu), sigma=float(point.sigma))
        decision = decide_block(logp_block, est, bank, boundaries)
        if decision.regime != point.regime:
            raise ValueError("Regime from 07 differs from frozen boundaries")
        day = decision.tau_day
        sales.append(dict(
            action=decision.action, tau_day=day,
            reward=float(logp_block[w + day] - logp_block[w]),
            node_H=decision.node_H, node_mu=decision.node_mu,
            stopped_at_zero=decision.stopped_at_zero,
        ))
    return pd.concat([result, pd.DataFrame(sales)], axis=1)


def summarize_execution(grid, baseline_day, baseline_reward, baseline_regime):
    """Ranges use interval points; shares use only the uniform interval grid."""
    interval = grid[grid.in_interval]
    uniform = grid[grid.in_interval & grid.is_uniform]
    if interval.empty or uniform.empty:
        raise ValueError("No points inside the H interval")
    regime_changed = interval.regime.ne(baseline_regime)
    day_changed = interval.tau_day.ne(baseline_day)
    delta = interval.reward - baseline_reward
    return dict(
        regime_baseline=baseline_regime, tau_baseline=int(baseline_day),
        reward_baseline=float(baseline_reward),
        regime_changes_on_grid=bool(regime_changed.any()),
        sale_changes_on_grid=bool(day_changed.any()),
        regime_changed_sale_unchanged=bool(regime_changed.any() and not day_changed.any()),
        sale_changes_with_same_regime=bool((~regime_changed & day_changed).any()),
        reward_changes_on_grid=bool((delta.abs() > CHANGE_ATOL).any()),
        tau_min=int(interval.tau_day.min()), tau_max=int(interval.tau_day.max()),
        max_abs_day_change=int((interval.tau_day - baseline_day).abs().max()),
        reward_min=float(interval.reward.min()), reward_max=float(interval.reward.max()),
        reward_range=float(interval.reward.max() - interval.reward.min()),
        delta_min=float(delta.min()), delta_max=float(delta.max()),
        max_abs_reward_change=float(delta.abs().max()),
        same_sale_grid_share=float(uniform.tau_day.eq(baseline_day).mean()),
        same_reward_grid_share=float((uniform.reward - baseline_reward).abs().le(CHANGE_ATOL).mean()),
        touches_weak_boundaries=bool(interval.weak_boundary.any()),
    )


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _policy_hash(bank, grid):
    """Include every policy reachable by the saved grid, with strict coverage."""
    nodes = set()
    for row in grid[grid.regime.eq("policy")].itertuples(index=False):
        nodes.add(bank.policy_node(float(row.H), float(row.mu)))
    hashes = []
    for h, mu in sorted(nodes):
        path = bank.run_dir / "policies" / f"{node_key(h, mu)}.json"
        if not path.exists():
            raise FileNotFoundError(f"No trained policy for H={h}, mu={mu}: {path}")
        hashes.append((h, mu, _sha(path)))
    return digest(hashes)


def _load_source(regimes_dir, empirical_dir, selection, prices_path):
    path = Path(regimes_dir) / "metadata.json"
    if not path.exists():
        raise FileNotFoundError("Сначала выполните ноутбук 07: нет результатов regimes/metadata.json")
    settings = json.loads(path.read_text())["inputs"]
    # Read-only validation against the current data, implementation and frozen selection.
    return run_hurst_sensitivity(
        empirical_dir, selection, prices_path, output_dir=regimes_dir, plots_only=True,
        **{key: settings[key] for key in ("n_boot", "grid_size", "confidence", "seed")},
    )


def _load_tables(folder):
    return dict(
        blocks=pd.read_csv(folder / "blocks.csv", parse_dates=["decision_date", "end_date"]),
        grid=pd.read_csv(folder / "grid.csv", parse_dates=["decision_date"]),
        decades=pd.read_csv(folder / "by_decade.csv"), output=folder,
    )


def run_execution_sensitivity(
    empirical_dir, regimes_dir, selection, prices_path, *, bank, output_dir,
    plots_only=False, progress=None,
):
    """Replay all blocks with checkpoints; no training, tuning or bootstrap.

    The baseline is checked for every block before replaying alternatives.
    Cached blocks have passed this check and can be resumed with identical inputs.
    """
    empirical_dir, regimes_dir, output_dir = map(Path, (empirical_dir, regimes_dir, output_dir))
    if output_dir.resolve() in (empirical_dir.resolve(), regimes_dir.resolve()):
        raise ValueError("Execution output must be separate from both input directories")
    if bank.identity != selection.identity or bank.D != selection.D:
        raise ValueError("Policy bank differs from frozen selection")
    source = _load_source(regimes_dir, empirical_dir, selection, prices_path)
    original_path = empirical_dir / "blocks.csv"
    original = pd.read_csv(original_path, parse_dates=["decision_date", "end_date"])
    if not np.array_equal(source["blocks"].decision_idx, original.decision_idx):
        raise ValueError("07 must contain all original blocks in their original order")
    grid = source["grid"]
    if set(grid.decision_idx) != set(original.decision_idx):
        raise ValueError("07 grid blocks differ from the original chronology")
    identity = dict(
        schema_version=1, regimes_metadata_hash=_sha(regimes_dir / "metadata.json"),
        blocks_hash=_sha(original_path), prices_hash=_sha(prices_path),
        source_identity=bank.identity, policies_hash=_policy_hash(bank, grid),
        implementation=digest([source_digest("tuning"), _sha(Path(__file__))]),
        versions=dependency_versions(), cost=0.0, reward_atol=REWARD_ATOL,
        change_atol=CHANGE_ATOL,
    )
    meta = output_dir / "metadata.json"
    if meta.exists():
        if json.loads(meta.read_text())["inputs"] != identity:
            raise ValueError("Execution inputs changed; use a separate output directory or archive execution/")
    elif plots_only:
        raise FileNotFoundError("Нет результатов 08: сначала запустите с PLOTS_ONLY=False")
    else:
        atomic_json(meta, dict(inputs=identity, complete=False))
    if plots_only:
        saved = json.loads(meta.read_text())
        if not saved.get("complete"):
            raise ValueError("Расчёт 08 не завершён: продолжите с PLOTS_ONLY=False")
        for name, value in saved["outputs"].items():
            if _sha(output_dir / name) != value:
                raise ValueError(f"Execution output changed: {name}")
        return _load_tables(output_dir)
    prices = load_prices(prices_path)
    logp = np.log(prices.to_numpy())
    starts, ends = original.decision_idx.to_numpy(float), original.end_idx.to_numpy(float)
    if (not np.isfinite(starts).all() or not np.isfinite(ends).all()
            or (starts % 1 != 0).any() or (ends % 1 != 0).any()
            or (starts < 0).any() or (ends >= len(logp)).any()
            or not np.all(ends - starts == bank.D)
            or not np.array_equal(starts[1:], ends[:-1])):
        raise ValueError("Invalid original block chronology")
    if (not np.array_equal(prices.index[starts.astype(int)].to_numpy(), original.decision_date.to_numpy())
            or not np.array_equal(prices.index[ends.astype(int)].to_numpy(), original.end_date.to_numpy())):
        raise ValueError("Local price dates differ from saved backtest")
    summaries, replayed = [], []
    source_blocks = source["blocks"].set_index("decision_idx")
    for number, row in original.iterrows():
        idx = int(row.decision_idx)
        checkpoint = output_dir / "checkpoints" / f"{idx}.json"
        if checkpoint.exists():
            cached = json.loads(checkpoint.read_text())
            if cached["identity"] != digest(identity) or digest(cached["payload"]) != cached["payload_hash"]:
                raise ValueError(f"Stale or corrupt execution checkpoint: {checkpoint}")
            payload = cached["payload"]
        else:
            part = grid[grid.decision_idx == idx].copy()
            baseline = part[part.is_baseline]
            if len(baseline) != 1 or not np.allclose(
                baseline[["H", "sigma", "mu"]].to_numpy(float)[0],
                [row.H, row.sigma, row.mu], atol=1e-10, rtol=1e-8,
            ):
                raise ValueError("07 baseline parameters differ from original backtest")
            block = logp[idx - (bank.cfg.signature_window or 0):int(row.end_idx)+1]
            baseline_replay = replay_grid(block, baseline, bank=bank, boundaries=selection.boundaries).iloc[0]
            if (baseline_replay.regime != row.regime or baseline_replay.action != row.action
                    or int(baseline_replay.tau_day) != row.tau_day
                    or not np.isclose(baseline_replay.reward, row.r_model, atol=REWARD_ATOL, rtol=1e-8)
                    or not np.isclose(block[-1]-block[0], row.r_buy_hold, atol=REWARD_ATOL, rtol=1e-8)):
                raise ValueError(f"Original sale/reward does not reproduce for {row.decision_date.date()}")
            points = replay_grid(block, part, bank=bank, boundaries=selection.boundaries)
            # Compare replays against the same local price representation, so
            # harmless rounding within REWARD_ATOL cannot create a false change.
            baseline_reward = float(baseline_replay.reward)
            points["delta_reward"] = points.reward - baseline_reward
            points["delta_day"] = points.tau_day - int(row.tau_day)
            reference = source_blocks.loc[idx]
            summary = dict(
                decision_idx=idx, decision_date=str(row.decision_date.date()),
                end_date=str(row.end_date.date()), H=float(row.H),
                H_low=float(reference.H_low), H_high=float(reference.H_high),
                baseline_outside_interval=bool(reference.baseline_outside_interval),
                reward_original=float(row.r_model),
                baseline_reward_reproduction_error=baseline_reward-float(row.r_model),
                **summarize_execution(points, int(row.tau_day), baseline_reward, row.regime),
            )
            # Dates are written once in each block summary and restored on load.
            point_data = points.drop(columns=["decision_date"]).to_dict("list")
            payload = dict(summary=summary, grid=point_data)
            atomic_json(checkpoint, dict(identity=digest(identity), payload=payload, payload_hash=digest(payload)))
        summaries.append(payload["summary"])
        points = pd.DataFrame(payload["grid"])
        points["decision_date"] = payload["summary"]["decision_date"]
        replayed.append(points)
        if progress:
            progress(number+1, len(original))
    blocks = pd.DataFrame(summaries)
    points = pd.concat(replayed, ignore_index=True)
    blocks["decade"] = pd.to_datetime(blocks.decision_date).dt.year // 10 * 10
    decades = blocks.groupby("decade").agg(
        blocks=("decision_idx", "size"), regime_changes=("regime_changes_on_grid", "sum"),
        sale_changes=("sale_changes_on_grid", "sum"),
        regime_changed_sale_unchanged=("regime_changed_sale_unchanged", "sum"),
        sale_change_share=("sale_changes_on_grid", "mean"),
        median_reward_range=("reward_range", "median"),
        median_max_abs_reward_change=("max_abs_reward_change", "median"),
    ).reset_index()
    for name, table in [("blocks.csv", blocks), ("grid.csv", points), ("by_decade.csv", decades)]:
        table.to_csv(output_dir / name, index=False)
    atomic_json(meta, dict(inputs=identity, complete=True, outputs={
        name: _sha(output_dir / name) for name in ("blocks.csv", "grid.csv", "by_decade.csv")},
        interpretation="Historical sensitivity, not loss relative to true H; no hindsight H selection"))
    return _load_tables(output_dir)
