"""Sensitivity of frozen regime choices to H, with causal bootstrap intervals."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from estimation.pipeline import estimate
from estimation.uncertainty import bootstrap_estimates, percentile_ci
from estimation.volatility import scale_volatility
from infrastructure.identity import dependency_versions, digest
from infrastructure.provenance import source_digest
from infrastructure.storage import atomic_json
from market.data import load_prices

REGIMES = ("cash", "policy", "hold")


def sensitivity_grid(est, low, high, boundaries, *, grid_size=101):
    """Hold daily drift/dispersion fixed; rescale sigma and mu for each H.

    Uniform grid shares are sensitivity measures, never probabilities. Extra
    reference points (the estimate and H=.5) are excluded from these shares.
    """
    if not 0 < low <= high < 1 or grid_size < 2:
        raise ValueError("Require 0 < low <= high < 1 and grid_size >= 2")
    base = np.linspace(low, high, grid_size)
    refs = [est.H] + ([0.5] if low <= 0.5 <= high else [])
    hs = np.unique(np.concatenate([base, refs]))
    sigma = scale_volatility(est.std_daily, hs, est.D)
    mu = est.a / sigma
    regimes = [boundaries.regime(float(h), float(m)) for h, m in zip(hs, mu)]
    grid = pd.DataFrame(dict(H=hs, sigma=sigma, mu=mu, regime=regimes))
    grid["in_interval"] = (hs >= low) & (hs <= high)
    grid["is_uniform"] = np.isin(hs, base)
    grid["is_baseline"] = hs == est.H
    grid["is_half"] = hs == 0.5
    return grid


def interpolation_flags(hs, boundary_frame):
    """Mark points at/between knots whose values were imputed or unconfirmed."""
    knots = boundary_frame.H.to_numpy(float)
    flags = np.zeros(len(hs), dtype=bool)
    for side in (1, 2):
        weak = np.zeros(len(knots), dtype=bool)
        for column in (f"mu{side}_imputed",):
            if column in boundary_frame:
                weak |= boundary_frame[column].to_numpy(bool)
        column = f"mu{side}_fit_status"
        if column in boundary_frame:
            weak |= boundary_frame[column].isin(["unavailable", "fitted_unconfirmed"]).to_numpy()
        for i, h in enumerate(hs):
            j = int(np.searchsorted(knots, h))
            if j < len(knots) and np.isclose(knots[j], h, rtol=0, atol=1e-12):
                flags[i] |= weak[j]
            else:
                flags[i] |= weak[max(0, j - 1)] or weak[min(j, len(knots) - 1)]
    return flags


def summarize_grid(grid, baseline):
    interval = grid[grid.in_interval]
    uniform = grid[grid.is_uniform]
    return dict(
        regime_baseline=baseline,
        changes_on_grid=bool(interval.regime.ne(baseline).any()),
        regimes_in_interval=" / ".join(r for r in REGIMES if interval.regime.eq(r).any()),
        same_regime_grid_share=float(uniform.regime.eq(baseline).mean()),
        **{f"grid_share_{r}": float(uniform.regime.eq(r).mean()) for r in REGIMES},
        touches_weak_boundaries=bool(interval.weak_boundary.any()),
    )


def run_hurst_sensitivity(
    empirical_dir, selection, prices_path, *, output_dir, n_boot=200, grid_size=101,
    confidence=0.95, seed=20261207, plots_only=False, progress=None,
):
    """Audit all saved blocks; checkpoint each block and reject stale caches.

    Nothing is fitted to realised block rewards. Saved rows and local prices
    must reproduce the frozen estimates and regimes. Future prices never enter
    the estimation or bootstrap. Existing backtest artifacts are read only.
    """
    if (not isinstance(n_boot, int) or n_boot < 20 or not isinstance(grid_size, int)
            or grid_size < 2 or not 0 < confidence < 1 or not isinstance(seed, int) or seed < 0):
        raise ValueError("Invalid bootstrap/grid/confidence/seed settings")
    empirical_dir, prices_path = Path(empirical_dir), Path(prices_path)
    source = empirical_dir / "blocks.csv"
    rows = pd.read_csv(source, parse_dates=["decision_date", "end_date"])
    if rows.empty:
        raise ValueError("No saved backtest blocks")
    boundary_path = Path(selection.boundaries.source)
    boundary_frame = pd.read_csv(boundary_path).sort_values("H").reset_index(drop=True)
    identity = dict(
        schema_version=1, blocks_hash=_sha(source), prices_hash=_sha(prices_path),
        boundary_hash=_sha(boundary_path), source_identity=selection.identity,
        candidate=selection.candidate.key, D=selection.D, n_boot=n_boot,
        grid_size=grid_size, confidence=confidence, seed=seed,
        implementation=digest([source_digest("tuning"), _sha(Path(__file__))]),
        versions=dependency_versions(),
    )
    folder = Path(output_dir)
    if folder.resolve() == empirical_dir.resolve():
        raise ValueError("Sensitivity output must be separate from the source backtest")
    meta = folder / "metadata.json"
    if meta.exists():
        if json.loads(meta.read_text())["inputs"] != identity:
            raise ValueError("Sensitivity inputs/settings changed; use another output directory or archive the previous hurst_sensitivity directory")
    elif plots_only:
        raise FileNotFoundError("No sensitivity calculation; set PLOTS_ONLY=False")
    else:
        atomic_json(meta, dict(inputs=identity, complete=False))
    if plots_only:
        saved = json.loads(meta.read_text())
        if not saved.get("complete"):
            raise ValueError("Sensitivity calculation is incomplete; resume with PLOTS_ONLY=False")
        for name, value in saved["outputs"].items():
            if _sha(folder / name) != value:
                raise ValueError(f"Sensitivity output changed: {name}")
        return _load_tables(folder)
    prices = load_prices(prices_path)
    logp = np.log(prices.to_numpy())
    clip = (float(boundary_frame.H.min()), float(boundary_frame.H.max()))
    windows, D = selection.windows, selection.D
    starts = rows.decision_idx.to_numpy(float)
    ends = rows.end_idx.to_numpy(float)
    if (not np.isfinite(starts).all() or not np.isfinite(ends).all()
            or (starts % 1 != 0).any() or (ends % 1 != 0).any()
            or (starts < windows.warmup).any() or (ends >= len(prices)).any()
            or not np.all(ends - starts == D) or not np.array_equal(starts[1:], ends[:-1])):
        raise ValueError("Require original consecutive D-day blocks and adequate past history")
    if (not np.array_equal(prices.index[starts.astype(int)].to_numpy(), rows.decision_date.to_numpy())
            or not np.array_equal(prices.index[ends.astype(int)].to_numpy(), rows.end_date.to_numpy())):
        raise ValueError("Local price dates differ from saved backtest")
    for column, value in [("window_H", windows.H), ("window_a", windows.drift),
                          ("window_sigma", windows.sigma), ("method", selection.candidate.method),
                          ("boundary_alpha", selection.candidate.alpha)]:
        if not rows[column].eq(value).all():
            raise ValueError(f"Saved backtest differs from frozen configuration: {column}")
    summaries, grids = [], []
    for number, row in rows.iterrows():
        idx = int(row.decision_idx)
        checkpoint = folder / "checkpoints" / f"{idx}.json"
        if checkpoint.exists():
            cached = json.loads(checkpoint.read_text())
            if cached["identity"] != digest(identity):
                raise ValueError(f"Stale checkpoint: {checkpoint}")
        else:
            est = estimate(logp[idx-windows.warmup:idx+1], D, selection.candidate.method,
                           windows=windows, clip=clip)
            if not np.allclose([est.H, est.a, est.sigma, est.mu],
                               [row.H, row.a, row.sigma, row.mu], atol=1e-10, rtol=1e-8):
                raise ValueError(f"Local estimates do not reproduce saved block {row.decision_date}")
            baseline = selection.boundaries.regime(est.H, est.mu)
            if baseline != row.regime:
                raise ValueError("Baseline regime differs from saved backtest")
            block_seed = int(np.random.SeedSequence([seed, idx]).generate_state(1)[0])
            samples = bootstrap_estimates(est, windows.warmup, n_boot=n_boot, seed=block_seed,
                                          windows=windows, clip=clip)
            low, high = percentile_ci(samples.H, confidence)
            grid = sensitivity_grid(est, low, high, selection.boundaries, grid_size=grid_size)
            grid["weak_boundary"] = interpolation_flags(grid.H.to_numpy(), boundary_frame)
            summary = dict(
                decision_idx=idx, decision_date=str(row.decision_date.date()),
                end_date=str(row.end_date.date()), H=est.H, H_low=low, H_high=high,
                H_width=high-low, includes_half=bool(low <= .5 <= high),
                baseline_outside_interval=bool(not low <= est.H <= high),
                a=est.a, std_daily=est.std_daily,
                **summarize_grid(grid, baseline),
            )
            cached = dict(identity=digest(identity), summary=summary, grid=grid.to_dict("list"))
            atomic_json(checkpoint, cached)
        summaries.append(cached["summary"])
        grid = pd.DataFrame(cached["grid"])
        grid.insert(0, "decision_idx", idx)
        grid.insert(1, "decision_date", cached["summary"]["decision_date"])
        grids.append(grid)
        if progress:
            progress(number + 1, len(rows))
    blocks = pd.DataFrame(summaries)
    grid = pd.concat(grids, ignore_index=True)
    blocks["decade"] = pd.to_datetime(blocks.decision_date).dt.year // 10 * 10
    decades = blocks.groupby("decade").agg(
        blocks=("decision_idx", "size"), changed=("changes_on_grid", "sum"),
        changed_share=("changes_on_grid", "mean"), median_H_width=("H_width", "median"),
        weak_boundary_blocks=("touches_weak_boundaries", "sum"),
    ).reset_index()
    for name, table in [("blocks.csv", blocks), ("grid.csv", grid), ("by_decade.csv", decades)]:
        table.to_csv(folder / name, index=False)
    atomic_json(meta, dict(inputs=identity, complete=True, outputs={
        name: _sha(folder / name) for name in ("blocks.csv", "grid.csv", "by_decade.csv")},
        interpretation="H sensitivity on a finite grid; shares are not probabilities; intervals conditional on fitted fBm"))
    return _load_tables(folder)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_tables(folder):
    return dict(
        blocks=pd.read_csv(folder / "blocks.csv", parse_dates=["decision_date", "end_date"]),
        grid=pd.read_csv(folder / "grid.csv", parse_dates=["decision_date"]),
        decades=pd.read_csv(folder / "by_decade.csv"), output=folder,
    )
