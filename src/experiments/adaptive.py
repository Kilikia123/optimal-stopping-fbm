"""Select fixed per-H grids on an independent, resumable pilot sample."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from boundary_analysis.monotone import fit_monotone_boundaries
from boundary_analysis.relative import relative_boundaries
from experiments.configuration import _cfg, prepare_experiment
from experiments.statistics import load_experiment_statistics
from experiments.training import run_experiment
from experiments.acceleration import PathBank
from infrastructure.identity import dependency_versions, digest
from infrastructure.provenance import implementation_fingerprint
from infrastructure.storage import atomic_json


@dataclass(frozen=True)
class RangeSearchConfig:
    alphas: tuple = (0.01, 0.02, 0.05)
    confidence: float = 0.95
    initial_min: float = -4.0
    initial_max: float = 4.0
    pilot_step: float = 0.25
    expansion: float = 2.0
    limit: float = 64.0
    margin: float = 0.5
    dense_step: float = 0.01
    theory_h: tuple = (0.5, 0.90, 0.96, 0.98)
    theory_min: float = -2.5
    theory_max: float = 3.0

    def __post_init__(self):
        values = (
            self.initial_min,
            self.initial_max,
            self.pilot_step,
            self.expansion,
            self.limit,
            self.margin,
            self.dense_step,
            self.theory_min,
            self.theory_max,
        )
        if (
            not np.isfinite(values).all()
            or not 0 < self.confidence < 1
            or not self.alphas
            or len(set(self.alphas)) != len(self.alphas)
            or not all(0 < a < 1 for a in self.alphas)
            or not -self.limit <= self.initial_min < 0 < self.initial_max <= self.limit
            or min(self.pilot_step, self.expansion, self.dense_step, self.margin) <= 0
            or not self.theory_min < 0 < self.theory_max
        ):
            raise ValueError("Invalid adaptive range search settings")
        for value in (self.initial_min, self.initial_max, self.expansion, self.limit):
            if not np.isclose(value / self.pilot_step, round(value / self.pilot_step)):
                raise ValueError("Pilot bounds and expansion must be multiples of pilot_step")


def _grid(lower, upper, step):
    """Integer ticks avoid rounding inward at floating-point endpoints."""
    a = int(np.floor(round(lower / step, 9)))
    b = int(np.ceil(round(upper / step, 9)))
    return tuple(float(x) for x in np.round(np.arange(a, b + 1) * step, 10))


def expansion_sides(bounds, nodes):
    """Expand uncertified window endpoints, rejecting other failure statuses."""
    left = right = False
    for _, row in bounds.iterrows():
        for side in (1, 2):
            status = row[f"mu{side}_status"]
            if status in ("localized_grid", "analytic"):
                continue
            if status != "expand_window":
                raise ValueError(f"H={row.H}, alpha={row.alpha}, side={side}: {status}; inspect pilot diagnostics")
            group = nodes[nodes.H.eq(row.H)].sort_values("mu")
            family = nodes.attrs.get("family_size", len(nodes))
            confidence = nodes.attrs.get("confidence", 0.95)
            zero = group.loc[group.mu.eq(0)].iloc[0]
            factor = 2 if side == 1 else 4
            ref_half = float(t.isf((1 - confidence) / (factor * family), zero.n - 1) * zero.SE)
            if side == 1:
                half = t.isf((1 - confidence) / (factor * family), group.n.to_numpy() - 1) * group.SE.to_numpy()
            else:
                half = (
                    t.isf((1 - confidence) / (factor * family), group.paired_n.to_numpy() - 1)
                    * group.paired_SE.to_numpy()
                )
            residual = (group.V if side == 1 else group.paired_gain).to_numpy() - row.epsilon
            lower, upper = residual - half - row.alpha * ref_half, residual + half + row.alpha * ref_half
            if side == 1:
                need_left, need_right = bool(upper[0] > 0), bool(lower[-1] <= 0)
            else:
                need_left, need_right = bool(lower[0] <= 0), bool(upper[-1] > 0)
            # A point crossing alone is not enough: the confidence interval
            # must also be enclosed, e.g. 18.25 with its upper end at 19.5.
            if not need_left and not need_right:
                raise ValueError(f"H={row.H}, alpha={row.alpha}: unresolved pilot bands; inspect diagnostics")
            left, right = left or need_left, right or need_right
    return left, right


def grids_from_boundaries(frames, settings):
    """Envelope the confidence intervals at H and both immediate neighbours."""
    hs = frames[0].H.to_numpy()
    if not any(h == 0.5 for h in hs):
        raise ValueError("Adaptive boundaries require the H=0.5 anchor")
    for frame in frames:
        if not np.array_equal(frame.H, hs):
            raise ValueError("Pilot boundary H grids differ")
        for side in (1, 2):
            if (
                not frame[f"mu{side}_fit_status"].isin(["fitted", "analytic"]).all()
                or not np.isfinite(frame[[f"mu{side}_low", f"mu{side}_high"]]).all().all()
            ):
                raise ValueError("Pilot boundaries need finite localized intervals and feasible shape fits")
    grids = {}
    for i, h in enumerate(hs):
        neighbours = slice(max(0, i - 1), min(len(hs), i + 2))
        lower = min(f.iloc[neighbours].mu1_low.min() for f in frames) - settings.margin
        upper = max(f.iloc[neighbours].mu2_high.max() for f in frames) + settings.margin
        if any(np.isclose(h, value) for value in settings.theory_h):
            lower, upper = min(lower, settings.theory_min), max(upper, settings.theory_max)
        grids[float(h)] = _grid(min(lower, 0), max(upper, 0), settings.dense_step)
    return grids


def grid_summary(cfg, settings):
    return pd.DataFrame(
        [
            dict(
                H=h,
                mu_min=min(cfg.mu_values(h)),
                mu_max=max(cfg.mu_values(h)),
                mu_step=settings.dense_step,
                nodes=len(cfg.mu_values(h)),
            )
            for h in cfg.H_grid
        ]
    )


def prepare_adaptive_grid(
    cfg,
    output,
    *,
    pilot_seed,
    settings=RangeSearchConfig(),
    batch_size=2_000,
    M_validation=10_000,
    progress=None,
    engine="direct",
    n_workers=1,
):
    """Return (frozen main Config, summary), never train or test the main bank.

    The pilot declares the entire bounded search universe before sampling.
    selected_nodes lets each H grow without changing its identity or counting
    unobserved points as completed. Its bands use that fixed universe size.
    """
    if cfg.mu_grid_by_h is not None or pilot_seed == cfg.seed:
        raise ValueError("Provide an unselected main config and a distinct pilot_seed")
    if 0.5 not in cfg.H_grid:
        raise ValueError("Include H=0.5 in the main H grid")
    output = Path(output)
    pilot_cfg = cfg.replace(seed=pilot_seed, mu_grid=_grid(-settings.limit, settings.limit, settings.pilot_step))
    identity = dict(
        schema_version=1,
        engine=engine,
        n_workers=n_workers,
        main_config=cfg.to_dict(),
        pilot_config=pilot_cfg.to_dict(),
        settings=asdict(settings),
        batch_size=batch_size,
        M_validation=M_validation,
        implementation=implementation_fingerprint("training"),
        versions=dependency_versions(),
    )
    identity = json.loads(json.dumps(identity))
    output.mkdir(parents=True, exist_ok=True)
    spec_path = output / "search.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != identity:
        raise ValueError("Adaptive settings/source changed; use a new RUN_ID")
    if not spec_path.exists():
        atomic_json(spec_path, identity)
    frozen_path = output / "grid_selection.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if frozen["search_identity"] != digest(identity) or digest(frozen["config"]) != frozen["grid_hash"]:
            raise ValueError("Frozen grid identity mismatch")
        main_cfg = _cfg(frozen)
        return main_cfg, grid_summary(main_cfg, settings)

    pilot_dir = output / "pilot"
    pilot_manifest = prepare_experiment(
        pilot_dir, pilot_cfg, batch_size=batch_size, M_validation=M_validation, engine=engine, n_workers=n_workers
    )
    # Hash-generated role seeds are checked across both experiments, not merely
    # assumed independent because their base seeds differ.
    from experiments.configuration import experiment_seeds

    main_seeds = experiment_seeds(cfg)
    a = {s for roles in pilot_manifest["seeds"].values() for s in roles.values()}
    b = {s for roles in main_seeds.values() for s in roles.values()}
    if a & b:
        raise ValueError("Pilot and main seed streams overlap; choose another pilot_seed")

    raw_frames = []
    for h in cfg.H_grid:
        with PathBank() as bank:
            lower, upper = settings.initial_min, settings.initial_max
            expansions = 0
            while True:
                mus = _grid(lower, upper, settings.pilot_step)
                if progress:
                    progress(
                        dict(stage="range", H=h, lower=mus[0], upper=mus[-1], total=len(mus), expansions=expansions)
                    )
                run_experiment(
                    pilot_cfg,
                    pilot_dir,
                    batch_size=batch_size,
                    M_validation=M_validation,
                    collect_paired=True,
                    progress=progress,
                    engine=engine,
                    n_workers=n_workers,
                    _bank=bank,
                    selected_nodes=[(h, mu) for mu in mus],
                )
                _, saved = load_experiment_statistics(pilot_dir, confidence=settings.confidence, gain_mode="paired")
                nodes = saved[saved.H.eq(h) & saved.mu.isin(mus)].copy()
                nodes.attrs.update(
                    expected_H=[h],
                    expected_mu=list(mus),
                    expected_mu_by_h={h: mus},
                    family_size=pilot_manifest["family_size"],
                )
                bounds = pd.concat(
                    [
                        relative_boundaries(
                            nodes, T=cfg.T, alpha=alpha, confidence=settings.confidence, gain_mode="paired"
                        )
                        for alpha in settings.alphas
                    ],
                    ignore_index=True,
                )
                bounds.to_csv(output / f"pilot_boundaries_H{h:g}.csv", index=False)
                left, right = expansion_sides(bounds, nodes)
                if not left and not right:
                    if progress:
                        progress(dict(stage="range_done", H=h))
                    raw_frames.append(bounds)
                    break
                next_lower = max(-settings.limit, lower - settings.expansion) if left else lower
                next_upper = min(settings.limit, upper + settings.expansion) if right else upper
                if (left and next_lower == lower) or (right and next_upper == upper):
                    raise ValueError(f"H={h}: search reached +/-{settings.limit}; inspect pilot diagnostics")
                lower, upper = next_lower, next_upper
                expansions += 1
                if not progress:
                    print(f"Pilot H={h:g}: expand to [{lower:g}, {upper:g}] (only new nodes)", flush=True)

    raw = pd.concat(raw_frames, ignore_index=True)
    frames = []
    for alpha in settings.alphas:
        fitted = fit_monotone_boundaries(raw[raw.alpha.eq(alpha)].copy())
        fitted.to_csv(output / f"pilot_fitted_alpha{alpha:g}.csv", index=False)
        frames.append(fitted)
    grids = grids_from_boundaries(frames, settings)
    main_cfg = cfg.replace(mu_grid_by_h=grids)
    summary = grid_summary(main_cfg, settings)
    summary.to_csv(output / "grid_summary.csv", index=False)
    atomic_json(
        frozen_path,
        dict(
            search_identity=digest(identity),
            config=main_cfg.to_dict(),
            grid_hash=digest(main_cfg.to_dict()),
            pilot_identity=digest(pilot_manifest),
        ),
    )
    return main_cfg, summary
