"""Fit backward Ridge policies, validate the initial decision and evaluate test paths."""

import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

import adapter
from experiments.acceleration import PathBank, drift_matrix, evaluate_projected
from experiments.configuration import prepare_experiment
from experiments.moments import Moments
from experiments.policy import FixedPolicy, hold_rewards, rolling_signatures
from experiments.statistics import _record, load_experiment
from infrastructure.identity import digest, node_key
from infrastructure.storage import atomic_json


def train_policy(B, mu, cfg, batch_size, *, base=None, matrix=None, diagnostics=None):
    """Fit continuation levels on prefixes or incremental gains on rolling windows."""
    features = np.empty((len(B), cfg.n_exercise, cfg.sig_dim))
    rolling = cfg.signature_window is not None
    payoff = B[:, cfg.history_steps + cfg.exercise_index]
    if rolling:
        payoff = payoff - B[:, cfg.history_steps : cfg.history_steps + 1]
    payoff = payoff + mu * cfg.exercise_times
    if rolling:
        payoff = np.column_stack((np.zeros(len(B)), payoff))
    for start in range(0, len(B), batch_size):
        end = min(start + batch_size, len(B))
        if base is not None:
            np.matmul(base[start:end], matrix.T, out=features[start:end])
            continue
        X = adapter.drifted(B[start:end], mu, cfg)
        if rolling:
            features[start:end] = rolling_signatures(X, cfg)
        else:
            features[start:end] = adapter.signatures(X, cfg)[:, cfg.exercise_index, :]
    value = payoff[:, -1].copy()
    n_rules = payoff.shape[1] - 1
    coefficients = np.empty((n_rules, cfg.sig_dim))
    intercepts = np.empty(n_rules)
    with adapter.silenced():
        for j in reversed(range(n_rules)):
            target = value - payoff[:, j] if rolling else value
            model = Ridge(alpha=cfg.ridge).fit(features[:, j, :], target)
            coefficients[j], intercepts[j] = model.coef_, model.intercept_
            prediction = model.predict(features[:, j, :])
            stop = prediction <= (0 if rolling else payoff[:, j])
            if diagnostics is not None:
                diagnostics[f"decision_{j}"] = stop
                diagnostics[f"prediction_{j}"] = prediction[:128]
            value[stop] = payoff[stop, j]
    return FixedPolicy(coefficients, intercepts, False, cfg.signature_window)


def run_experiment(
    cfg,
    run_dir,
    *,
    batch_size=2_000,
    M_validation=10_000,
    progress=None,
    collect_paired=True,
    selected_nodes=None,
    engine="direct",
    n_workers=1,
    _bank=None,
    _trace=False,
):
    if not isinstance(collect_paired, bool):
        raise ValueError("collect_paired must be boolean")
    # A pilot can visit an increasing subset of a fixed, declared universe.
    # Its manifest and checkpoint identity never change when the window expands.
    selected = None if selected_nodes is None else set(selected_nodes)
    if selected is not None and (
        not selected or any(h not in cfg.H_grid or mu not in cfg.mu_values(h) for h, mu in selected)
    ):
        raise ValueError("selected_nodes must be a nonempty subset of the declared grid")
    directory = Path(run_dir)
    manifest = prepare_experiment(
        directory, cfg, batch_size=batch_size, M_validation=M_validation, engine=engine, n_workers=n_workers
    )
    identity = digest(manifest)
    for h in cfg.H_grid:
        pending = []
        for mu in cfg.mu_values(h):
            if selected is not None and (h, mu) not in selected:
                continue
            key = node_key(h, mu)
            path = directory / "states" / f"{key}.json"
            state = json.loads(path.read_text()) if path.exists() else None
            if state is not None and state["identity"] != identity:
                raise ValueError("Checkpoint belongs to a different experiment")
            if (
                state is None
                or state["moments"]["n"] != cfg.M_test
                or not (directory / "nodes" / f"{key}.json").exists()
            ):
                pending.append((mu, key, state))
        if not pending:
            continue
        settings = (
            cfg,
            directory,
            h,
            identity,
            manifest["execution"],
            manifest["seeds"][str(float(h))],
            manifest["family_size"],
            collect_paired,
            _trace,
        )
        with nullcontext(_bank) if _bank is not None else PathBank() as bank:
            bank.run(pending, settings, progress)
    if _bank is None:
        return load_experiment(directory, epsilon=None)


def _run_node(
    item, bank, cfg, directory, h, identity, execution, seeds, family_size, collect_paired, trace, *, progress
):
    mu, key, state = item
    batch_size = execution["batch_size"]
    B_train, B_validation, B_test = bank["train"], bank["validation"], bank["test"]
    matrix = drift_matrix(mu, cfg.K) if execution["engine"] != "direct" else None
    diagnostics = {} if trace else None

    def evaluate(role, start, end):
        paths = bank[role][start:end]
        if matrix is None:
            rewards, days = policy.evaluate(paths, mu, cfg)
        else:
            rewards, days = evaluate_projected(policy, bank[role + "_base"][start:end], paths, mu, cfg, matrix)
        if trace:
            diagnostics[f"{role}_{start}"] = days
        return rewards, days

    policy_path = directory / "policies" / f"{key}.json"
    if policy_path.exists():
        artifact = json.loads(policy_path.read_text())
        if artifact["identity"] != identity:
            raise ValueError("Policy belongs to a different experiment")
        policy = FixedPolicy.from_dict(artifact["policy"])
    else:
        if progress:
            progress({"stage": "training", "H": h, "mu": mu})
        policy = train_policy(
            B_train, mu, cfg, batch_size, base=bank.get("train_base"), matrix=matrix, diagnostics=diagnostics
        )
        validation = Moments()
        for start in range(0, len(B_validation), batch_size):
            validation.add(evaluate("validation", start, start + batch_size)[0])
        if cfg.signature_window is None:
            policy.stopped_at_zero = validation.mean <= 0
        artifact = {
            "identity": identity,
            "H": h,
            "mu": mu,
            "policy": policy.to_dict(),
            "validation_mean": validation.mean,
        }
        atomic_json(policy_path, artifact)
    moments = Moments(**state["moments"]) if state else Moments()
    zero_count = state.get("zero_count", 0) if state else 0
    # Legacy partial checkpoints cannot acquire missing paired history
    # without replay. Finish those with their original statistics.
    paired = collect_paired and (state is None or "paired_moments" in state or moments.n == 0)
    if state and "paired_moments" in state and not collect_paired:
        raise ValueError("Resume this paired test with collect_paired=True")
    gains = Moments(**state["paired_moments"]) if state and "paired_moments" in state else Moments()
    if paired and gains.n != moments.n:
        raise ValueError("Paired and reward checkpoint counts differ")
    if moments.n > cfg.M_test or (moments.n != cfg.M_test and moments.n % batch_size):
        raise ValueError("Invalid test checkpoint")
    if progress:
        progress({"stage": "testing", "H": h, "mu": mu, "n": moments.n})
    for start in range(moments.n, cfg.M_test, batch_size):
        end = min(start + batch_size, cfg.M_test)
        if policy.stopped_at_zero:
            rewards = np.zeros(end - start)
            zero_count += end - start
        else:
            rewards, days = evaluate("test", start, end)
            zero_count += int(np.count_nonzero(days == 0))
        moments.add(rewards)
        if paired:
            gains.add(rewards - hold_rewards(B_test[start:end], mu, cfg))
        paired_fields = {"paired_moments": asdict(gains)} if paired else {}
        atomic_json(
            directory / "states" / f"{key}.json",
            {
                "identity": identity,
                "H": h,
                "mu": mu,
                "moments": asdict(moments),
                "zero_count": zero_count,
                "stopped_at_zero": policy.stopped_at_zero,
                "validation_mean": artifact["validation_mean"],
                **paired_fields,
            },
        )
        if progress:
            progress({"stage": "test", "H": h, "mu": mu, "n": moments.n})
    record = _record(
        h, mu, moments, policy.stopped_at_zero, artifact["validation_mean"], cfg, {"family_size": family_size}
    )
    if trace:
        np.savez(directory / f"{key}.npz", **diagnostics)
    record["p0"] = zero_count / moments.n
    atomic_json(directory / "nodes" / f"{key}.json", record)
    if progress:
        progress({"stage": "node", **record})
