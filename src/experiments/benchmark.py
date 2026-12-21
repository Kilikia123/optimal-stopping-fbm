"""Calibrate on independent paths; never use pilot or main test rewards for selection."""

import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import numpy as np
import pandas as pd
import psutil

import adapter
from boundary_analysis.relative import relative_boundaries
from experiments.acceleration import drift_matrix
from experiments.policy import rolling_signatures
from experiments.statistics import load_experiment_statistics
from experiments.training import run_experiment
from infrastructure.identity import dependency_versions, digest, node_key
from infrastructure.provenance import implementation_fingerprint
from infrastructure.storage import atomic_json


def worker_counts(cfg, validation):
    # Reserve space for the OS, worker imports, Ridge copies and the shared bank.
    size = 8 * cfg.n_exercise * cfg.sig_dim
    shared = (size + 8 * (cfg.history_steps + cfg.n_fine + 1)) * (cfg.M_train + cfg.M_test + validation)
    private = 384 * 2**20 + 2 * size * cfg.M_train
    available = int(psutil.virtual_memory().available * 0.75)
    limit = min(os.cpu_count() or 1, max(1, (available - shared) // private))
    return [w for w in (1, 2, 4, 8) if w <= limit]


def _signature_error(cfg):
    error = 0.0
    for h in cfg.H_grid:
        paths = adapter.simulate_paths(h, cfg.replace(M_train=16), cfg.seed)[0]
        base = rolling_signatures(adapter.drifted(paths, 0.0, cfg), cfg)
        for mu in cfg.mu_grid:
            expected = rolling_signatures(adapter.drifted(paths, mu, cfg), cfg)
            actual = base @ drift_matrix(mu, cfg.K).T
            error = max(error, float(np.max(np.abs(actual - expected))))
            if not np.allclose(actual, expected, atol=1e-9, rtol=1e-10):
                return error, False
    return error, True


def _measure(cfg, directory, engine, workers, batch, validation):
    # Sum of RSS is conservative: shared mappings may be counted in several processes.
    process = psutil.Process()
    peak = [0]
    done = Event()

    def sample():
        while not done.is_set():
            try:
                peak[0] = max(
                    peak[0],
                    process.memory_info().rss
                    + sum(psutil.Process(p.pid).memory_info().rss for p in mp.active_children()),
                )
            except (psutil.Error, OSError):
                peak[0] = max(peak[0], process.memory_info().rss)
            done.wait(0.1)

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    start = time.monotonic()
    try:
        run_experiment(
            cfg, directory, batch_size=batch, M_validation=validation, engine=engine, n_workers=workers, _trace=True
        )
    finally:
        done.set()
        sampler.join()
    return time.monotonic() - start, round(peak[0] / 2**20, 1)


def _compare(reference, candidate, alphas):
    manifest, a = load_experiment_statistics(reference, gain_mode="paired")
    _, b = load_experiment_statistics(candidate, gain_mode="paired")
    columns = ["H", "mu", "V", "SE", "p0", "validation_mean", "paired_gain", "paired_SE"]
    metrics = np.allclose(a[columns], b[columns], atol=1e-10, rtol=1e-10)
    bounds_ok = True
    for alpha in alphas:
        left, right = (
            relative_boundaries(frame, T=manifest["config"]["T"], alpha=alpha, gain_mode="paired") for frame in (a, b)
        )
        try:
            pd.testing.assert_frame_equal(left, right, check_exact=False, atol=1e-10, rtol=1e-10)
        except AssertionError:
            bounds_ok = False
    flips = 0
    prediction_error = coefficient_error = 0.0
    for row in a.itertuples():
        key = node_key(row.H, row.mu)
        with np.load(reference / f"{key}.npz") as baseline, np.load(candidate / f"{key}.npz") as actual:
            for field in baseline.files:
                x, y = baseline[field], actual[field]
                if field.startswith("prediction"):
                    prediction_error = max(prediction_error, float(np.max(np.abs(x - y))))
                else:
                    flips += int(np.count_nonzero(x != y))
        policies = [json.loads((d / "policies" / f"{key}.json").read_text())["policy"] for d in (reference, candidate)]
        for field in ("coefficients", "intercepts"):
            x, y = (np.asarray(p[field]) for p in policies)
            coefficient_error = max(coefficient_error, float(np.max(np.abs(x - y))))
    return dict(
        passed=bool(metrics and bounds_ok and not flips and prediction_error <= 1e-7),
        decision_changes=flips,
        max_prediction_error=prediction_error,
        max_coefficient_error=coefficient_error,
        statistics_match=bool(metrics),
        boundaries_match=bounds_ok,
    )


def select_execution(
    cfg,
    directory,
    *,
    engine="auto",
    n_workers="auto",
    benchmark=True,
    batch_size=2000,
    M_validation=10000,
    alphas=(0.01, 0.02, 0.05),
):
    """Return a persisted choice for this run, refusing silent changes on resume."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "execution.json"
    fingerprint = digest(
        [
            cfg.to_dict(),
            engine,
            n_workers,
            batch_size,
            M_validation,
            alphas,
            implementation_fingerprint("training"),
            dependency_versions(),
            Path(__file__).read_text(),
        ]
    )
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Настройки изменились. Задайте новый RUN_ID.")
        return saved["choice"]
    if engine not in ("auto", "direct", "cached", "projected"):
        raise ValueError("Unknown engine")
    counts = worker_counts(cfg, M_validation)
    if n_workers != "auto" and (type(n_workers) is not int or n_workers not in counts):
        raise ValueError(f"Доступные варианты N_WORKERS: {counts}")
    if not benchmark:
        if engine not in ("auto", "direct") or n_workers not in ("auto", 1):
            raise ValueError("Для нового ускоренного режима включите RUN_BENCHMARK")
        choice = dict(engine="direct", n_workers=1, baseline=None)
    else:
        engines = ["direct"]
        if cfg.signature_window:
            engines += ["cached", "projected"]
        if engine != "auto" and engine not in engines:
            raise ValueError("Cached signatures require rolling windows")
        with TemporaryDirectory(dir=directory) as work:
            choice = _calibrate(
                cfg,
                Path(work),
                directory / "benchmark.csv",
                engines,
                counts,
                engine,
                n_workers,
                batch_size,
                M_validation,
                alphas,
            )
    atomic_json(path, dict(fingerprint=fingerprint, choice=choice))
    return choice


def _calibrate(cfg, work, csv, engines, counts, engine, n_workers, batch, validation, alphas):
    # Near the first observed crossings and near zero, in addition to the extremes.
    check = cfg.replace(
        seed=714021,
        H_grid=(0.06, 0.2, 0.5, 0.8, 0.98),
        mu_grid_by_h=None,
        mu_grid=(-20.0, -18.25, -15.25, -10.0, -2.0, -0.01, 0.0, 0.01, 2.0, 10.0, 14.5, 17.5, 20.0),
        M_train=min(512, cfg.M_train),
        M_test=min(1024, cfg.M_test),
    )
    speed = cfg.replace(
        seed=714022, H_grid=(0.06,), mu_grid_by_h=None, mu_grid=(-20.0, -18.25, -2.0, 0.0, 0.01, 2.0, 17.5, 20.0)
    )
    error, signature_ok = _signature_error(check) if cfg.signature_window else (0.0, True)
    rows = []
    accepted = []
    for phase, sample, limit in (("check", check, min(256, validation)), ("speed", speed, validation)):
        reference = work / f"{phase}_direct_1"
        for name in engines:
            if phase == "speed" and name not in accepted:
                continue
            for workers in [1] if phase == "check" else counts:
                target = work / f"{phase}_{name}_{workers}"
                print(f"{phase} · {name} · процессов {workers} · пар {sample.node_count}", flush=True)
                row = dict(
                    phase=phase,
                    engine=name,
                    n_workers=workers,
                    pairs=sample.node_count,
                    signature_error=error,
                    passed=False,
                )
                try:
                    if name != "direct" and not signature_ok:
                        raise ValueError("Signature mismatch")
                    seconds, peak = _measure(sample, target, name, workers, batch, limit)
                    row.update(seconds=seconds, seconds_per_pair=seconds / sample.node_count, peak_rss_mib=peak)
                    if target == reference:
                        row.update(passed=True, decision_changes=0)
                    else:
                        row.update(_compare(reference, target, alphas))
                except Exception as exc:
                    if target == reference:
                        raise
                    row["error"] = str(exc)
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv, index=False)
                if phase == "check" and row["passed"]:
                    accepted.append(name)
    valid = [r for r in rows if r["phase"] == "speed" and r["passed"]]
    eligible = [r for r in valid if engine in ("auto", r["engine"]) and n_workers in ("auto", r["n_workers"])]
    if not eligible:
        raise ValueError("Запрошенный режим не прошёл проверку. См. benchmark.csv")
    best = min(eligible, key=lambda r: r["seconds"])
    return dict(engine=best["engine"], n_workers=best["n_workers"], baseline=valid[0]["seconds_per_pair"])
