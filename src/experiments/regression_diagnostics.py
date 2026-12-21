"""Independent diagnostics of saved continuation regressions, without fitting.

Targets always skip the current exercise date and then follow the frozen suffix
policy. They estimate that policy's continuation value, not the true optimum.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.stats import t as student_t

import adapter
from experiments.policy_bank import PolicyBank
from infrastructure.identity import dependency_versions, digest, node_key
from infrastructure.provenance import source_digest
from infrastructure.storage import atomic_json


@dataclass(frozen=True)
class RegressionDiagnosticConfig:
    H_values: tuple = (.30, .48, .50, .52, .70)
    mu_values: tuple = (-.5, 0., .5)
    n_test: int = 20_000
    n_outer: int = 32
    n_inner: int = 512
    dates: tuple = (1, 5, 10, 15, 20)
    batch_size: int = 2000
    bins: int = 10
    confidence: float = .95
    seed: int = 20261208

    def __post_init__(self):
        for name in ('n_test', 'n_outer', 'n_inner', 'batch_size', 'bins'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (2 if name in ('n_test', 'n_inner') else 1):
                raise ValueError(f'Invalid {name}')
        if (not self.H_values or len(set(self.H_values)) != len(self.H_values)
                or not all(np.isfinite(h) and 0 < h < 1 for h in self.H_values)
                or not self.mu_values or len(set(self.mu_values)) != len(self.mu_values)
                or not np.isfinite(self.mu_values).all() or 0. not in self.mu_values
                or not self.dates or len(set(self.dates)) != len(self.dates)
                or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.dates)
                or not 0 < self.confidence < 1
                or isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0):
            raise ValueError('Invalid nodes, dates, confidence or seed; mu_values must include zero')


class GaussianFBM:
    """Marginal/conditional draws on cfg.times, with X(0)=0 and known drift.

    Conditioning uses the block structure of a causal Cholesky factor. All past
    innovations are recovered from the complete observed prefix; future
    innovations remain independent standard normals. No covariance jitter is
    introduced and no independent fBm is restarted at the conditioning date.
    """

    def __init__(self, cfg, H):
        if not 0 < H < 1:
            raise ValueError('Require 0 < H < 1')
        self.times = cfg.times
        times = self.times[1:]
        self.covariance = .5 * (times[:, None] ** (2*H) + times[None, :] ** (2*H)
                                - np.abs(times[:, None]-times[None, :]) ** (2*H))
        self.factor = np.linalg.cholesky(self.covariance)

    def draw(self, n, mu, rng):
        B = np.zeros((n, len(self.times)))
        B[:, 1:] = rng.standard_normal((n, len(self.times)-1)) @ self.factor.T
        return B + mu * self.times

    def conditional_distribution(self, prefix, mu):
        prefix = np.asarray(prefix, dtype=float)
        k = len(prefix)-1
        if (prefix.ndim != 1 or k < 1 or k >= len(self.times)-1
                or not np.isfinite(prefix).all() or abs(prefix[0]) > 1e-12):
            raise ValueError('Require a finite observed prefix starting at zero, before maturity')
        past_noise = prefix[1:] - mu*self.times[1:k+1]
        innovations = solve_triangular(self.factor[:k, :k], past_noise, lower=True)
        mean = mu*self.times[k+1:] + self.factor[k:, :k] @ innovations
        return mean, self.factor[k:, k:]

    def conditional_draw(self, prefix, mu, n, rng):
        mean, factor = self.conditional_distribution(prefix, mu)
        paths = np.empty((n, len(self.times)))
        paths[:, :len(prefix)] = prefix
        paths[:, len(prefix):] = mean + rng.standard_normal((n, len(mean))) @ factor.T
        return paths


def policy_trace(X, policy, cfg):
    """Predictions, realised suffix targets and actual survival to each date.

    targets[:, j] is the reward from starting at date j+1, even if the current
    rule would stop at j. The fixed t=0 flag affects survival, not the internal
    predictions/targets. The terminal date has no fitted regression.
    """
    X = np.asarray(X, dtype=float)
    if (X.ndim != 2 or X.shape[1] != cfg.n_fine+1 or not np.isfinite(X).all()
            or policy.coefficients.shape != (cfg.n_exercise-1, cfg.sig_dim)
            or policy.intercepts.shape != (cfg.n_exercise-1,)):
        raise ValueError('Path or policy shape differs from configuration')
    payoff = X[:, cfg.exercise_index]
    signatures = adapter.signatures(X, cfg)[:, cfg.exercise_index[:-1], :]
    prediction = np.einsum('mjd,jd->mj', signatures, policy.coefficients) + policy.intercepts
    stop = prediction <= payoff[:, :-1]
    target = np.empty_like(prediction)
    suffix = payoff[:, -1].copy()
    for j in reversed(range(cfg.n_exercise-1)):
        target[:, j] = suffix
        suffix = np.where(stop[:, j], payoff[:, j], suffix)
    active = np.empty_like(stop)
    alive = np.full(len(X), not policy.stopped_at_zero)
    for j in range(cfg.n_exercise-1):
        active[:, j] = alive
        alive = alive & ~stop[:, j]
    forced_stops = np.column_stack([stop, np.ones(len(X), dtype=bool)]).argmax(axis=1)
    return dict(prediction=prediction, target=target, payoff=payoff[:, :-1],
                active=active, stop_index=forced_stops)


def regression_metrics(prediction, target):
    """Metrics for gains (continuation minus current reward); zero is baseline."""
    prediction, target = np.asarray(prediction), np.asarray(target)
    n = len(target)
    if n == 0:
        return dict(n=0, bias=np.nan, bias_se=np.nan, rmse=np.nan, mae=np.nan,
                    r2=np.nan, zero_rmse=np.nan, pred_mean=np.nan, target_mean=np.nan)
    residual = prediction-target
    denominator = np.sum((target-target.mean())**2)
    return dict(n=n, bias=float(residual.mean()),
                bias_se=float(residual.std(ddof=1)/np.sqrt(n)) if n > 1 else np.nan,
                rmse=float(np.sqrt(np.mean(residual**2))), mae=float(np.abs(residual).mean()),
                r2=float(1-np.sum(residual**2)/denominator) if denominator > 0 else np.nan,
                zero_rmse=float(np.sqrt(np.mean(target**2))),
                pred_mean=float(prediction.mean()), target_mean=float(target.mean()))


def _calibration(prediction, target, bins):
    if not len(target):
        return []
    frame = pd.DataFrame(dict(prediction=prediction, target=target))
    frame['bin'] = pd.qcut(frame.prediction.rank(method='first'), min(bins, len(frame)), labels=False)
    result = []
    for index, group in frame.groupby('bin'):
        n = len(group)
        result.append(dict(bin=int(index), n=n, pred_mean=float(group.prediction.mean()),
                           target_mean=float(group.target.mean()),
                           target_se=float(group.target.std(ddof=1)/np.sqrt(n)) if n > 1 else np.nan))
    return result


def evaluate_node(policy, cfg, H, mu, settings, seed):
    """Independent quick evaluation at every fitted exercise date."""
    generator = GaussianFBM(cfg, H)
    rng = np.random.default_rng(seed)
    predictions, targets, surviving = [], [], []
    for start in range(0, settings.n_test, settings.batch_size):
        n = min(settings.batch_size, settings.n_test-start)
        trace = policy_trace(generator.draw(n, mu, rng), policy, cfg)
        predictions.append(trace['prediction']-trace['payoff'])
        targets.append(trace['target']-trace['payoff'])
        surviving.append(trace['active'])
    predictions, targets, surviving = map(np.concatenate, (predictions, targets, surviving))
    metrics, calibration = [], []
    for j in range(cfg.n_exercise-1):
        for view in ('all', 'active'):
            mask = np.ones(settings.n_test, dtype=bool) if view == 'all' else surviving[:, j]
            pred, target = predictions[mask, j], targets[mask, j]
            common = dict(H=float(H), mu=float(mu), date=j+1, time=float(cfg.exercise_times[j]),
                          view=view, stopped_at_zero=bool(policy.stopped_at_zero))
            metrics.append(dict(**common, **regression_metrics(pred, target)))
            calibration.extend(dict(**common, **row) for row in _calibration(pred, target, settings.bins))
    return dict(metrics=_records(pd.DataFrame(metrics)), calibration=_records(pd.DataFrame(calibration)))


def conditional_check(prefix, policy, cfg, generator, mu, date, settings, seed):
    """Monte Carlo expectation of the frozen suffix after skipping current sale."""
    j = date-1
    k = int(cfg.exercise_index[j])
    prefix = np.asarray(prefix, dtype=float)
    if len(prefix) != k+1:
        raise ValueError('Prefix must end at the selected exercise date')
    # Features at k depend only on the prefix. This constant padding is never
    # used to evaluate a future action; only the prediction at k is retained.
    probe = np.full((1, cfg.n_fine+1), prefix[-1])
    probe[0, :k+1] = prefix
    predicted = float(policy_trace(probe, policy, cfg)['prediction'][0, j])
    rng = np.random.default_rng(seed)
    rewards = []
    for start in range(0, settings.n_inner, settings.batch_size):
        n = min(settings.batch_size, settings.n_inner-start)
        paths = generator.conditional_draw(prefix, mu, n, rng)
        rewards.append(policy_trace(paths, policy, cfg)['target'][:, j])
    rewards = np.concatenate(rewards)
    payoff = float(prefix[-1])
    expected = float(rewards.mean())
    se = float(rewards.std(ddof=1)/np.sqrt(len(rewards)))
    half = float(student_t.ppf((1+settings.confidence)/2, len(rewards)-1)*se)
    gain = expected-payoff
    low, high = gain-half, gain+half
    reference = 'continue' if low > 0 else 'stop' if high < 0 else 'unresolved'
    action = 'stop' if predicted <= payoff else 'continue'
    return dict(
        payoff=payoff, prediction=predicted, conditional_mean=expected, conditional_se=se,
        predicted_gain=predicted-payoff, reference_gain=gain, gain_low=low, gain_high=high,
        prediction_error=predicted-expected, regression_action=action,
        reference_action=reference, resolved=reference != 'unresolved',
        disagreement_resolved=(action != reference) if reference != 'unresolved' else None,
    )


def _records(frame):
    """JSON checkpoints use null for unavailable statistics, never NaN."""
    return frame.astype(object).where(pd.notna(frame), None).to_dict('records')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _checkpoint(path, identity, compute):
    if path.exists():
        cached = json.loads(path.read_text())
        if cached['identity'] != identity or digest(cached['payload']) != cached['payload_hash']:
            raise ValueError(f'Incompatible or corrupt diagnostic checkpoint: {path}')
        return cached['payload']
    payload = compute()
    atomic_json(path, dict(identity=identity, payload=payload, payload_hash=digest(payload)))
    return payload


def _seeds(bank, settings, nodes):
    used = {value for roles in bank.manifest.get('seeds', {}).values() for value in roles.values()}
    result = {}
    def allocate(key):
        seed = int(digest(['regression-diagnostics-v1', settings.seed, key])[:8], 16)
        while seed in used:
            seed = (seed+1) % 2**32
        used.add(seed)
        result[key] = seed
    for h, mu in nodes:
        allocate(f'quick:{node_key(h, mu)}')
    for h, mu in nodes:
        if mu == 0:
            allocate(f'outer:{node_key(h, mu)}')
            for date in settings.dates:
                for history in range(settings.n_outer):
                    allocate(f'inner:{node_key(h, mu)}:{date}:{history}')
    return result


def _conditional_summary(frame):
    columns = ['H', 'mu', 'date', 'view', 'n', 'resolved', 'unresolved',
               'disagreements', 'resolved_disagreement_share', 'bias', 'rmse', 'mean_mc_se']
    result = []
    for (h, mu, date), group in frame.groupby(['H', 'mu', 'date']):
        for view in ('all', 'active'):
            subset = group if view == 'all' else group[group.active]
            resolved = subset[subset.resolved]
            disagreements = int(resolved.disagreement_resolved.fillna(False).astype(bool).sum())
            error = subset.prediction_error
            result.append(dict(H=h, mu=mu, date=date, view=view, n=len(subset),
                               resolved=len(resolved), unresolved=len(subset)-len(resolved),
                               disagreements=disagreements,
                               resolved_disagreement_share=disagreements/len(resolved) if len(resolved) else np.nan,
                               bias=float(error.mean()) if len(subset) else np.nan,
                               rmse=float(np.sqrt(np.mean(error**2))) if len(subset) else np.nan,
                               mean_mc_se=float(subset.conditional_se.mean()) if len(subset) else np.nan))
    return pd.DataFrame(result, columns=columns)


def _read_results(folder):
    names = ('metrics', 'calibration', 'conditional', 'conditional_summary')
    return dict(**{name: pd.read_csv(folder / f'{name}.csv') for name in names}, output=folder)


def run_regression_diagnostics(run_dir, output_dir, *, settings=None, plots_only=False, progress=None):
    """Read frozen coefficients; generate only new diagnostics under known parameters.

    No training/validation/tuning artifacts are written. Output identity includes
    selected policy files, source implementation, settings and independent seeds.
    """
    settings = RegressionDiagnosticConfig() if settings is None else settings
    bank = PolicyBank(run_dir)
    cfg = bank.cfg
    output = Path(output_dir)
    if output.resolve() == bank.run_dir.resolve() or bank.run_dir.resolve() in output.resolve().parents:
        raise ValueError('Diagnostic output must be outside the source policy bank')
    if any(date >= cfg.n_exercise for date in settings.dates):
        raise ValueError('Diagnostic dates must be fitted dates before the forced final sale')
    if cfg.n_exercise < 2:
        raise ValueError('The bank has no fitted continuation regressions')
    nodes = []
    policies, hashes = {}, []
    for h in settings.H_values:
        for mu in settings.mu_values:
            actual = bank.policy_node(h, mu)
            if not np.allclose(actual, [h, mu], atol=1e-12, rtol=0):
                raise ValueError(f'Require exact trained node H={h}, mu={mu}; nearest is {actual}')
            nodes.append(actual)
            policies[actual] = bank.policy(*actual)
            hashes.append([*actual, _sha(bank.run_dir / 'policies' / f'{node_key(*actual)}.json')])
    seeds = _seeds(bank, settings, nodes)
    inputs = dict(
        schema_version=1, bank_identity=bank.identity, policies=hashes,
        settings=asdict(settings), seeds=seeds, python=platform.python_version(),
        versions=dependency_versions(),
        implementation=digest([source_digest('training'), _sha(Path(__file__)),
                               _sha(Path(__file__).with_name('policy_bank.py'))]),
    )
    inputs = json.loads(json.dumps(inputs))
    identity = digest(inputs)
    meta = output / 'metadata.json'
    if meta.exists():
        if json.loads(meta.read_text())['inputs'] != inputs:
            raise ValueError('Diagnostic settings, implementation or policies changed; use a new DIAGNOSTIC_ID')
    elif plots_only:
        raise FileNotFoundError('Нет результатов 09: сначала выполните с PLOTS_ONLY=False')
    else:
        atomic_json(meta, dict(inputs=inputs, complete=False))
    if plots_only:
        saved = json.loads(meta.read_text())
        if not saved.get('complete'):
            raise ValueError('Диагностика не завершена: продолжите с PLOTS_ONLY=False')
        for name, value in saved['outputs'].items():
            if _sha(output / name) != value:
                raise ValueError(f'Diagnostic output changed: {name}')
        return _read_results(output)
    metrics, calibration, conditional = [], [], []
    done = 0
    total = len(nodes) + len(settings.H_values)*len(settings.dates)*settings.n_outer
    def advance():
        nonlocal done
        done += 1
        if progress:
            progress(done, total)
    for h, mu in nodes:
        key = node_key(h, mu)
        payload = _checkpoint(output / 'checkpoints' / f'quick_{key}.json', identity,
                              lambda: evaluate_node(policies[h, mu], cfg, h, mu, settings, seeds[f'quick:{key}']))
        metrics.extend(payload['metrics'])
        calibration.extend(payload['calibration'])
        advance()
    for h, mu in nodes:
        if mu != 0:
            continue
        key = node_key(h, mu)
        policy = policies[h, mu]
        generator = GaussianFBM(cfg, h)
        outer = generator.draw(settings.n_outer, mu, np.random.default_rng(seeds[f'outer:{key}']))
        outer_trace = policy_trace(outer, policy, cfg)
        for date in settings.dates:
            j = date-1
            k = int(cfg.exercise_index[j])
            for history in range(settings.n_outer):
                def compute():
                    record = conditional_check(outer[history, :k+1], policy, cfg, generator, mu,
                                               date, settings, seeds[f'inner:{key}:{date}:{history}'])
                    analytic = (mu*(cfg.T-cfg.exercise_times[j])
                                if np.isclose(h, .5, atol=1e-12) and date == cfg.n_exercise-1 else None)
                    return dict(
                        H=h, mu=mu, date=date, time=float(cfg.exercise_times[j]), history=history,
                        active=bool(outer_trace['active'][history, j]),
                        stopped_at_zero=bool(policy.stopped_at_zero), analytic_last_gain=analytic,
                        **record,
                    )
                payload = _checkpoint(output / 'checkpoints' / f'conditional_{key}_{date}_{history}.json',
                                      identity, compute)
                conditional.append(payload)
                advance()
    tables = dict(metrics=pd.DataFrame(metrics), calibration=pd.DataFrame(calibration),
                  conditional=pd.DataFrame(conditional))
    tables['conditional_summary'] = _conditional_summary(tables['conditional'])
    for name, frame in tables.items():
        frame.to_csv(output / f'{name}.csv', index=False)
    atomic_json(meta, dict(inputs=inputs, complete=True, outputs={
        f'{name}.csv': _sha(output / f'{name}.csv') for name in tables},
        interpretation='Continuation of a saved suffix policy, not the true optimum; known parameters; normalised reward units'))
    return _read_results(output)
