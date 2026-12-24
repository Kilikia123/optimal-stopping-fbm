"""Candidate 4. Train rolling policies on synthetic fBm with a control variate.

One Gaussian sample and one set of drift-free signatures per (run, H).
The 03 bank and the market payoffs are never modified.
"""

from pathlib import Path

import iisignature
import numpy as np
from scipy.linalg import toeplitz
from threadpoolctl import threadpool_limits

from experiments.acceleration import drift_matrix
from experiments.policy import FixedPolicy
from infrastructure.identity import dependency_versions, digest
from infrastructure.storage import atomic_npz


def training_seed(h, run):
    return 72_126_000 + 1000 * int(run) + round(100 * h)


def _paths(h, run, cfg):
    """Same Cholesky convention and RandomState sequence as adapter.simulate_paths."""
    width = cfg.history_steps
    n = width + cfg.n_fine
    k = np.arange(n)
    covariance = ((k + 1.0) ** (2 * h) + abs(k - 1.0) ** (2 * h) - 2 * k ** (2 * h)) / 2
    factor = np.linalg.cholesky(toeplitz(covariance)) * cfg.n_fine ** (-h)
    z = np.random.RandomState(training_seed(h, run)).standard_normal((cfg.M_train, n))
    increments = z @ factor.T
    paths = np.column_stack((np.zeros(cfg.M_train), increments.cumsum(axis=1)))
    # E[dB_j | past] removes just the new innovation L_jj z_j.
    # This is used in the regression target, never in the features.
    predictable = z @ np.tril(factor, k=-1)[width:].T
    return paths, predictable


def _join_line(signature, dt, dx, degree, *, prepend):
    """Chen's product with the signature of one segment. Update high levels first."""
    delta = np.column_stack((np.full_like(dx, dt), dx))
    terms = [None, delta]
    for k in range(2, degree + 1):
        terms.append((terms[-1][:, :, None] * delta[:, None, :]).reshape(len(dx), -1) / k)
    for k in range(degree, 0, -1):
        level = signature[:, 2**k - 1 : 2 ** (k + 1) - 1]
        level += terms[k]
        for j in range(1, k):
            rest = signature[:, 2 ** (k - j) - 1 : 2 ** (k - j + 1) - 1]
            a, b = (terms[j], rest) if prepend else (rest, terms[j])
            level += (a[:, :, None] * b[:, None, :]).reshape(len(dx), -1)


def _backward_signatures(paths, cfg):
    """Slide to the preceding window by undoing its successor's last segment."""
    w, d = cfg.history_steps, cfg.n_exercise
    path = np.empty((len(paths), w + 1, 2))
    path[:, :, 0] = np.arange(w + 1) / d
    path[:, :, 1] = paths[:, d - 1 : d + w]
    sig = np.column_stack((np.ones(len(paths)), iisignature.sig(path, cfg.K)))
    yield d - 1, sig
    for j in range(d - 2, -1, -1):
        _join_line(sig, -1 / d, paths[:, j + w] - paths[:, j + w + 1], cfg.K, prepend=False)
        _join_line(sig, 1 / d, paths[:, j + 1] - paths[:, j], cfg.K, prepend=True)
        yield j, sig


def _ridge(features, transforms, target, penalty):
    """Fit one Ridge per drift in the common column space of the centered signatures."""
    mean = features.mean(axis=0)
    centered = features - mean
    eig, vectors = np.linalg.eigh(centered.T @ centered)
    # Fixed time coordinates give exact linear dependencies. Work in the
    # nonzero eigenspace and solve the small dual systems in one batch.
    keep = eig > eig[-1] * features.shape[1] * np.finfo(float).eps
    roots, vectors = np.sqrt(eig[keep]), vectors[:, keep]
    basis = centered @ (vectors / roots)
    design = (roots[:, None] * vectors.T) @ transforms.transpose(0, 2, 1)
    gram = design @ design.transpose(0, 2, 1)
    avg = target.mean(axis=0)
    projected = basis.T @ target
    weights = np.linalg.solve(gram + penalty * np.eye(len(roots)), projected.T[:, :, None])[:, :, 0]
    coef = np.einsum("mr,mrf->mf", weights, design)
    intercept = avg - np.einsum("mf,mf->m", coef, transforms @ mean)
    predicted = basis @ (projected - penalty * weights.T) + avg
    return coef, intercept, predicted


def fit_controls(h, mus, run, cfg):
    """Backward incremental rewards, from day D-1 through the day-zero decision."""
    if (
        cfg.method != "cholesky"
        or cfg.T != 1
        or not cfg.signature_window
        or cfg.n_fine != cfg.n_exercise
        or cfg.ridge <= 0
    ):
        raise ValueError("Для обучения нужны дневная сетка, T=1, окно, Cholesky и положительный Ridge")
    d = cfg.n_exercise
    mus = np.asarray(mus, dtype=float)
    paths, predictable = _paths(h, run, cfg)
    transforms = np.stack([drift_matrix(mu, cfg.K) for mu in mus])
    coef = np.empty((len(mus), d, cfg.sig_dim))
    intercept = np.empty((len(mus), d))
    target = np.zeros((cfg.M_train, len(mus)))
    for day, features in _backward_signatures(paths, cfg):
        target += predictable[:, day, None]
        target += mus[None, :] / d
        coef[:, day], intercept[:, day], gain = _ridge(features, transforms, target, cfg.ridge)
        target[gain <= 0] = 0.0
    return coef, intercept


def train_required(bank, nodes, runs, directory, progress=None):
    """Checkpoint only requested (H, mu) policies. Adding new dates reuses earlier fits."""
    cfg = bank.cfg
    by_h = {}
    for h, mu in sorted(set(nodes)):
        by_h.setdefault(float(h), []).append(float(mu))
    version = digest([bank.identity, "cv-rolling-v1", dependency_versions()])
    folder = Path(directory) / version
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(map(len, by_h.values())) * len(runs)
    completed = 0
    models = {run: {} for run in runs}
    with threadpool_limits(limits=1, user_api="blas"):
        for run in runs:
            for h, mus in by_h.items():
                filename = folder / f"run{run}_h{h}.npz"
                cached = {}
                if filename.exists():
                    with np.load(filename, allow_pickle=False) as data:
                        if data["identity"].item() != digest([version, run, h]):
                            raise ValueError(f"Несовместимый кэш регрессий {filename}")
                        cached = dict(
                            zip(
                                data["mus"],
                                zip(data["coef"], data["intercept"], strict=True),
                                strict=True,
                            )
                        )
                missing = [m for m in mus if m not in cached]
                if progress:
                    progress(completed, total, run, h, len(missing))
                if missing:
                    coeff, bias = fit_controls(h, missing, run, cfg)
                    cached.update(zip(missing, zip(coeff, bias, strict=True), strict=True))
                    atomic_npz(
                        filename,
                        dict(
                            identity=digest([version, run, h]),
                            mus=list(cached),
                            coef=[c for c, _ in cached.values()],
                            intercept=[b for _, b in cached.values()],
                        ),
                    )
                for m in mus:
                    c, b = cached[m]
                    if (
                        c.shape != (cfg.n_exercise, cfg.sig_dim)
                        or b.shape != (cfg.n_exercise,)
                        or not np.isfinite(c).all()
                        or not np.isfinite(b).all()
                    ):
                        raise ValueError(f"Повреждены коэффициенты {filename}")
                    models[run][h, m] = FixedPolicy(c, b, False, cfg.signature_window)
                completed += len(mus)
        if progress and total:
            progress(total, total, run, h, 0)
    return models
