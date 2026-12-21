"""Saved stopping rules: exercise decisions, serialisation and legacy reconstruction."""

from dataclasses import dataclass

import iisignature
import numpy as np

import adapter


def rolling_signatures(X, cfg):
    """Local (time, price) signatures at days 0..D-1, including both endpoints."""
    width = cfg.history_steps
    step = cfg.n_fine // cfg.n_exercise
    if not width or X.ndim != 2 or X.shape[1] != width + cfg.n_fine + 1:
        raise ValueError("Expected complete prehistory and trading block")
    features = np.ones((len(X), cfg.n_exercise, cfg.sig_dim))
    # Only the final signature of each window is needed. Reuse a single batch buffer.
    path = np.empty((len(X), width + 1, 2))
    path[:, :, 0] = np.arange(width + 1) * (cfg.T / cfg.n_fine)
    for day in range(cfg.n_exercise):
        begin = day * step
        path[:, :, 1] = X[:, begin:begin + width + 1]
        features[:, day, 1:] = iisignature.sig(path, cfg.K)
    return features


def hold_rewards(B, mu, cfg):
    return B[:, -1] - B[:, cfg.history_steps] + mu * cfg.T


@dataclass
class FixedPolicy:
    coefficients: np.ndarray
    intercepts: np.ndarray
    stopped_at_zero: bool
    signature_window: int | None = None

    def decide(self, X, cfg):
        """Exercise-date index 0..n_exercise-1 chosen by the rule on each path.

        X is the observed normalised path mu*t + B^H_t on the fine grid, shape
        (M, n_fine+1). The rule stops at the first date where the fitted
        continuation value does not exceed the payoff; the last date is forced.
        For rolling policies X includes prehistory and -1 denotes a day-zero stop.
        The legacy unconditional flag is applied by the caller.
        """
        X = np.asarray(X, dtype=float)
        if self.signature_window != cfg.signature_window:
            raise ValueError("Policy and configuration use different signature windows")
        if self.signature_window is not None:
            if (self.coefficients.shape != (cfg.n_exercise, cfg.sig_dim)
                    or self.intercepts.shape != (cfg.n_exercise,)):
                raise ValueError("Invalid rolling policy shape")
            features = rolling_signatures(X, cfg)
            gain = np.einsum("mjd,jd->mj", features, self.coefficients) + self.intercepts
            stop = gain <= 0
            return np.where(stop.any(axis=1), stop.argmax(axis=1), cfg.n_exercise) - 1
        if X.ndim != 2 or X.shape[1] != cfg.n_fine + 1:
            raise ValueError(f"X must have shape (M, {cfg.n_fine + 1})")
        if self.coefficients.shape != (cfg.n_exercise - 1, cfg.sig_dim):
            raise ValueError("Policy shape does not match the configuration")
        sig = adapter.signatures(X, cfg)
        index = np.full(len(X), cfg.n_exercise - 1, dtype=int)
        active = np.ones(len(X), dtype=bool)
        for j in range(cfg.n_exercise - 1):
            k = cfg.exercise_index[j]
            continuation = sig[:, k, :] @ self.coefficients[j] + self.intercepts[j]
            stop = active & (continuation <= X[:, k])
            index[stop] = j
            active[stop] = False
        return index

    def rewards(self, B, mu, cfg):
        return self.evaluate(B, mu, cfg)[0]

    def evaluate(self, B, mu, cfg):
        """Return pathwise rewards and exercise days, including day zero."""
        if self.stopped_at_zero:
            return np.zeros(len(B)), np.zeros(len(B), dtype=int)
        X = adapter.drifted(B, mu, cfg)
        days = self.decide(X, cfg) + 1
        columns = cfg.history_steps + days * (cfg.n_fine // cfg.n_exercise)
        return X[np.arange(len(B)), columns], days

    def to_dict(self):
        return {
            **({"signature_window": self.signature_window} if self.signature_window else {}),
            "coefficients": self.coefficients.tolist(),
            "intercepts": self.intercepts.tolist(),
            "stopped_at_zero": self.stopped_at_zero,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            np.asarray(d["coefficients"]), np.asarray(d["intercepts"]), bool(d["stopped_at_zero"]),
            d.get("signature_window"),
        )


def restore_policy(row, cfg, paths):
    """Reproduce the legacy fit; freeze its old t=0 choice before a fresh test."""
    mu = row["mu"]
    train = adapter.drifted(paths["B_train"], mu, cfg)
    test = adapter.drifted(paths["B_test"], mu, cfg)
    sig_train, sig_test = adapter.signatures(train, cfg), adapter.signatures(test, cfg)
    # Vendor may mutate the terminal payoff column; do not mutate source paths.
    raw, _, regressions = adapter.longstaff_schwartz(sig_train, train, sig_test, test, cfg)
    if not np.isclose(raw, row["V_raw"], rtol=1e-7, atol=1e-9):
        raise ValueError(
            f"Legacy policy mismatch H={row['H']} mu={mu}: "
            f"saved={row['V_raw']}, reproduced={raw}"
        )
    policy = FixedPolicy(
        np.asarray([r.coef_ for r in regressions]),
        np.asarray([r.intercept_ for r in regressions]),
        bool(row["stopped_at_zero"]),
    )
    # Check our evaluator as well, before storing the artifact.
    replay = policy.rewards(paths["B_test"], mu, cfg).mean()
    expected = 0.0 if policy.stopped_at_zero else raw
    if not np.isclose(replay, expected, rtol=1e-7, atol=1e-9):
        raise ValueError("Serialized policy does not reproduce the original stopping rule")
    return policy
