"""Load saved policies and values; select the nearest trained parameter node."""

import json
from pathlib import Path

import numpy as np

from experiments.configuration import _cfg
from experiments.policy import FixedPolicy
from experiments.statistics import load_experiment
from infrastructure.identity import digest, node_key


def _nearest(grid, value):
    grid = np.asarray(grid, dtype=float)
    if not np.isfinite(value):
        raise ValueError("Lookup coordinates must be finite")
    return float(grid[int(np.argmin(np.abs(grid - value)))])


def _local_node(H_grid, grids, H, mu, *, strict=False):
    h = _nearest(H_grid, H)
    mus = grids[h]
    if strict and (mu < min(mus) - 1e-10 or mu > max(mus) + 1e-10):
        raise ValueError(f"Policy requested outside local mu range for H={h}: {mu} not in [{min(mus)}, {max(mus)}]")
    return h, _nearest(mus, mu)


class PolicyBank:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        manifest_path = self.run_dir / "experiment.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No experiment.json in {self.run_dir}: run 03-grid first")
        self.manifest = json.loads(manifest_path.read_text())
        self.identity = digest(self.manifest)
        self.cfg = _cfg(self.manifest)
        self.H_grid = np.sort(np.asarray(self.cfg.H_grid, dtype=float))
        self.mu_grid = np.sort(np.asarray(self.cfg.mu_grid, dtype=float))
        self.mu_grid_by_h = {h: self.cfg.mu_values(h) for h in self.H_grid}
        self._cache = {}

    @property
    def D(self):
        return self.cfg.n_exercise

    def nearest_node(self, H, mu, *, strict=False):
        return _local_node(self.H_grid, self.mu_grid_by_h, H, mu, strict=strict)

    def policy_node(self, H, mu):
        """An adaptive bank must not silently clamp an actual policy request."""
        return self.nearest_node(H, mu, strict=self.cfg.mu_grid_by_h is not None)

    def has_policy(self, h, mu):
        return (self.run_dir / "policies" / f"{node_key(h, mu)}.json").exists()

    def policy(self, h, mu):
        node = (float(h), float(mu))
        if node not in self._cache:
            path = self.run_dir / "policies" / f"{node_key(h, mu)}.json"
            if not path.exists():
                raise FileNotFoundError(f"No trained policy for H={h}, mu={mu} in {self.run_dir}")
            artifact = json.loads(path.read_text())
            if artifact["identity"] != self.identity:
                raise ValueError("Policy belongs to a different experiment")
            policy = FixedPolicy.from_dict(artifact["policy"])
            if policy.signature_window != self.cfg.signature_window:
                raise ValueError("Policy window differs from the saved bank")
            self._cache[node] = policy
        return self._cache[node]

    def nearest(self, H, mu):
        h, m = self.policy_node(H, mu)
        return h, m, self.policy(h, m)

    def coverage(self):
        """Fraction of grid nodes with a saved policy."""
        total = self.cfg.node_count
        found = sum(self.has_policy(h, m) for h in self.H_grid for m in self.cfg.mu_values(h))
        return found / total


class ValueTable:
    """Nearest-node lookup of the trained rule's value V(H, mu) and its SE."""

    def __init__(self, nodes, H_grid, mu_grid, label="", *, mu_grid_by_h=None):
        self.H_grid = np.sort(np.asarray(H_grid, dtype=float))
        self.mu_grid = np.sort(np.asarray(mu_grid, dtype=float))
        self.adaptive = mu_grid_by_h is not None
        self.mu_grid_by_h = (
            {float(h): tuple(values) for h, values in mu_grid_by_h.items()}
            if self.adaptive else {h: self.mu_grid for h in self.H_grid}
        )
        table = nodes.pivot(index="H", columns="mu", values="V")
        self.V = table.reindex(index=self.H_grid, columns=self.mu_grid)
        se = nodes.pivot(index="H", columns="mu", values="SE")
        self.SE = se.reindex(index=self.H_grid, columns=self.mu_grid)
        self.label = label

    @classmethod
    def from_run(cls, run_dir, label=None):
        manifest, nodes, _ = load_experiment(run_dir, epsilon=None)
        cfg = _cfg(manifest)
        return cls(
            nodes[nodes["complete"]],
            manifest["config"]["H_grid"],
            manifest["config"]["mu_grid"],
            Path(run_dir).name if label is None else label,
            mu_grid_by_h=cfg.mu_grid_by_h,
        )

    def nearest_node(self, H, mu):
        return _local_node(self.H_grid, self.mu_grid_by_h, H, mu)

    def _outside(self, H, mu):
        h = _nearest(self.H_grid, H)
        mus = self.mu_grid_by_h[h]
        return self.adaptive and (mu < min(mus) or mu > max(mus))

    def value(self, H, mu):
        if self._outside(H, mu):
            return np.nan
        h, m = self.nearest_node(H, mu)
        v = self.V.loc[h, m]
        return float(v) if np.isfinite(v) else np.nan

    def se(self, H, mu):
        if self._outside(H, mu):
            return np.nan
        h, m = self.nearest_node(H, mu)
        s = self.SE.loc[h, m]
        return float(s) if np.isfinite(s) else np.nan
