import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import adapter
from config import Config
from experiments.acceleration import PathBank, drift_matrix, evaluate_projected
from experiments.benchmark import select_execution, _compare
from experiments.policy import rolling_signatures
from experiments.training import train_policy, run_experiment
from experiments.progress import GridProgress
from experiments.statistics import load_experiment
from experiments.policy_bank import PolicyBank


class AccelerationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = Config(
            n_fine=4,
            n_exercise=4,
            K=2,
            M_train=64,
            M_test=59,
            H_grid=(0.3,),
            mu_grid=(-1.0, 0.0, 1.0),
            signature_window=3,
        )
        self.options = dict(batch_size=17, M_validation=30)

    def test_transform_and_project(self):
        cfg = self.cfg.replace(n_fine=21, n_exercise=21, K=4, signature_window=42)
        paths = adapter.simulate_paths(0.06, cfg, 72)[0]
        base = rolling_signatures(adapter.drifted(paths, 0, cfg), cfg)
        for mu in (-64.0, -20.0, -0.01, 0.0, 0.01, 20.0, 64.0):
            matrix = drift_matrix(mu, 4)
            expected = rolling_signatures(adapter.drifted(paths, mu, cfg), cfg)
            np.testing.assert_allclose(base @ matrix.T, expected, rtol=1e-10, atol=1e-9)
            policy = train_policy(paths, mu, cfg, 17)
            actual = evaluate_projected(policy, base, paths, mu, cfg, matrix)
            np.testing.assert_array_equal(actual, policy.evaluate(paths, mu, cfg))

    def test_bank_reused(self):
        with patch.object(adapter, "simulate_paths", wraps=adapter.simulate_paths) as simulate, PathBank() as bank:
            for mus in [(0.0,), self.cfg.mu_grid]:
                run_experiment(
                    self.cfg,
                    self.root,
                    selected_nodes=[(0.3, m) for m in mus],
                    engine="cached",
                    _bank=bank,
                    **self.options,
                )
            self.assertEqual(simulate.call_count, 3)
        self.assertEqual(PolicyBank(self.root).coverage(), 1)
        with self.assertRaises(ValueError):
            run_experiment(self.cfg, self.root, **self.options)

    def test_parallel_resume(self):
        a, b = self.root / "a", self.root / "b"
        run_experiment(self.cfg, a, _trace=True, **self.options)
        with GridProgress(b, self.cfg, display=False) as report:
            run_experiment(self.cfg, b, engine="projected", n_workers=2, progress=report, _trace=True, **self.options)
        self.assertEqual(json.loads((b / "progress.json").read_text())["rows"][0]["done"], 3)
        self.assertTrue(_compare(a, b, (0.01,))["passed"])
        self.assertEqual(PolicyBank(b).coverage(), 1)
        with patch.object(adapter, "simulate_paths", side_effect=AssertionError):
            run_experiment(self.cfg, b, engine="projected", n_workers=2, **self.options)
        pd.testing.assert_frame_equal(load_experiment(a, None)[1], load_experiment(b, None)[1])

    def test_benchmark(self):
        cfg = self.cfg.replace(n_fine=2, n_exercise=2, K=1, signature_window=2)
        with patch("experiments.benchmark.worker_counts", return_value=[1]):
            settings = select_execution(cfg, self.root, **self.options)
        rows = pd.read_csv(self.root / "benchmark.csv")
        self.assertTrue(rows[rows.engine == "projected"].passed.all(), rows.to_string())
        self.assertTrue(rows[rows.engine == "cached"].passed.all(), rows.to_string())
        self.assertEqual(select_execution(cfg, self.root, **self.options), settings)
        with self.assertRaises(ValueError):
            select_execution(cfg.replace(K=2), self.root, **self.options)

    def test_interrupted_pool_resumes_and_releases_shared_arrays(self):
        def stop(event):
            if event["stage"] == "test":
                raise KeyboardInterrupt

        options = dict(engine="cached", n_workers=2, **self.options)
        with self.assertRaises(KeyboardInterrupt):
            run_experiment(self.cfg, self.root, progress=stop, **options)
        self.assertFalse(list(self.root.rglob("*.npy")))
        _, resumed, _ = run_experiment(self.cfg, self.root, **options)
        _, fresh, _ = run_experiment(self.cfg, self.root / "fresh", **options)
        pd.testing.assert_frame_equal(resumed, fresh)

    def test_check_rejects_mismatched_days(self):
        a, b = self.root / "a", self.root / "b"
        for path in (a, b):
            run_experiment(self.cfg, path, _trace=True, **self.options)
        path = next(b.glob("*.npz"))
        with np.load(path) as trace:
            changed = dict(trace)
        changed["test_0"][0] += 1
        np.savez(path, **changed)
        outcome = _compare(a, b, (0.01,))
        self.assertFalse(outcome["passed"])
        self.assertEqual(outcome["decision_changes"], 1)

    def test_concurrent_timing(self):
        with patch("experiments.progress.time.monotonic") as clock:
            clock.return_value = 0
            with (
                self.assertRaises(KeyboardInterrupt),
                GridProgress(self.root, self.cfg, display=False, n_workers=2) as report,
            ):
                report(dict(stage="training", H=0.3, mu=-1.0))
                clock.return_value = 1
                report(dict(stage="training", H=0.3, mu=0.0))
                clock.return_value = 5
                report(dict(stage="node", H=0.3, mu=0.0))
                clock.return_value = 6
                report(dict(stage="node", H=0.3, mu=-1.0))
                raise KeyboardInterrupt
        data = json.loads((self.root / "progress.json").read_text())
        self.assertEqual(data["throughput"], 3)
        self.assertEqual(data["elapsed"], 10)
        self.assertEqual(data["eta"], 3)
