"""Small synthetic fixtures for rolling observation windows and day-zero decisions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import adapter
from config import Config
from core import value_at
from experiments.configuration import active_experiment, experiment_ids
from experiments.paired import paired_rewards, run_paired_evaluation
from experiments.policy import FixedPolicy, rolling_signatures
from experiments.policy_bank import PolicyBank
from experiments.training import run_experiment, train_policy
from infrastructure.identity import digest
from infrastructure.storage import atomic_json
from market.backtest import decide_block, run_backtest
from boundary_analysis.curves import Boundaries
from tuning.cache import DecisionCache
from tuning.config import TuningConfig
from tuning.scenarios import synthetic_market


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(
            n_fine=4,
            n_exercise=4,
            signature_window=3,
            M_train=64,
            M_test=33,
            H_grid=(0.4,),
            mu_grid=(0.0,),
            K=2,
        )

    def test_joint_simulation_keeps_trading_time_scale(self):
        cfg = self.cfg.replace(n_fine=21, n_exercise=21, signature_window=21, K=4)
        extended = cfg.replace(n_fine=42, T=2.0, signature_window=None)
        for h in (0.3, 0.5, 0.7):
            B, _ = adapter.simulate_paths(h, cfg, 72)
            reference, _ = adapter.simulate_paths(h, extended, 72)
            np.testing.assert_array_equal(B, reference)
            X = adapter.drifted(B, 0.25, cfg)
            np.testing.assert_allclose(X[:, -1], B[:, -1] - B[:, 21] + 0.25)
            self.assertEqual(rolling_signatures(X, cfg).shape, (64, 21, 31))

    def test_windows_and_local_signature(self):
        for bad in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                self.cfg.replace(signature_window=bad)
        self.assertNotIn(
            "signature_window", self.cfg.replace(signature_window=None).to_dict()
        )
        for w in [1, 5, 21, 42, 63]:
            cfg = self.cfg.replace(signature_window=w, n_fine=8)
            B, _ = adapter.simulate_paths(0.7, cfg, 31)
            self.assertEqual(B.shape, (64, 2 * w + 9))
            X = adapter.drifted(B, 0.2, cfg)
            np.testing.assert_array_equal(X[:, 2 * w], 0)
            features = rolling_signatures(X, cfg)
            ref = Config(n_fine=2 * w, n_exercise=w, T=w / 4, K=2)
            for day in range(4):
                window = X[:, 2 * day : 2 * (day + w) + 1]
                expected = adapter.signatures(window, ref)[:, -1, :]
                np.testing.assert_allclose(features[:, day], expected, atol=1e-12)
            changed = X.copy()
            changed[:, :4] += 100
            changed[:, 4 + 2 * w + 1 :] -= 100
            np.testing.assert_array_equal(
                rolling_signatures(changed, cfg)[:, 2], features[:, 2]
            )

    def test_day_zero_and_hold(self):
        cfg = self.cfg
        coef = np.zeros((4, cfg.sig_dim))
        coef[0, 2] = 1
        rule = FixedPolicy(coef, np.array([0.0, 1.0, 1.0, 1.0]), False, 3)
        B = np.array([[0, 1, 1, -1, 1, 1, 1, 2], [0, 0, 0, 1, 1, 1, 1, 2]], float)
        rewards, gains = paired_rewards(rule, B, 0, cfg)
        np.testing.assert_array_equal(rewards, [0, 1])
        np.testing.assert_array_equal(gains, [-3, 0])
        np.testing.assert_array_equal(rule.evaluate(B, 0, cfg)[1], [0, 4])
        B[0, 4:] = 100
        self.assertEqual(rule.evaluate(B, 0, cfg)[1][0], 0)
        with self.assertRaises(ValueError):
            rule.decide(B, cfg.replace(signature_window=2))

    def test_training_and_serialization(self):
        cfg = self.cfg
        paths = adapter.simulate_pair(0.4, cfg)
        policy = train_policy(paths["B_train"], 0.1, cfg, 7)
        loaded = FixedPolicy.from_dict(policy.to_dict())
        rewards, days = loaded.evaluate(paths["B_test"], 0.1, cfg)
        single = [policy.evaluate(b[None, :], 0.1, cfg)[1][0] for b in paths["B_test"]]
        np.testing.assert_array_equal(days, single)
        self.assertAlmostEqual(value_at(0.1, 0.4, cfg, paths).V, rewards.mean())
        self.assertEqual(policy.coefficients.shape, (4, cfg.sig_dim))

    def test_checkpoint_market_and_tuning_agree(self):
        with TemporaryDirectory() as tmp:
            run_id, tuning_id = experiment_ids(3)
            directory = Path(tmp) / "runs" / run_id

            def interrupt(event):
                if event["stage"] == "test":
                    raise InterruptedError()

            with self.assertRaises(InterruptedError):
                run_experiment(
                    self.cfg,
                    directory,
                    batch_size=8,
                    M_validation=12,
                    progress=interrupt,
                )
            manifest, nodes, _ = run_experiment(
                self.cfg, directory, batch_size=8, M_validation=12
            )
            atomic_json(
                directory.parent / "active.json",
                dict(run_id=run_id, tuning_id=tuning_id, identity=digest(manifest)),
            )
            self.assertEqual(active_experiment(tmp), (run_id, tuning_id, 3))
            with self.assertRaises(ValueError):
                run_experiment(
                    self.cfg.replace(signature_window=4),
                    directory,
                    batch_size=8,
                    M_validation=12,
                )
            bank = PolicyBank(directory)
            policy = bank.policy(0.4, 0)
            B, _ = adapter.simulate_paths(
                0.4, self.cfg.replace(M_train=33), manifest["seeds"]["0.4"]["test"]
            )
            rewards, days = policy.evaluate(B, 0, self.cfg)
            self.assertAlmostEqual(nodes.p0.iloc[0], np.mean(days == 0))
            self.assertAlmostEqual(nodes.V.iloc[0], rewards.mean())
            frame = pd.DataFrame(dict(H=[0.1, 0.9], mu1=[-100.0] * 2, mu2=[100.0] * 2))
            bounds = Boundaries.from_frame(frame, 0.1)
            logp = np.random.default_rng(42).normal(size=90).cumsum()
            dates = pd.date_range("2020-01-01", periods=len(logp))
            rows = run_backtest(
                logp, dates, window=40, D=4, bank=bank, boundaries=bounds
            )
            data = dict(logp=logp, starts=rows.decision_idx.to_numpy())
            estimates = {k: rows[k].to_numpy() for k in ["H", "a", "sigma", "mu"]}
            cached = DecisionCache(data, bank, 4).rewards(estimates, bounds)
            np.testing.assert_array_equal(rows.tau_day, cached["tau"])
            np.testing.assert_allclose(rows.r_model, cached["model"])
            with self.assertRaises(ValueError):
                decide_block(logp[:5], rows.iloc[0], bank, bounds)

    def test_replay_and_long_window(self):
        with TemporaryDirectory() as tmp:
            run_experiment(
                self.cfg, tmp, batch_size=11, M_validation=10, collect_paired=False
            )
            run_paired_evaluation(tmp, batch_size=7)
            state = next((Path(tmp) / "paired_evaluation/states").glob("*.json"))
            self.assertTrue(json.loads(state.read_text())["verified"])
        cfg = TuningConfig(
            H_windows=(32,), drift_windows=(16,), sigma_windows=(16,), D=4
        )
        world = dict(id="demo", H=0.4, mu=0.0, profile="constant")
        data = synthetic_market(cfg, "test", world, 0, 3, signature_window=63)
        np.testing.assert_array_equal(data["starts"], [64, 68, 72])
