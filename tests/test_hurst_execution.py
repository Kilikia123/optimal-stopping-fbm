"""Small deterministic replays, baseline guards and cache validation for 08."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from config import Config
from experiments.policy import FixedPolicy
from infrastructure.identity import node_key
from market.hurst_execution import replay_grid, summarize_execution, run_execution_sensitivity
from visualization.hurst_execution import plot_execution_block, plot_execution_chronology


class TinyBank:
    """Real saved-policy evaluator with deterministic, untrained coefficients."""
    identity = "tiny-test"
    D = 4

    def __init__(self, path):
        self.run_dir = Path(path)
        self.cfg = Config(n_fine=4, n_exercise=4, K=2)
        (self.run_dir / "policies").mkdir(parents=True, exist_ok=True)

    def nearest_node(self, h, mu):
        return float(h), float(mu)

    def policy_node(self, h, mu):
        if abs(mu) > 10:
            raise ValueError("outside local mu range")
        return self.nearest_node(h, mu)

    def nearest(self, h, mu):
        h, mu = self.policy_node(h, mu)
        if h == .35:
            raise FileNotFoundError("missing policy")
        intercepts = np.array([1., -.1, 1.]) if h < .5 else np.array([-.1, 1., 1.])
        policy = FixedPolicy(np.zeros((3, self.cfg.sig_dim)), intercepts, h == .4)
        return h, mu, policy


def make_grid():
    hs = [.2, .4, .45, .5, .55, .65]
    return pd.DataFrame(dict(
        H=hs, sigma=1., mu=.02,
        regime=["cash", "policy", "policy", "policy", "hold", "hold"],
        in_interval=True, is_uniform=[True, True, False, True, True, True],
        is_baseline=[False, False, True, False, False, False],
        is_half=[False, False, False, True, False, False], weak_boundary=False,
    ))


def classify(h, mu):
    return "cash" if h < .3 else "hold" if h >= .55 else "policy"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bank = TinyBank(self.tmp.name)
        self.boundaries = SimpleNamespace(regime=classify)
        self.path = np.array([0., .01, .02, .015, .03])

    def test_cash_hold_policy_and_fixed_zero(self):
        result = replay_grid(self.path, make_grid(), bank=self.bank, boundaries=self.boundaries)
        self.assertEqual(result.tau_day.tolist(), [0, 0, 2, 1, 4, 4])
        np.testing.assert_allclose(result.reward, [0, 0, .02, .01, .03, .03])
        self.assertEqual(result.loc[1, "action"], "cash")
        self.assertTrue(result.loc[1, "stopped_at_zero"])
        changed_future = self.path.copy()
        changed_future[3:] = [-8., 9.]
        baseline = make_grid().loc[lambda d: d.is_baseline]
        replay = replay_grid(changed_future, baseline, bank=self.bank, boundaries=self.boundaries)
        self.assertEqual(replay.tau_day.iloc[0], 2)
        self.assertAlmostEqual(replay.reward.iloc[0], .02)

    def test_same_regime_different_sales_and_uniform_shares(self):
        result = replay_grid(self.path, make_grid(), bank=self.bank, boundaries=self.boundaries)
        summary = summarize_execution(result, 2, .02, "policy")
        self.assertTrue(summary["sale_changes_with_same_regime"])
        self.assertEqual(summary["same_sale_grid_share"], 0)
        self.assertEqual(summary["tau_min"], 0)
        self.assertEqual(summary["tau_max"], 4)
        result.loc[result.H != .45, "in_interval"] = False
        result.loc[result.H == .45, "is_uniform"] = True
        summary = summarize_execution(result, 2, .02, "policy")
        self.assertFalse(summary["sale_changes_on_grid"])
        self.assertEqual(summary["reward_range"], 0)

    def test_different_regime_same_sale(self):
        points = make_grid().iloc[[4, 5]].copy()
        points["regime"] = ["policy", "hold"]
        points["tau_day"] = 4
        points["reward"] = .03
        summary = summarize_execution(points, 4, .03, "hold")
        self.assertTrue(summary["regime_changed_sale_unchanged"])
        self.assertFalse(summary["reward_changes_on_grid"])

    def test_missing_policy_and_outside_bank_fail(self):
        point = make_grid().iloc[[2]].copy()
        point["H"] = .35
        with self.assertRaises(FileNotFoundError):
            replay_grid(self.path, point, bank=self.bank, boundaries=self.boundaries)
        point["mu"] = 100
        with self.assertRaisesRegex(ValueError, "outside"):
            replay_grid(self.path, point, bank=self.bank, boundaries=self.boundaries)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.empirical = self.root / "empirical"
        self.empirical.mkdir()
        self.regimes = self.root / "diagnostics/regimes"
        self.regimes.mkdir(parents=True)
        (self.regimes / "metadata.json").write_text('{"fixture": true}')
        self.output = self.root / "diagnostics/execution"
        self.bank = TinyBank(self.root / "bank")
        self.selection = SimpleNamespace(identity=self.bank.identity, D=4,
                                         boundaries=SimpleNamespace(regime=classify))
        path = np.arange(9) * .01
        dates = pd.bdate_range("2020-01-01", periods=9)
        self.prices = self.root / "prices.csv"
        pd.Series(np.exp(path), index=dates, name="close").to_csv(self.prices, index_label="date")
        rows, grids = [], []
        for start in [0, 4]:
            row = dict(decision_idx=start, end_idx=start+4, decision_date=dates[start],
                       end_date=dates[start+4], H=.45, sigma=1., mu=.02,
                       regime="policy", action="policy", tau_day=2, r_model=.02, r_buy_hold=.04)
            rows.append(row)
            grid = make_grid()
            grid.insert(0, "decision_idx", start)
            grid.insert(1, "decision_date", dates[start])
            grids.append(grid)
        self.original = pd.DataFrame(rows)
        self.original.to_csv(self.empirical / "blocks.csv", index=False)
        blocks = self.original[["decision_idx"]].copy()
        blocks["H_low"], blocks["H_high"] = .2, .65
        blocks["baseline_outside_interval"] = False
        self.source = dict(blocks=blocks, grid=pd.concat(grids, ignore_index=True))
        for point in make_grid().query('regime == "policy"').itertuples():
            (self.bank.run_dir / "policies" / f"{node_key(point.H, point.mu)}.json").write_text('{}')

    def run_analysis(self, **kwargs):
        return run_execution_sensitivity(self.empirical, self.regimes, self.selection, self.prices,
                                         bank=self.bank, output_dir=self.output, **kwargs)

    def test_resume_read_only_and_corrupt_or_changed_cache(self):
        from market.hurst_execution import replay_grid as real_replay
        def interrupted(path, grid, **kwargs):
            if grid.decision_idx.iloc[0] == 4:
                raise RuntimeError("interruption")
            return real_replay(path, grid, **kwargs)
        with patch("market.hurst_execution._load_source", return_value=self.source):
            with patch("market.hurst_execution.replay_grid", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "interruption"):
                    self.run_analysis()
            self.assertTrue((self.output / "checkpoints/0.json").exists())
            with patch("market.hurst_execution.replay_grid", wraps=real_replay) as replay:
                result = self.run_analysis()
                self.assertEqual(replay.call_count, 2)  # baseline + grid for second block only
            with patch("market.hurst_execution.replay_grid", side_effect=AssertionError("no replay")):
                cached = self.run_analysis(plots_only=True)
            pd.testing.assert_frame_equal(cached["blocks"], result["blocks"])
            self.assertEqual(result["output"], self.output)
            self.assertEqual(len(result["blocks"]), 2)
            import matplotlib.pyplot as plt
            for fig in [plot_execution_chronology(result["blocks"]),
                        plot_execution_block(result["blocks"], result["grid"], result["blocks"].decision_date.iloc[0])]:
                fig.canvas.draw()
                plt.close(fig)
            policy_path = next((self.bank.run_dir / "policies").glob('*.json'))
            policy_path.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                self.run_analysis()
            policy_path.write_text('{}')
            target = self.output / "blocks.csv"
            target.write_text(target.read_text()+'\n')
            with self.assertRaisesRegex(ValueError, "output changed"):
                self.run_analysis(plots_only=True)

    def test_baseline_mismatch_stops_before_alternatives(self):
        original = self.original.copy()
        original.loc[0, "tau_day"] = 3
        original.to_csv(self.empirical / "blocks.csv", index=False)
        with patch("market.hurst_execution._load_source", return_value=self.source):
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                self.run_analysis()
        self.assertFalse((self.output / "checkpoints/0.json").exists())

    def test_missing_07_gives_actionable_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "07"):
            run_execution_sensitivity(self.empirical, self.root / "missing", self.selection,
                                      self.prices, bank=self.bank, output_dir=self.output)


if __name__ == '__main__':
    unittest.main()
