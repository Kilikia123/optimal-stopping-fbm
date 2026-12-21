"""Finite-grid regime sensitivity, causal inputs and resumable diagnostics."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from boundary_analysis.curves import Boundaries
from estimation.pipeline import estimate
from estimation.types import EstimationWindows
from market.hurst_sensitivity import (
    interpolation_flags, run_hurst_sensitivity, sensitivity_grid, summarize_grid,
)
from visualization.hurst_sensitivity import plot_chronology, plot_block


class GridTests(unittest.TestCase):
    def setUp(self):
        self.est = SimpleNamespace(H=.45, std_daily=.01, D=21, a=.02)

    def test_scale_and_extra_points_do_not_change_grid_shares(self):
        boundaries = SimpleNamespace(regime=lambda h, mu: "cash" if h < .5 else "hold")
        grid = sensitivity_grid(self.est, .4, .6, boundaries, grid_size=4)
        self.assertIn(.45, grid.H.to_numpy())
        self.assertIn(.5, grid.H.to_numpy())
        np.testing.assert_allclose(grid.sigma, .01 * 21 ** grid.H)
        np.testing.assert_allclose(grid.mu, .02 / grid.sigma)
        grid["weak_boundary"] = False
        summary = summarize_grid(grid, "cash")
        self.assertTrue(summary["changes_on_grid"])
        self.assertEqual(summary["grid_share_cash"], .5)
        self.assertEqual(summary["grid_share_hold"], .5)

    def test_no_switch_and_baseline_outside_interval(self):
        boundaries = SimpleNamespace(regime=lambda h, mu: "cash" if h < .5 else "hold")
        grid = sensitivity_grid(self.est, .55, .6, boundaries)
        grid["weak_boundary"] = False
        summary = summarize_grid(grid, "cash")
        self.assertTrue(summary["changes_on_grid"])
        self.assertEqual(summary["grid_share_hold"], 1)
        self.assertFalse(grid.loc[grid.is_baseline, "in_interval"].iloc[0])
        constant = sensitivity_grid(self.est, .4, .45, boundaries)
        constant["weak_boundary"] = False
        self.assertFalse(summarize_grid(constant, "cash")["changes_on_grid"])

    def test_imputed_boundary_support(self):
        frame = pd.DataFrame(dict(H=[.4, .48, .5, .6], mu2_imputed=[False, True, False, False]))
        np.testing.assert_array_equal(
            interpolation_flags(np.array([.4, .45, .48, .49, .5, .55]), frame),
            [False, True, True, True, False, False],
        )


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output = self.root / "diagnostics" / "regimes"
        self.windows = EstimationWindows(40, 20, 20)
        logp = np.r_[0, np.cumsum(np.random.default_rng(42).normal(.001, .01, 50))]
        dates = pd.bdate_range("2000-01-01", periods=len(logp))
        self.prices = self.root / "prices.csv"
        pd.Series(np.exp(logp), index=dates, name="close").to_csv(self.prices, index_label="date")
        frame = pd.DataFrame(dict(H=[.06, .98], mu1=[-1., -1.], mu2=[1., 1.]))
        path = self.root / "boundaries.csv"
        frame.to_csv(path, index=False)
        self.boundaries = Boundaries(np.array([.06, .98]), np.array([-1., -1.]),
                                     np.array([1., 1.]), .01, source=str(path))
        self.selection = SimpleNamespace(
            boundaries=self.boundaries, windows=self.windows, D=4, identity="test",
            candidate=SimpleNamespace(key="test", method="dfa", alpha=.02),
        )
        rows = []
        for start in [40, 44]:
            est = estimate(logp[start-40:start+1], 4, "dfa", windows=self.windows)
            rows.append(dict(decision_idx=start, end_idx=start+4,
                             decision_date=str(dates[start].date()), end_date=str(dates[start+4].date()),
                             **est.as_row(), regime=self.boundaries.regime(est.H, est.mu), boundary_alpha=.02))
        pd.DataFrame(rows).to_csv(self.root / "blocks.csv", index=False)
        self.logp = logp

    def test_checkpoint_resume_causal_history_and_read_only_plotting(self):
        lengths = []
        def bootstrap(est, window, **kwargs):
            lengths.append(window)
            if len(lengths) == 2:
                raise RuntimeError("interruption")
            return pd.DataFrame({"H": np.linspace(.35, .65, kwargs["n_boot"])})
        original_estimate = estimate
        histories = []
        def checked_estimate(history, *args, **kwargs):
            histories.append(history.copy())
            return original_estimate(history, *args, **kwargs)
        with patch("market.hurst_sensitivity.bootstrap_estimates", side_effect=bootstrap), \
             patch("market.hurst_sensitivity.estimate", side_effect=checked_estimate):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                run_hurst_sensitivity(self.root, self.selection, self.prices, output_dir=self.output, n_boot=20)
        self.assertTrue((self.output / "checkpoints/40.json").exists())
        np.testing.assert_allclose(histories[0], self.logp[:41], atol=1e-14)
        with patch("market.hurst_sensitivity.bootstrap_estimates", return_value=pd.DataFrame({"H": [.4, .6]})) as boot:
            result = run_hurst_sensitivity(self.root, self.selection, self.prices, output_dir=self.output, n_boot=20)
            self.assertEqual(boot.call_count, 1)
        self.assertEqual(len(result["blocks"]), 2)
        self.assertEqual(result["output"], self.output)
        self.assertFalse((self.root / "hurst_sensitivity").exists())
        with patch("market.hurst_sensitivity.bootstrap_estimates", side_effect=AssertionError("must not run")):
            cached = run_hurst_sensitivity(self.root, self.selection, self.prices, output_dir=self.output, n_boot=20, plots_only=True)
            from market.hurst_execution import _load_source
            source_for_08 = _load_source(self.output, self.root, self.selection, self.prices)
            pd.testing.assert_frame_equal(source_for_08["grid"], result["grid"])
        pd.testing.assert_frame_equal(cached["blocks"], result["blocks"])
        import matplotlib.pyplot as plt
        fig = plot_chronology(result["blocks"], result["grid"])
        fig.canvas.draw()
        plt.close(fig)
        fig = plot_block(result["blocks"], result["grid"], self.boundaries,
                         result["blocks"].decision_date.iloc[0])
        fig.canvas.draw()
        plt.close(fig)
        with self.assertRaisesRegex(ValueError, "inputs/settings changed"):
            run_hurst_sensitivity(self.root, self.selection, self.prices, output_dir=self.output, n_boot=21)
        output = self.output / "blocks.csv"
        output.write_text(output.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "output changed"):
            run_hurst_sensitivity(self.root, self.selection, self.prices, output_dir=self.output, n_boot=20, plots_only=True)

    def test_changed_local_history_is_rejected(self):
        prices = pd.read_csv(self.prices)
        prices.loc[30, "close"] *= 1.02
        prices.to_csv(self.prices, index=False)
        with self.assertRaisesRegex(ValueError, "do not reproduce"):
            run_hurst_sensitivity(self.root, self.selection, self.prices, output_dir=self.output, n_boot=20)


if __name__ == "__main__":
    unittest.main()
