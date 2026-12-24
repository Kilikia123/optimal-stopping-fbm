"""Model uncertainty, causal daily estimates, report compatibility and replay."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt

from boundary_analysis.curves import Boundaries
from config import Config
from estimation.candidate4 import SignalSettings, estimate_endpoints, estimate_signals, regularize_h
from estimation.hurst import rs_hurst
from estimation.rs_bootstrap import fractional_noise, invert_rs, rs_calibration, rs_draws, standard_errors
from market.candidate4 import Study, _profile, compare, fixed_reference, load_report
from market.diagnostics import regularization_summary
from market.history import signal_history
from visualization.candidate4 import plot_h_history, plot_parameter_history, regularization_tables


class RegularizationTests(TestCase):
    def setUp(self):
        self.settings = SignalSettings(h_regularization="adaptive", h_window=64, h_bootstrap_paths=24)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_regularization_and_limits(self):
        raw = np.array([0.6, 0.6, 0.4, 0.5, 0.5, -0.2, 1.5])
        se = np.array([0.05, 0.1, 0.05, 0.0, 0.1, 0.0, 0.0])
        h, weight = regularize_h(raw, self.settings, se)
        np.testing.assert_allclose(weight, [0.8, 0.5, 0.8, 0, 0, 1, 1])
        np.testing.assert_allclose(h, [0.58, 0.55, 0.42, 0.5, 0.5, 0.06, 0.98])
        self.assertAlmostEqual(regularize_h(0.6, SignalSettings())[0], 0.54)
        for kwargs in (
            {"h_estimator": "invalid"},
            {"h_regularization": "auto"},
            {"h_regularization_k": 0},
            {"h_bootstrap_paths": 1},
            {"h_bootstrap_seed": -1},
        ):
            with self.assertRaises(ValueError):
                replace(self.settings, **kwargs)
        for bad in (None, -0.1, np.nan):
            with self.assertRaises(ValueError):
                regularize_h(raw, self.settings, bad)

    def test_stronger_penalty_shrinks_both_sides_without_threshold(self):
        raw = np.array([0.49, 0.51])
        low, _ = regularize_h(raw, self.settings, 0.06)
        high, _ = regularize_h(raw, replace(self.settings, h_regularization_k=2), 0.06)
        self.assertTrue(np.all(np.abs(high - 0.5) < np.abs(low - 0.5)))
        self.assertLess(high[0], 0.5)
        self.assertGreater(high[1], 0.5)

    def test_noise_and_rs_statistic(self):
        for h in (0.25, 0.65, 0.98):
            noise = fractional_noise(h, 64, 2500, np.random.default_rng(42))
            self.assertAlmostEqual(np.mean(noise**2), 1.0, delta=0.055)
            lag_one = np.mean(noise[:, 1:] * noise[:, :-1])
            self.assertAlmostEqual(lag_one, 2 ** (2 * h - 1) - 1, delta=0.055)
            draws = rs_draws(h, 64, 5, 42)
            np.testing.assert_allclose(draws, [rs_hurst(x) for x in noise[:5]], atol=1e-12)

    def test_checkpoints_ignore_k_and_resume_only_missing_dates(self):
        dates = np.arange(1008, 1073)
        raw = np.linspace(0.3, 0.7, len(dates))
        state = np.random.get_state()
        opts = dict(cache_dir=self.root, workers=1)
        first = standard_errors(dates, raw, self.settings, **opts)
        np.testing.assert_equal(state, np.random.get_state())
        expected = rs_draws(raw[0], 64, 24, [421, 1008]).clip(0.06, 0.98).std(ddof=1)
        self.assertAlmostEqual(first[0], expected)
        with patch("estimation.rs_bootstrap.rs_draws", wraps=rs_draws) as draw:
            new_k = replace(self.settings, h_regularization_k=2)
            np.testing.assert_array_equal(first, standard_errors(dates, raw, new_k, **opts))
            draw.assert_not_called()
            raw[-1] += 0.02
            second = standard_errors(dates, raw, new_k, **opts)
            self.assertEqual(draw.call_count, 1)
            np.testing.assert_array_equal(first[:-1], second[:-1])
            self.assertNotEqual(first[-1], second[-1])

    def test_calibration_cache_coverage_and_disconnected_sets(self):
        grid, bands = rs_calibration(64, self.root, paths=300, seed=35)
        with patch("estimation.rs_bootstrap.rs_draws", side_effect=AssertionError):
            cached = rs_calibration(64, self.root, paths=300, seed=35)
        np.testing.assert_array_equal(cached[1], bands)
        for h in (0.2, 0.5, 0.8):
            low, high = bands[grid == h][0]
            draws = rs_draws(h, 64, 1000, [99, int(h * 100)])
            self.assertTrue(0.89 < np.mean((low <= draws) & (draws <= high)) < 0.995)
        tiny = np.array([0.1, 0.2, 0.3]), np.array([[0, 1], [1, 2], [0, 1]])
        self.assertEqual(invert_rs(0.5, tiny), (0.1, 0.3, "edge+disconnected"))
        self.assertEqual(invert_rs(1.5, tiny), (0.2, 0.2, "ok"))
        self.assertEqual(invert_rs(3, tiny)[2], "empty")

    def test_daily_signals_and_offline_report(self):
        self.addCleanup(plt.close, "all")
        prices = pd.Series(
            100 * np.exp(np.random.default_rng(23).normal(0, 0.01, 1050).cumsum()),
            index=pd.bdate_range("1995-01-02", periods=1050, name="date"),
        )
        bank = SimpleNamespace(
            D=21,
            cfg=Config(n_fine=21, n_exercise=21, signature_window=42),
            policy_node=lambda h, m: (0.44, 0.0),
            identity="bank",
            run_dir=Path("example"),
        )
        bounds = Boundaries(np.array([0.06, 0.98]), np.full(2, -10.0), np.full(2, 10.0), None, alpha=0.01)
        grid = SimpleNamespace(bank=bank, identity="grid", boundaries=bounds)
        study = Study(starts=(None,), runs=(11, 12), signals=self.settings)
        signals = estimate_signals(prices, self.settings, bank, bounds)
        changed = prices.copy()
        changed.iloc[1031:] *= 10
        after = estimate_signals(changed, self.settings, bank, bounds)
        pd.testing.assert_frame_equal(signals.query("t<=1030"), after.query("t<=1030"))
        row = signals.iloc[5]
        logp = np.log(prices.to_numpy())
        path = logp[row.t - self.settings.local_history : row.t + 1]
        estimate = estimate_endpoints(path[None, :], self.settings, 21, first_log_price=logp[0], t=row.t, h_se=row.H_se)
        for key in ("H", "sigma", "a", "mu"):
            self.assertAlmostEqual(estimate[key].iloc[0], row[key], places=11)
        days = np.ones((2, len(signals)))
        days[0, -1] = 0
        report = compare(self.root, grid, study, prices, signals, days)
        self.assertIsNone(fixed_reference(self.root, grid, study, report))
        fixed = replace(study, signals=replace(self.settings, h_regularization="fixed"))
        self.assertNotIn("h_regularization", _profile(self.root, grid, fixed)[1]["signals"])
        legacy = estimate_signals(prices, fixed.signals, bank, bounds).drop(columns=["H_se", "H_lambda"])
        original = compare(self.root, grid, fixed, prices, legacy, days)
        self.assertNotEqual(original.directory, report.directory)
        reference = fixed_reference(self.root, grid, study, report)
        self.assertEqual(reference.directory, original.directory)
        scores, stats = regularization_tables(report, self.settings, reference)
        self.assertIn("Адаптивный", scores.to_html())
        self.assertIn("λ = 0.4", stats.to_html())
        summary = regularization_summary(report).iloc[0]
        self.assertEqual(summary.node_nonhalf, summary.signals)
        self.assertEqual(summary.early, summary.signals - 0.5)
        self.assertEqual(summary.no_entry, 0.5)
        dates = dict(start=prices.index[-5], end=prices.index[-3])
        calibration = rs_calibration(64, self.root, paths=50)
        with patch("market.history.rs_calibration", return_value=calibration):
            prepared = signal_history(report, **dates, prepare=True, prices=prices)
        with (
            patch("market.history.fractional_noise", side_effect=AssertionError),
            patch("market.history.rs_calibration", side_effect=AssertionError),
            patch("market.history.load_prices", side_effect=AssertionError),
        ):
            history = signal_history(load_report(self.root, grid, study), **dates)
            pd.testing.assert_frame_equal(history.intervals, prepared.intervals)
            self.assertTrue(history.intervals.n_paths.eq(1000).all())
            self.assertIn("H_raw_low", history.intervals)
            self.assertNotIn("H_low", history.intervals)
            self.assertEqual(len(plot_h_history(history).axes), 1)
            self.assertEqual(len(plot_parameter_history(history).axes), 3)
