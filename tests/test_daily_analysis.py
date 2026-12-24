"""Statistical comparisons and date-specific notebook 05 plots without a notebook kernel."""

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
from estimation.candidate4 import estimate_endpoints, estimate_signals
from estimation.rs_bootstrap import whittle_calibration
from market.candidate4 import Study, _profile, _report, compare, load_report
from market.h_blocks import h_block_analysis, save_block_analysis
from market.history import interval_dates, parameter_intervals, signal_history
from market.portfolio import portfolio_metrics
from market.significance import BLOCKS, holm, metric_significance, paired_draws
from visualization.candidate4 import (
    block_table,
    plot_decades,
    plot_h_blocks,
    plot_h_history,
    plot_parameter_history,
    plot_regime_map,
    significance_table,
)


class SignificanceTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.daily = pd.DataFrame(
            100 * np.exp(np.random.default_rng(42).normal(0, 0.01, (600, 3)).cumsum(axis=0)),
            columns=["buy_hold", "model_11", "model_12"],
        )

    def test_paired_statistics_match_explicit_resampled_paths(self):
        r = np.diff(np.log(self.daily.to_numpy()), axis=0)
        indices = np.random.default_rng(4).integers(len(r), size=(4, len(r)))
        sums = np.c_[r, r**2][indices].sum(axis=1)
        with patch("market.significance.stationary_bootstrap_sums", return_value=sums) as draw:
            result = paired_draws(self.daily, 63, len(indices), 42)
        draw.assert_called_once()
        np.testing.assert_array_equal(draw.call_args.args[0], np.c_[r, r**2])
        for i, index in enumerate(indices):
            wealth = np.exp(np.vstack([np.zeros(r.shape[1]), r[index]]).cumsum(axis=0))
            scores = portfolio_metrics(pd.DataFrame(wealth, columns=self.daily.columns))
            expected = scores.iloc[1:].mean() - scores.iloc[0]
            for name, value in expected.items():
                self.assertAlmostEqual(result[name][i], value)

    def test_identical_strategies_no_significance_and_missing_sharpe(self):
        daily = self.daily.copy()
        daily["model_11"] = daily["model_12"] = daily.buy_hold
        report = _report(self.root, {"since_1970": daily, "since_2000": daily.iloc[250:]})
        with patch("market.significance.N_BOOT", 100):
            table = metric_significance(report)
            self.assertEqual(len(table), 6 * len(BLOCKS))
            self.assertTrue(table.p_value.eq(1).all())
            self.assertTrue(table.p_holm.eq(1).all())
            self.assertFalse(table.significant.any())
            np.testing.assert_allclose(table[["low", "high", "delta"]], 0, atol=1e-14)
            flat = _report(self.root, {"since_1970": daily * 0 + 100})
            self.assertTrue(
                np.isnan(metric_significance(flat).loc[(63, "since_1970", "sharpe"), "p_value"])
            )

    def test_holm_family_and_saved_test_replay(self):
        np.testing.assert_allclose(holm([0.01, 0.1, 0.007, 0.03]), [0.03, 0.1, 0.028, 0.06])
        report = _report(self.root, {"since_1970": self.daily, "since_2000": self.daily.iloc[200:]})
        with patch("market.significance.N_BOOT", 200):
            table = metric_significance(report)
            pd.testing.assert_frame_equal(table, metric_significance(report))
            for block in BLOCKS:
                np.testing.assert_allclose(table.loc[block].p_holm, holm(table.loc[block].p_value))
            with patch("market.significance.paired_draws", side_effect=AssertionError):
                pd.testing.assert_frame_equal(table, metric_significance(report, plots_only=True))
            self.assertIn("p Холма", significance_table(table).to_html())
            report.difference.iloc[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "не соответствуют"):
                metric_significance(report, plots_only=True)


class DailyHistoryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(plt.close, "all")
        self.study = Study(starts=("1999-01-01", "1999-03-01"), runs=(11, 12))
        bank = SimpleNamespace(
            D=21,
            cfg=Config(n_fine=21, n_exercise=21, signature_window=42),
            policy_node=lambda h, m: (0.5, 0.0),
            identity="bank",
            run_dir=Path("example"),
        )
        self.bounds = Boundaries(
            np.array([0.06, 0.98]), np.full(2, -0.15), np.full(2, 0.15), None, alpha=0.01
        )
        grid = SimpleNamespace(bank=bank, identity="grid", boundaries=self.bounds)
        self.grid = grid
        self.root = Path(tmp.name)
        self.prices = pd.Series(
            100 * np.exp(np.random.default_rng(12).normal(0, 0.01, 1160).cumsum()),
            index=pd.bdate_range("1995-01-02", periods=1160, name="date"),
        )
        self.signals = estimate_signals(self.prices, self.study.signals, bank, self.bounds)
        tau = np.where(self.signals.regime == "cash", 0.0, 21.0)
        tau[self.signals.t + 1 + tau >= len(self.prices)] = np.nan
        self.report = compare(
            Path(tmp.name), grid, self.study, self.prices, self.signals, np.stack([tau, tau])
        )

    def test_endpoint_estimates_reproduce_daily_estimates_with_prefix(self):
        logp = np.log(self.prices.to_numpy())
        settings = self.study.signals
        for row in self.signals.iloc[::15].itertuples():
            path = logp[row.t - settings.local_history : row.t + 1]
            estimate = estimate_endpoints(path[None, :], settings, 21, first_log_price=logp[0], t=row.t)
            for key in ("H", "sigma", "a", "mu"):
                self.assertAlmostEqual(estimate[key].iloc[0], getattr(row, key), places=11)

    def test_date_selection_repeatability_and_no_future(self):
        dates = pd.bdate_range("1940-01-01", periods=18000)
        chosen = interval_dates(dates)
        self.assertEqual((chosen[0], chosen[-1]), (dates[0], dates[-1]))
        self.assertLessEqual(np.diff(dates.get_indexer(chosen)).max(), 252)
        self.assertEqual(len(interval_dates(dates[:14364])), 60)
        self.assertTrue(interval_dates(dates[:8]).equals(dates[:8]))
        anchors = self.signals.iloc[[30, 45]].set_index("signal_date")
        changed = self.prices.copy()
        changed.loc[changed.index > anchors.index[-1]] *= 10
        state = np.random.get_state()  # noqa: NPY002
        first = parameter_intervals(anchors, self.prices, self.study.signals, 21)
        np.testing.assert_equal(np.random.get_state(), state)  # noqa: NPY002
        second = parameter_intervals(anchors, changed, self.study.signals, 21)
        pd.testing.assert_frame_equal(first, second)
        self.assertTrue(first.n_paths.eq(200).all())
        for key in ("H", "a", "sigma", "mu"):
            self.assertTrue((first[key + "_low"] < first[key + "_high"]).all())

    def test_three_figures_rebuild_without_prices_or_simulations(self):
        days = self.prices.index[-12:-2]
        kwargs = dict(start=days[0], end=days[-1])
        with self.assertRaises(FileNotFoundError):
            signal_history(self.report, **kwargs)
        with self.assertRaisesRegex(ValueError, "версией цен"):
            signal_history(self.report, prepare=True, prices=2 * self.prices, **kwargs)
        prepared = signal_history(self.report, prepare=True, prices=self.prices, **kwargs)
        with (
            patch("market.history.simulate_log_prices", side_effect=AssertionError),
            patch("market.history.load_prices", side_effect=AssertionError),
        ):
            history = signal_history(self.report, **kwargs)
            pd.testing.assert_frame_equal(history.intervals, prepared.intervals)
            self.assertEqual(len(history.signals), len(days))
            parameters = plot_parameter_history(history)
            self.assertEqual([ax.get_ylabel() for ax in parameters.axes], ["H", "a", "sigma", "mu"])
            for ax in parameters.axes:
                self.assertEqual(len(ax.collections[0].get_segments()), len(days))
            regimes = plot_regime_map(history, self.bounds)
            self.assertAlmostEqual(sum(bar.get_width() for bar in regimes.axes[1].patches), 1)
            self.assertEqual(sum(len(c.get_offsets()) for c in regimes.axes[0].collections[3:]), len(days))
            decades = plot_decades(history)
            self.assertAlmostEqual(sum(bar.get_height() for bar in decades.axes[0].patches), 1)
            self.assertEqual(len(list(history.directory.glob("*.png"))), 3)

    def test_whittle_daily_bands_replay_and_overlapping_periods(self):
        opts = replace(
            self.study.signals, h_estimator="whittle", h_regularization="adaptive",
            h_window=64, vol_window=32, drift_window=40, trend_window=10, h_bootstrap_paths=8,
        )
        study = replace(self.study, signals=opts)
        raw = estimate_signals(self.prices, opts, self.grid.bank, self.bounds, workers=1)
        logp = np.log(self.prices.to_numpy())
        row = raw.iloc[5]
        path = logp[row.t - opts.local_history : row.t + 1]
        point = estimate_endpoints(path[None, :], opts, 21, first_log_price=logp[0], t=row.t, h_se=row.H_se)
        for key in ("H", "sigma", "a", "mu"):
            self.assertAlmostEqual(point[key].iloc[0], row[key], places=11)
        tau = np.where(raw.regime == "cash", 0.0, 21.0)
        tau[raw.t + 1 + tau >= len(self.prices)] = np.nan
        report = compare(self.root, self.grid, study, self.prices, raw, np.stack([tau, tau]))
        for mode in ("fixed", "adaptive"):
            rs = replace(study, signals=replace(opts, h_regularization=mode, h_estimator="rs"))
            other = replace(study, signals=replace(opts, h_regularization=mode))
            old_id, legacy = _profile(self.root, self.grid, rs)
            self.assertNotIn("h_estimator", legacy["signals"])
            self.assertNotEqual(old_id, _profile(self.root, self.grid, other)[0])

        cal = whittle_calibration(opts.h_window, self.root, paths=100)
        with patch("market.history.whittle_calibration", return_value=cal):
            prepared = signal_history(report, prepare=True, prices=self.prices)
        self.assertEqual(len(prepared.h_intervals), len(prepared.signals))
        self.assertGreater(len(prepared.h_intervals), len(prepared.intervals))
        with (
            patch("market.history.load_prices", side_effect=AssertionError),
            patch("market.history.whittle_calibration", side_effect=AssertionError),
            patch("market.history.fractional_noise", side_effect=AssertionError),
        ):
            saved = load_report(self.root, self.grid, study)
            history = signal_history(saved)
            pd.testing.assert_frame_equal(history.h_intervals, prepared.h_intervals)
            ax, = plot_h_history(history).axes
            self.assertIn("Whittle", " ".join(ax.get_legend_handles_labels()[1]))
            panels = plot_parameter_history(history).axes
            self.assertEqual([ax.get_ylabel() for ax in panels], ["a", "sigma", "mu"])
            for panel in panels:
                self.assertEqual(len(panel.collections[0].get_paths()), 1)
                for dots in panel.collections[1:]:
                    self.assertEqual(len(dots.get_offsets()), len(history.intervals))
            blocks = h_block_analysis(saved)
            folder = save_block_analysis(blocks, saved.directory)
            self.assertEqual(len(list(folder.glob("*.csv"))), 3)
            self.assertIn("Вдали от 0,5", block_table(blocks).to_html())
            plot_h_blocks(blocks, folder)
            self.assertEqual(len(list(folder.glob("*.png"))), 2)
            self.assertEqual(blocks.decades.far.sum(), blocks.groups.iloc[3].signals)
            for period, counts in blocks.regimes.iterrows():
                rows = blocks.groups.loc[period]
                self.assertEqual(counts.signals, len(saved.daily[period]) - 2)
                self.assertEqual(counts.policy, rows.loc[["below", "middle", "above"], "signals"].sum())
                self.assertEqual(rows.loc["far", "signals"], rows.loc["below", "signals"] + rows.loc["above", "signals"])
        bad = prepared.h_intervals.iloc[1:]
        bad.to_csv(history.directory / "h_intervals.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Даты интервалов"):
            signal_history(saved)
