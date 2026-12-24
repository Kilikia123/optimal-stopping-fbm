"""Notebook 05 diagnostics from saved CSVs, without executing notebook cells."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from market.candidate4 import Report
from market.diagnostics import PARAMETERS, REGIMES, _parameter_means, build_diagnostics
from visualization import diagnostics as plots


def saved_report(root):
    dates = pd.bdate_range("1999-12-27", periods=30, name="date")
    config = {"runs": [11, 12], "delay": 1, "D": 21}
    (root / "config.json").write_text(json.dumps({"config": config}))
    # Include one pre-start entry and two closes after the last eligible signal.
    signals = dates[:-2].insert(0, dates[0] - pd.offsets.BDay())
    regimes = ["hold", "cash", "cash", "policy", "policy", "hold", "hold", "hold", "policy"]
    regimes += ["hold"] * (len(signals) - len(regimes) - 1) + ["policy"]
    frames = []
    for run in config["runs"]:
        regime = pd.Series(regimes)
        mu = regime.map({"cash": -0.1, "policy": 0.0, "hold": 0.1})
        sigma = np.linspace(0.01, 0.05, len(regime))
        tau = regime.map({"cash": 0.0, "hold": 21.0})
        tau.iloc[8:] = np.nan
        tau.loc[regime == "policy"] = [0 if run == 11 else 1, 21, 20, np.nan]
        frames.append(
            pd.DataFrame(
                {
                    "run": run,
                    "signal_date": signals,
                    "regime": regime,
                    "tau_day": tau,
                    "status": np.select([tau.isna(), tau.eq(0)], ["open_at_end", "no_entry"], "completed"),
                    "H": 0.5,
                    "H_raw": 0.5,
                    "a": mu * sigma,
                    "sigma": sigma,
                    "local": mu * sigma,
                    "old": 0.003,
                    "weight": 1.0,
                    "mu": mu,
                    "mu1": -0.1,
                    "mu2": 0.1,
                }
            )
        )
    decisions = pd.concat(frames)
    daily = {}
    for key, offset in [("since_1999", 0), ("since_2000", 5)]:
        (root / key).mkdir()
        decisions.loc[decisions.signal_date >= signals[offset]].to_csv(
            root / key / "decisions.csv", index=False
        )
        daily[key] = pd.DataFrame(index=dates[offset:])
    return Report(root, daily, pd.DataFrame(), pd.DataFrame())


class DiagnosticTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(plt.close, "all")
        self.report = saved_report(Path(tmp.name))

    def analyze(self, **kw):
        return build_diagnostics(self.report, mean_block=1, n_boot=100, **kw)

    def test_calendar_and_runs_are_not_counted_twice(self):
        result = self.analyze()
        self.assertEqual(len(result.signals), 28)
        self.assertEqual(result.annual.signals.to_dict(), {1999: 5, 2000: 23})
        self.assertEqual(result.periods.signals.to_list(), [28, 23, 5, 23])
        self.assertEqual(result.periods.loc["decade_1990", "switches"], 2)
        np.testing.assert_allclose(result.periods[[r + "_share" for r in REGIMES]].sum(axis=1), 1)
        for key, row in result.periods.iterrows():
            lengths = result.episodes.loc[key].days
            self.assertEqual(lengths.sum(), row.signals)
            self.assertEqual(len(lengths), row.switches + 1)
            matrix = result.transitions.loc[key]
            self.assertEqual(matrix["count"].sum(), row.signals - 1)
            self.assertEqual(
                matrix["count"].sum() - sum(matrix.loc[(r, r), "count"] for r in REGIMES), row.switches
            )
            sums = matrix.probability.groupby(level=0).sum(min_count=1)
            np.testing.assert_allclose(sums.dropna(), 1)
        self.assertEqual(result.episodes.loc["decade_1990"].days.to_list(), [2, 2, 1])
        self.assertEqual(result.durations.loc[("since_1999", "cash"), "median"], 2)
        self.assertEqual(result.transitions.loc[("decade_1990", "cash", "policy"), "probability"], 0.5)
        self.assertTrue(result.transitions.loc[("decade_1990", "hold")].probability.isna().all())

    def test_only_policy_stops_include_open_and_run_dispersion(self):
        data = self.analyze()
        stats = data.regression.loc["since_1999"]
        np.testing.assert_allclose(stats["mean"], [0.5, 1.5, 1, 1])
        np.testing.assert_allclose(stats.share_mean, [0.125, 0.375, 0.25, 0.25])
        self.assertEqual(stats.loc["no_entry", "min"], 0)
        self.assertEqual(stats.loc["no_entry", "max"], 1)
        self.assertEqual(data.stops.loc[("since_1999", 12), 1], 1)
        self.assertEqual(data.stops.loc[("since_1999", 11), "open"], 1)
        self.assertEqual(data.stops.loc[("since_1999", 11), 21], 1)
        self.assertTrue((data.stops.loc["since_1999"].sum(axis=1) == 4).all())

    def test_date_selection_clips_spells_and_handles_absent_regimes(self):
        baseline = self.analyze()
        with self.assertWarnsRegex(UserWarning, "ДИ"):
            result = self.analyze(start="1999-12-31", end="2000-01-03")
        self.assertEqual(result.periods.loc["selected", "signals"], 2)
        self.assertEqual(result.episodes.loc["selected"].days.to_list(), [2])
        self.assertTrue(result.regression.loc["selected"].share_mean.isna().all())
        self.assertTrue(np.isnan(result.parameters.loc["selected", "mu_low"]))
        self.assertAlmostEqual(result.parameters.loc["selected", "mu"], 0.1)
        self.assertNotEqual(result.directory, baseline.directory)
        pd.testing.assert_frame_equal(result.parameters.drop(index="selected"), baseline.parameters)
        self.assertEqual(len(plots.plot_stops(result).axes), 1)
        with self.assertRaisesRegex(ValueError, "нет сигналов"):
            self.analyze(start="2010-01-01")

    def test_joint_bootstrap_matches_explicit_circular_resampling(self):
        frame = self.analyze().signals
        kwargs = {"mean_block": 4, "n_boot": 101, "seed": 18}
        actual = _parameter_means(frame, **kwargs)
        self.assertEqual(actual, _parameter_means(frame, **kwargs))
        rng = np.random.default_rng(18)
        draws = [[] for _ in range(101)]
        while active := [i for i, draw in enumerate(draws) if len(draw) < len(frame)]:
            starts = rng.integers(len(frame), size=len(active))
            lengths = rng.geometric(0.25, size=len(active))
            for i, first, size in zip(active, starts, lengths, strict=True):
                draws[i].extend((first + np.arange(size)) % len(frame))
        indices = np.array([row[: len(frame)] for row in draws])
        for name in PARAMETERS:
            means = frame[name].to_numpy()[indices].mean(axis=1)
            self.assertAlmostEqual(actual[name], frame[name].mean())
            np.testing.assert_allclose(
                [actual[name + "_low"], actual[name + "_high"]],
                np.quantile(means, [0.025, 0.975]),
                atol=1e-14,
            )
        self.assertNotAlmostEqual(actual["mu"], frame.a.mean() / frame.sigma.mean())

    def test_corrupt_run_or_overlap_is_rejected(self):
        file = self.report.directory / "since_1999" / "decisions.csv"
        original = pd.read_csv(file, float_precision="round_trip")
        original.iloc[:-1].to_csv(file, index=False)
        with self.assertRaisesRegex(ValueError, "номера обучений"):
            self.analyze()
        frame = original.copy()
        frame.loc[2, "H"] = 0.6
        frame.to_csv(file, index=False)
        with self.assertRaisesRegex(ValueError, "между обучениями"):
            self.analyze()
        original.loc[12, "H"] = 0.6
        original.to_csv(file, index=False)
        with self.assertRaisesRegex(ValueError, "общих датах"):
            self.analyze()

    def test_report_outputs_are_self_contained(self):
        result = self.analyze()
        result.save()
        csv = pd.read_csv(result.directory / "periods.csv", index_col="period")
        self.assertEqual(csv.loc["since_1999", "switches"], 5)
        for table in (
            plots.regime_table,
            plots.duration_table,
            plots.recent_episodes,
            plots.regression_table,
            plots.parameter_table,
        ):
            self.assertIn("<table", table(result).to_html())
        for draw in (
            plots.plot_regimes,
            plots.plot_transitions,
            plots.plot_stops,
            plots.plot_intervals,
            plots.plot_estimates,
            plots.plot_boundaries,
        ):
            fig = draw(result)
            self.assertTrue(fig.axes)
        self.assertEqual(len(list(result.directory.glob("*.png"))), 6)
