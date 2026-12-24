"""Whittle estimates, confidence sets and isolated block returns."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import zeta

from estimation.candidate4 import SignalSettings
from estimation.rs_bootstrap import rs_calibration, standard_errors, whittle_calibration, whittle_draws
from estimation.whittle import invert_whittle, whittle
from market.h_blocks import _groups, _outcomes


class WhittleTests(TestCase):
    def test_profile_matches_direct_full_spectrum_on_even_and_odd_windows(self):
        for n in (63, 64, 504):
            x = np.random.default_rng(n).standard_normal(n)
            u = np.arange(1, n) / n
            periodogram = np.abs(np.fft.fft(x)[1:]) ** 2 / n

            def objective(h, u=u, periodogram=periodogram):
                power = 1 + 2 * h
                g = np.sin(np.pi * u) ** 2 * (zeta(power, u) + zeta(power, 1 - u))
                return np.log(np.mean(periodogram / g)) + np.log(g).mean()

            ref = minimize_scalar(objective, bounds=(0.06, 0.98), method="bounded", options={"xatol": 1e-10})
            actual = whittle(np.stack([x, 0.33 + 2 * x]), None, n)
            np.testing.assert_allclose(actual, ref.x, atol=1e-7)
            # Ignore all observations outside the window, including the next session.
            extended = np.r_[900, x, -900]
            self.assertAlmostEqual(whittle(extended, [n + 1], n)[0], actual[0], places=12)
        with self.assertRaises(ValueError):
            whittle(np.ones((1, 64)), None, 64)

    def test_confidence_set_interpolation_edges_gaps_and_empty(self):
        grid = np.array([0.1, 0.2, 0.3])
        bands = np.array([[0, 1], [1, 2], [0, 1]])
        lo, hi, flags = invert_whittle([0.5, 1.5, 3, 1], (grid, bands))
        np.testing.assert_allclose(lo, [0.1, 0.15, np.nan, 0.1])
        np.testing.assert_allclose(hi, [0.3, 0.25, np.nan, 0.3])
        self.assertEqual(list(flags), ["edge+disconnected", "ok", "empty", "edge"])

    def test_different_cache_keys_and_independent_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rs_calibration(64, root, paths=300, seed=82)
            grid, bands = whittle_calibration(64, root, paths=300, seed=82)
            self.assertEqual(len(list(root.glob("quantiles_*.npz"))), 2)
            for h in (0.3, 0.5, 0.7):
                low, high = bands[grid == h][0]
                draws = whittle_draws(h, 64, 1500, [73, int(h * 100)])
                self.assertTrue(0.89 < np.mean((low <= draws) & (draws <= high)) < 0.995)
            for method in ("rs", "whittle"):
                settings = SignalSettings(h_estimator=method, h_window=64, h_bootstrap_paths=32)
                errors = standard_errors(np.array([1010]), np.array([0.63]), settings, cache_dir=root)
            expected = whittle_draws(0.63, 64, 32, [421, 1010]).std(ddof=1)
            self.assertAlmostEqual(errors[0], expected)
            self.assertEqual(len([p for p in root.iterdir() if p.is_dir()]), 2)


class BlockTests(TestCase):
    def test_strict_cutoffs_apply_to_policy_only(self):
        frame = pd.DataFrame({"H": [0.43, 0.45, 0.55, 0.56, 0.4, 0.6], "regime": ["policy"] * 4 + ["cash", "hold"]})
        groups = _groups(frame)
        self.assertEqual(list(frame.index[groups["far"]]), [0, 3])
        self.assertEqual(list(frame.index[groups["middle"]]), [1, 2])

    def test_same_execution_dates_final_fee_refusal_and_unfinished_blocks(self):
        dates = pd.bdate_range("2000-01-03", periods=6)
        price = np.array([0.0, -0.5, -0.4, -0.1, 0.15, 0.2])
        cost = 0.002
        # The saved benchmark already pays once on the first and last close-to-close return.
        panel = pd.DataFrame({"buy_hold": 100 * np.exp(price - cost * np.array([0, 1, 1, 1, 1, 2]))}, index=dates)
        tau = pd.DataFrame([[0, 1], [3, 3], [1, np.nan]], index=dates[:3])
        result = _outcomes(tau.index, tau, panel, d=3, delay=1, cost=cost)
        self.assertEqual((result["signals"], result["complete"], result["entries"]), (3, 2, 1.5))
        self.assertAlmostEqual(result["days"], 7 / 3)
        self.assertAlmostEqual(result["early_share"], 1 / 3)
        self.assertAlmostEqual(result["model"], (0.1 + 2 * 0.6 - 6 * cost) / 4)
        self.assertAlmostEqual(result["buy_hold"], (0.65 + 0.6) / 2 - 2 * cost)
        self.assertAlmostEqual(result["delta"], result["model"] - result["buy_hold"])
        self.assertTrue(np.isnan(_outcomes(tau.index[2:], tau, panel, 3, 1, cost)["model"]))
