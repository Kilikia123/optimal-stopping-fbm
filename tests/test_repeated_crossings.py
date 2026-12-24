"""Threshold checks on hand-built moments, without paths or model fitting."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from boundary_analysis.monotone import fit_monotone_boundaries
from boundary_analysis.preparation import boundary_object, complete_boundary_grid, prepare_boundary_grids
from boundary_analysis.relative import relative_boundaries
from tuning.config import TuningConfig


def observations():
    rows = []
    for h in (0.06, 0.3, 0.5, 0.98):
        for mu in range(-4, 5):
            # At H=.06 the two tails oscillate around alpha * V(0) = .1.
            cost = [1.0, 0.11, 0.09, 0.11, 0.0] if h == 0.06 else [1.0, 0.3, 0.2, 0.05, 0.0]
            noise = 0.02 if h == 0.06 and 1 <= abs(mu) <= 3 else 0.0
            value = max(0, mu) + cost[abs(mu)]
            rows.append(
                dict(
                    H=h,
                    mu=mu,
                    V=value,
                    SE=noise,
                    n=80000,
                    complete=True,
                    paired_gain=value - mu,
                    paired_SE=noise,
                    paired_n=80000,
                    paired_complete=True,
                )
            )
    return pd.DataFrame(rows)


def boundaries(data, resolve=True):
    return relative_boundaries(data, T=1.0, alpha=0.1, gain_mode="paired", resolve_repeats=resolve).set_index(
        "H", drop=False
    )


class RepeatedCrossingTests(unittest.TestCase):
    def test_strict_default_and_both_extrema(self):
        data = observations()
        original = relative_boundaries(data, T=1.0, alpha=0.1, gain_mode="paired").set_index("H", drop=False)
        recovered = boundaries(data)
        pd.testing.assert_frame_equal(original.iloc[1:], recovered.loc[:, original.columns].iloc[1:])
        for side, sign in ((1, -1), (2, 1)):
            key = f"mu{side}_"
            self.assertEqual(original.loc[0.06, key + "status"], "multiple_transitions")
            self.assertTrue(np.isnan(original.loc[0.06, key + "raw"]))
            row = recovered.loc[0.06]
            self.assertEqual(row[key + "original_status"], "multiple_transitions")
            self.assertEqual(row[key + "crossings"], 3)
            self.assertEqual(row[key + "band_check"], "compatible")
            self.assertEqual(row[key + "status"], "localized_grid")
            self.assertEqual(row[key + "raw"], 2 * sign)
            self.assertEqual((row[key + "low"], row[key + "high"]), (-4, 0) if side == 1 else (0, 4))
            self.assertEqual(recovered.loc[0.5, key + "status"], "analytic")
            self.assertEqual(recovered.loc[0.5, key + "raw"], 0)

    def test_paired_gain_and_uncertain_endpoints(self):
        data = observations()
        data.loc[(data.H == 0.06) & (data.mu == -4), "SE"] = 0.1
        data.loc[(data.H == 0.06) & (data.mu == 2), "paired_gain"] = 0.2
        row = boundaries(data).loc[0.06]
        self.assertEqual(row.mu1_band_check, "uncertain_endpoints")
        self.assertTrue(np.isnan(row.mu1_raw))
        self.assertEqual(row.mu2_crossings, 1)
        self.assertEqual(row.mu2_raw, 4)
        data.loc[(data.H == 0.06) & (data.mu == 0), "SE"] = 1.0
        row = boundaries(data).loc[0.06]
        self.assertEqual(row.mu1_band_check, "insufficient_precision")
        self.assertTrue(np.isnan(row.mu1_raw))
        self.assertEqual(row.mu2_status, "insufficient_precision")
        narrow = observations().query("-1 <= mu <= 1")
        self.assertEqual(boundaries(narrow).loc[0.3, "mu1_status"], "expand_window")

    def test_certified_reversal_cannot_be_interpolated(self):
        data = observations()
        data.loc[data.H == 0.06, "H"] = 0.4
        data.loc[data.H == 0.4, ["SE", "paired_SE"]] = 0.0
        raw = boundaries(data).reset_index(drop=True)
        for side in (1, 2):
            row = raw[raw.H == 0.4].iloc[0]
            self.assertEqual(row[f"mu{side}_band_check"], "conflicting_signs")
            self.assertEqual(row[f"mu{side}_status"], "multiple_transitions")
        with self.assertRaisesRegex(ValueError, "H=0.4"):
            complete_boundary_grid(fit_monotone_boundaries(raw))

    def test_report_and_resume(self):
        config = TuningConfig(alphas=(0.1,), resolve_repeats=True)
        with (
            TemporaryDirectory() as tmp,
            patch("boundary_analysis.preparation.load_experiment_statistics", return_value=({}, observations())),
        ):
            frames = prepare_boundary_grids(None, tmp, config)
            prepare_boundary_grids(None, tmp, config)
            report = pd.read_csv(Path(tmp) / "repeated_crossings.csv")
            self.assertEqual(report.crossings.tolist(), [3, 3])
            self.assertTrue(report.band_check.eq("compatible").all())
            obj = boundary_object(frames[0.1], 0.1)
            for side in (1, 2):
                self.assertEqual(obj.statuses[side][0], "fitted_recovered")
            with self.assertRaisesRegex(ValueError, "new TUNING_ID"):
                prepare_boundary_grids(None, tmp, TuningConfig(alphas=(0.1,)))
