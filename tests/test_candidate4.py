"""Cross-checks for the fixed-alpha and daily candidate 4 workflow. No kernels."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular, toeplitz
from sklearn.linear_model import Ridge

import adapter
from boundary_analysis.curves import Boundaries
from boundary_analysis.selected import build_grid, load_grid
from config import Config
from estimation.candidate4 import SignalSettings, estimate_signals
from estimation.hurst import rs_hurst
from experiments.control_variate import fit_controls, train_required, training_seed
from experiments.policy import FixedPolicy, rolling_signatures
from infrastructure.identity import digest
from market.candidate4 import Study, compare, load_report
from market.portfolio import daily_portfolio, decisions, period_start, portfolio_metrics, stopping_days


def series(n):
    rng = np.random.default_rng(42)
    return pd.Series(
        100 * np.exp(rng.normal(0.0001, 0.011, n).cumsum()),
        index=pd.bdate_range("1995-01-02", periods=n),
    )


class SelectionTests(TestCase):
    def test_paired_grid_round_trip_and_integrity(self):
        cfg = Config(
            n_fine=21,
            n_exercise=21,
            signature_window=42,
            H_grid=(0.3, 0.5, 0.7),
            mu_grid=(-2.0, -1.0, 0.0, 1.0, 2.0),
        )
        rows = []
        for h in cfg.H_grid:
            for mu in cfg.mu_grid:
                v = max(0.0, 0.5 * mu + (0.5 if h != 0.5 else 0.0), mu)
                rows.append(
                    dict(
                        H=h,
                        mu=mu,
                        V=v,
                        SE=0.0,
                        n=64,
                        complete=True,
                        paired_gain=v - mu,
                        paired_SE=0.0,
                        paired_n=64,
                        paired_complete=True,
                    )
                )
        with (
            TemporaryDirectory() as tmp,
            patch(
                "boundary_analysis.preparation.load_experiment_statistics",
                return_value=({}, pd.DataFrame(rows)),
            ),
        ):
            root = Path(tmp)
            data = {"config": cfg.to_dict()}
            run = root / "runs" / "example"
            run.mkdir(parents=True)
            (run / "experiment.json").write_text(json.dumps(data))
            (run.parent / "active.json").write_text(
                json.dumps(dict(run_id="example", tuning_id="unused", identity=digest(data)))
            )
            first = build_grid(root, alpha=0.01)
            self.assertEqual(first.identity, load_grid(root).identity)
            self.assertEqual(first.boundaries.mu2_at(0.5), 0.0)
            self.assertEqual(first.boundaries.regime(0.5, 0.0), "cash")
            with self.assertRaises(ValueError):
                build_grid(root, alpha=1.0)
            self.assertEqual(first.identity, load_grid(root).identity)
            second = build_grid(root, alpha=0.02)
            self.assertNotEqual(first.identity, second.identity)
            self.assertEqual(load_grid(root).boundaries.alpha, 0.02)
            Path(second.boundaries.source).write_text("broken")
            with self.assertRaises(ValueError):
                load_grid(root)


class RegressionTests(TestCase):
    def test_control_matches_direct_backward_ridge(self):
        cfg = Config(n_exercise=5, n_fine=5, signature_window=9, K=4, M_train=450, ridge=1e-9)
        h = 0.46
        mus = [-0.07, 0.08]
        coef, bias = fit_controls(h, mus, 11, cfg)
        paths, _ = adapter.simulate_paths(h, cfg, training_seed(h, 11))
        w, d = cfg.history_steps, cfg.n_exercise
        k = np.arange(w + d)
        cov = ((k + 1.0) ** (2 * h) + abs(k - 1.0) ** (2 * h) - 2 * k ** (2 * h)) / 2
        L = np.linalg.cholesky(toeplitz(cov)) * d ** (-h)
        z = solve_triangular(L, np.diff(paths, axis=1).T, lower=True).T
        adj = np.column_stack((np.zeros(len(z)), np.cumsum(z[:, w:] * np.diag(L)[w:], axis=1)))
        for i, mu in enumerate(mus):
            x = adapter.drifted(paths, mu, cfg)
            features = rolling_signatures(x, cfg)
            payoff = x[:, w:] - adj
            value = payoff[:, -1].copy()
            for j in reversed(range(d)):
                target = value - payoff[:, j]
                f = features[:, j]
                pred = Ridge(alpha=cfg.ridge).fit(f, target).predict(f)
                np.testing.assert_allclose(f @ coef[i, j] + bias[i, j], pred, atol=2e-8)
                stop = pred <= 0
                value[stop] = payoff[stop, j]

    def test_cache_adds_only_missing_nodes(self):
        cfg = Config(n_exercise=3, n_fine=3, signature_window=4, K=2, M_train=128)
        bank = SimpleNamespace(cfg=cfg, identity="bank")
        with TemporaryDirectory() as tmp:
            a = train_required(bank, [(0.45, 0.0)], (11,), tmp)
            with patch("experiments.control_variate.fit_controls", wraps=fit_controls) as fit:
                b = train_required(bank, [(0.45, 0.0), (0.45, 0.01)], (11,), tmp)
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(fit.call_args.args[1], [0.01])
                train_required(bank, [(0.45, 0.0), (0.45, 0.01)], (11,), tmp)
                self.assertEqual(fit.call_count, 1)
            np.testing.assert_array_equal(a[11][0.45, 0.0].coefficients, b[11][0.45, 0.0].coefficients)


class SignalTests(TestCase):
    def test_future_prices_cannot_change_past_estimates(self):
        prices = series(1090)
        cfg = Config(n_exercise=21, n_fine=21, signature_window=42)
        bank = SimpleNamespace(cfg=cfg, D=21, policy_node=lambda h, m: (0.5, 0.0))
        bounds = Boundaries(np.array([0.06, 0.98]), np.array([-2.0, -2.0]), np.array([2.0, 2.0]), 0.01)
        a = estimate_signals(prices, SignalSettings(), bank, bounds)
        changed = prices.copy()
        changed.iloc[1031:] *= 10
        b = estimate_signals(changed, SignalSettings(), bank, bounds)
        pd.testing.assert_frame_equal(a.query("t<=1030"), b.query("t<=1030"))
        row = a.query("t==1030").iloc[0]
        logp = np.log(prices.to_numpy()[:1031])
        self.assertAlmostEqual(row.H_raw, rs_hurst(np.diff(logp)[-504:]))
        self.assertAlmostEqual(row.sigma, np.diff(logp)[-252:].std(ddof=1) * 21**row.H)
        p = (prices > prices.rolling(204).mean()).iloc[905:1031].mean()
        local = (logp[-1] - logp[-205]) * 21 / 204
        old = (logp[-205] - logp[0]) * 21 / (1030 - 204)
        self.assertAlmostEqual(row.a, old + max((2 * p - 1) * np.sign(local), 0) ** 4 * (local - old))
        self.assertEqual(period_start(prices, a, None, 21, 1), 1029)

    def test_cash_hold_stop_zero_and_missing_future(self):
        cfg = Config(n_exercise=3, n_fine=3, signature_window=4, K=2)
        prices = series(11)
        signals = pd.DataFrame(
            dict(
                t=[4, 5, 6, 7, 8],
                sigma=1.0,
                regime=["cash", "hold", "policy", "policy", "policy"],
                node_H=[np.nan, np.nan, 0.5, 0.5, 0.5],
                node_mu=[np.nan, np.nan, 0.0, 0.1, 0.1],
            )
        )

        def fixed(b):
            return FixedPolicy(np.zeros((3, cfg.sig_dim)), np.array(b), False, 4)

        models = {11: {(0.5, 0.0): fixed([0.0, 1.0, 1.0]), (0.5, 0.1): fixed([1.0, 1.0, -1.0])}}
        days = stopping_days(prices, signals, models, cfg, 1)[0]
        np.testing.assert_equal(days, [0, 3, 0, 2, np.nan])
        frame = decisions(prices, signals, days, 1)
        self.assertEqual(frame.stopped_at_zero.tolist(), [False, False, True, False, False])
        self.assertEqual(frame.sale_date.iloc[3], prices.index[10])
        self.assertTrue(pd.isna(frame.sale_date.iloc[4]))
        self.assertEqual(frame.status.iloc[4], "open_at_end")

    def test_stop_depends_only_on_observed_window(self):
        cfg = Config(n_exercise=3, n_fine=3, signature_window=4, K=2)
        prices = series(12)
        signals = pd.DataFrame(dict(t=[4], sigma=1.0, regime=["policy"], node_H=[0.5], node_mu=[0.0]))
        coef = np.zeros((3, cfg.sig_dim))
        coef[:, 2] = 1.0
        models = {11: {(0.5, 0.0): FixedPolicy(coef, np.array([1.0, -1.0, 0.0]), False, 4)}}
        a = stopping_days(prices, signals, models, cfg, 1)
        prices.iloc[6:] *= 100
        np.testing.assert_equal(a, [[1.0]])
        np.testing.assert_equal(a, stopping_days(prices, signals, models, cfg, 1))


class PortfolioTests(TestCase):
    def test_adjacent_positions_and_final_exit(self):
        prices = series(20)
        signals = pd.DataFrame(dict(t=np.arange(0, 18)))
        days = np.array([[3.0] * 18, [0.0] * 18])
        daily = daily_portfolio(prices, signals, days, (11, 12), 3, 3, 1, 0.0005)
        np.testing.assert_allclose(daily.buy_hold, daily.model_11)
        np.testing.assert_allclose(daily.model_12, 100.0)
        self.assertAlmostEqual(
            daily.buy_hold.iloc[-1], 100 * prices.iloc[-1] / prices.iloc[3] * np.exp(-0.001)
        )

    def test_delay_and_independent_sleeves(self):
        prices = pd.Series([50.0, 50.0, 50.0, 100.0, 200.0, 300.0, 600.0])
        signals = pd.DataFrame(dict(t=np.arange(4)))
        # From close 3 only the second sleeve holds. It exits after close 5.
        daily = daily_portfolio(prices, signals, np.array([[0, 2, 0, 0]]), (11,), 3, 2, 2, 0.0)
        np.testing.assert_allclose(daily.model_11, [100, 150, 200, 200])
        np.testing.assert_allclose(daily.buy_hold, [100, 200, 300, 600])

    def test_three_metrics(self):
        vals = np.array([0.03, -0.01, 0.005, -0.02])
        daily = pd.DataFrame({"value": 100 * np.exp(np.r_[0.0, vals.cumsum()]), "cash": 100})
        scores = portfolio_metrics(daily)
        self.assertEqual(list(scores), ["mean_log_21d", "cagr", "sharpe"])
        self.assertAlmostEqual(scores.loc["value", "mean_log_21d"], 21 * vals.mean())
        self.assertAlmostEqual(scores.loc["value", "cagr"], (daily.value.iloc[-1] / 100) ** 63 - 1)
        self.assertAlmostEqual(
            scores.loc["value", "sharpe"], np.sqrt(252) * vals.mean() / vals.std(ddof=1)
        )
        self.assertTrue(np.isnan(scores.loc["cash", "sharpe"]))

    def test_saved_report_uses_same_settings_and_both_periods(self):
        dates = pd.bdate_range("1965-01-01", "2000-02-01").drop(pd.Timestamp("1970-01-01"))
        prices = series(len(dates)).set_axis(dates)
        cfg = Config(n_exercise=21, n_fine=21, signature_window=42)
        bank = SimpleNamespace(cfg=cfg, D=21, identity="bank", run_dir=Path("example"))
        grid = SimpleNamespace(identity="grid", bank=bank, boundaries=SimpleNamespace(alpha=0.01))
        t = np.arange(1008, len(prices) - 2)
        signals = pd.DataFrame(dict(t=t, regime="hold"))
        tau = np.full((2, len(t)), 21.0)
        tau[:, t + 22 >= len(prices)] = np.nan
        study = Study(runs=(11, 12))
        with TemporaryDirectory() as tmp:
            report = compare(tmp, grid, study, prices, signals, tau)
            again = load_report(tmp, grid, study)
            self.assertEqual(list(again.daily), ["since_1970", "since_2000"])
            for name, first in [("since_1970", "1970-01-02"), ("since_2000", "2000-01-03")]:
                panel = again.daily[name]
                self.assertEqual(panel.index[0], pd.Timestamp(first))
                np.testing.assert_allclose(panel.iloc[0], 100.0)
                expected = 100 * prices.iloc[-1] / prices.loc[first] * np.exp(-2 * study.cost)
                np.testing.assert_allclose(panel.iloc[-1], expected)
                self.assertTrue((report.directory / name / "metrics.csv").is_file())
            self.assertFalse((report.directory / "full_history").exists())
            np.testing.assert_allclose(again.comparison, report.comparison, atol=1.0e-10)
            np.testing.assert_allclose(again.difference, 0.0, atol=1.0e-10)
            with self.assertRaises(FileNotFoundError):
                load_report(tmp, grid, Study(cost=0.001, runs=(11, 12)))
