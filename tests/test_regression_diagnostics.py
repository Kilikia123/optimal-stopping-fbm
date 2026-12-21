"""Small independent checks; no notebooks or production bank are executed."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from config import Config
from experiments.policy import FixedPolicy
from experiments.regression_diagnostics import (
    GaussianFBM, RegressionDiagnosticConfig, conditional_check, evaluate_node,
    policy_trace, regression_metrics, run_regression_diagnostics,
)
from infrastructure.identity import digest, node_key


class MathematicalTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(n_fine=8, n_exercise=4, K=2)
        self.policy = FixedPolicy(np.zeros((3, self.cfg.sig_dim)), np.array([.01, -.02, .03]), False)

    def test_suffix_targets_match_direct_forward_replay(self):
        X = GaussianFBM(self.cfg, .3).draw(30, .2, np.random.default_rng(42))
        trace = policy_trace(X, self.policy, self.cfg)
        np.testing.assert_array_equal(trace['stop_index'], self.policy.decide(X, self.cfg))
        payoff = X[:, self.cfg.exercise_index]
        for j in range(3):
            for i in range(len(X)):
                day = 3
                for future in range(j+1, 3):
                    if trace['prediction'][i, future] <= payoff[i, future]:
                        day = future
                        break
                self.assertEqual(trace['target'][i, j], payoff[i, day])
        stopped = FixedPolicy(self.policy.coefficients, self.policy.intercepts, True)
        inactive = policy_trace(X, stopped, self.cfg)
        self.assertFalse(inactive['active'].any())
        np.testing.assert_array_equal(inactive['target'], trace['target'])
        # Alter only unobserved values; predictions at the prefix cannot change.
        changed = X.copy()
        changed[:, 3:] += 20
        other = policy_trace(changed, self.policy, self.cfg)
        np.testing.assert_allclose(other['prediction'][:, 0], trace['prediction'][:, 0])

    def test_conditional_gaussian_matches_full_covariance_formula(self):
        generator = GaussianFBM(self.cfg, .3)
        prefix = np.array([0., .1, -.02, .03])
        mu = .2
        mean, factor = generator.conditional_distribution(prefix, mu)
        k = len(prefix)-1
        C = generator.covariance
        weights = np.linalg.solve(C[:k, :k], C[:k, k:]).T
        expected = mu*self.cfg.times[k+1:] + weights @ (prefix[1:]-mu*self.cfg.times[1:k+1])
        covariance = C[k:, k:]-weights @ C[:k, k:]
        np.testing.assert_allclose(mean, expected, atol=1e-12)
        np.testing.assert_allclose(factor @ factor.T, covariance, atol=1e-12)
        first = generator.conditional_draw(prefix, mu, 5, np.random.default_rng(3))
        second = generator.conditional_draw(prefix, mu, 5, np.random.default_rng(3))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:, :len(prefix)], np.tile(prefix, (5, 1)))

    def test_brownian_last_continuation_has_analytic_mean(self):
        generator = GaussianFBM(self.cfg, .5)
        prefix = np.linspace(0, .15, 7)  # exercise date 3, at fine-grid index 6
        mu = .4
        mean, _ = generator.conditional_distribution(prefix, mu)
        self.assertAlmostEqual(mean[-1]-prefix[-1], mu*(self.cfg.T-self.cfg.exercise_times[2]), places=12)
        settings = RegressionDiagnosticConfig(H_values=(.5,), n_inner=1024, dates=(3,))
        record = conditional_check(prefix, self.policy, self.cfg, generator, mu, 3, settings, 15)
        expected = mu*(self.cfg.T-self.cfg.exercise_times[2])
        self.assertLess(abs(record['reference_gain']-expected), 5*record['conditional_se'])
        self.assertEqual(record['regression_action'], 'stop')

    def test_metrics_and_empty_active_group(self):
        metrics = regression_metrics(np.array([1., 2.]), np.array([1., 2.]))
        self.assertEqual(metrics['rmse'], 0)
        self.assertEqual(metrics['r2'], 1)
        settings = RegressionDiagnosticConfig(H_values=(.5,), n_test=16, dates=(1,), batch_size=8)
        stopped = FixedPolicy(self.policy.coefficients, self.policy.intercepts, True)
        result = evaluate_node(stopped, self.cfg, .5, 0., settings, 3)
        active = [r for r in result['metrics'] if r['view'] == 'active']
        self.assertTrue(all(r['n'] == 0 and r['r2'] is None for r in active))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.bank = root/'bank'
        self.output = root/'diagnostics'
        (self.bank/'policies').mkdir(parents=True)
        cfg = Config(n_fine=8, n_exercise=4, K=2, H_grid=(.3, .5), mu_grid=(-.5, 0., .5))
        self.manifest = dict(config=cfg.to_dict(), seeds={'0.3': dict(train=1, validation=2, test=3)})
        (self.bank/'experiment.json').write_text(json.dumps(self.manifest))
        policy = FixedPolicy(np.zeros((3, cfg.sig_dim)), np.zeros(3), False)
        for h in cfg.H_grid:
            for mu in cfg.mu_grid:
                artifact = dict(identity=digest(self.manifest), policy=policy.to_dict())
                (self.bank/'policies'/f'{node_key(h,mu)}.json').write_text(json.dumps(artifact))
        self.settings = RegressionDiagnosticConfig(
            H_values=(.3, .5), mu_values=(-.5, 0., .5), n_test=32,
            n_outer=2, n_inner=16, dates=(1,3), batch_size=16, bins=3,
        )

    def test_resume_and_read_only_cache_validation(self):
        from experiments.regression_diagnostics import evaluate_node as real_evaluate
        calls = []
        def interrupted(*args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('interrupted')
            return real_evaluate(*args)
        with patch('experiments.regression_diagnostics.evaluate_node', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                run_regression_diagnostics(self.bank, self.output, settings=self.settings)
        self.assertEqual(len(list((self.output/'checkpoints').glob('quick*'))), 1)
        with patch('experiments.regression_diagnostics.evaluate_node', wraps=real_evaluate) as evaluate:
            result = run_regression_diagnostics(self.bank, self.output, settings=self.settings)
            self.assertEqual(evaluate.call_count, 5)
        self.assertEqual(len(result['metrics']), 6*3*2)
        self.assertEqual(len(result['conditional']), 2*2*2)
        metadata = json.loads((self.output/'metadata.json').read_text())
        seeds = list(metadata['inputs']['seeds'].values())
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(set(seeds).isdisjoint({1, 2, 3}))
        with patch('experiments.regression_diagnostics.GaussianFBM', side_effect=AssertionError('no generation')):
            cached = run_regression_diagnostics(self.bank, self.output, settings=self.settings, plots_only=True)
        self.assertEqual(len(cached['conditional']), len(result['conditional']))
        from visualization.regression import plot_metrics, plot_calibration, plot_conditional
        import matplotlib.pyplot as plt
        figures = [plot_metrics(result['metrics']),
                   plot_calibration(result['calibration'], .5, 0., 1),
                   plot_conditional(result['conditional'], .5, 1)]
        for figure in figures:
            figure.canvas.draw()
            plt.close(figure)
        with self.assertRaisesRegex(ValueError, 'changed'):
            run_regression_diagnostics(self.bank, self.output, settings=replace(self.settings, seed=7))
        csv = self.output/'metrics.csv'
        csv.write_text(csv.read_text()+'\n')
        with self.assertRaisesRegex(ValueError, 'output changed'):
            run_regression_diagnostics(self.bank, self.output, settings=self.settings, plots_only=True)

    def test_wrong_date_node_and_corrupt_checkpoint(self):
        with self.assertRaisesRegex(ValueError, 'before the forced final'):
            run_regression_diagnostics(self.bank, self.output, settings=replace(self.settings, dates=(4,)))
        with self.assertRaisesRegex(ValueError, 'exact trained node'):
            run_regression_diagnostics(self.bank, self.output, settings=replace(self.settings, H_values=(.4,)))
        run_regression_diagnostics(self.bank, self.output, settings=self.settings)
        path = next((self.output/'checkpoints').glob('conditional*'))
        content = json.loads(path.read_text());content['payload']['prediction'] = 999
        path.write_text(json.dumps(content))
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            run_regression_diagnostics(self.bank, self.output, settings=self.settings)


if __name__ == '__main__':
    unittest.main()
