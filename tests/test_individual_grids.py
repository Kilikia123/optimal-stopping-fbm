"""Individual-grid integrity, incremental pilots, selection and consumers."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from config import Config
from experiments.adaptive import (RangeSearchConfig, expansion_sides, grids_from_boundaries,
                                  prepare_adaptive_grid)
from experiments.configuration import _cfg
from experiments.policy_bank import PolicyBank, ValueTable
from experiments.statistics import load_experiment, load_experiment_statistics
from experiments.training import run_experiment
from boundary_analysis.relative import relative_boundaries
from boundary_analysis.monotone import fit_monotone_boundaries
from boundary_analysis.preparation import complete_boundary_grid
from boundary_analysis.curves import Boundaries, CASH, HOLD, POLICY
from market.backtest import decide_block
from estimation.types import ParamEstimate
from tuning.cache import DecisionCache
from tuning.config import TuningConfig
from tuning.scenarios import scenarios, synthetic_market
from tuning.runner import run_synthetic_tuning
from tuning.frozen import load_frozen_selection


def small_cfg():
    return Config(n_fine=4, n_exercise=2, M_train=32, M_test=64, K=1, seed=102,
                  H_grid=(.3, .5, .7), mu_grid_by_h={
                      .3: (-2., -1., 0., 1., 2.), .5: (-1., 0., 1.),
                      .7: (-3., -2., -1., 0., 1., 2., 3.)})


def ideal_nodes(cfg):
    rows = []
    for h in cfg.H_grid:
        c = 0 if h == .5 else .5
        for mu in cfg.mu_values(h):
            v = max(0, .5 * mu + c, mu)
            rows.append(dict(H=h, mu=mu, V=v, SE=0., n=64, complete=True,
                             paired_gain=v-mu, paired_SE=0., paired_n=64, paired_complete=True))
    nodes = pd.DataFrame(rows)
    nodes.attrs.update(expected_H=cfg.H_grid, expected_mu=cfg.mu_grid,
                       expected_mu_by_h=cfg.mu_grid_by_h, family_size=cfg.node_count)
    return nodes


class ConfigTests(unittest.TestCase):
    def test_rectangular_wire_and_hash_are_unchanged(self):
        plain = Config(H_grid=(.3,.5), mu_grid=(-1.,0.,1.))
        self.assertNotIn('mu_grid_by_h', plain.to_dict())
        ragged = plain.replace(mu_grid_by_h={.3:(-2.,0.,2.), .5:(-1.,0.,1.)})
        self.assertEqual(plain.hash, ragged.hash)
        raw = json.loads(json.dumps(ragged.to_dict()))
        restored = _cfg({'config': raw})
        self.assertEqual(restored, ragged)
        self.assertEqual(restored.mu_values(.3), (-2.,0.,2.))
        self.assertEqual(restored.node_count, 6)

    def test_invalid_local_maps(self):
        for grid in ({.3:(-1.,0.,1.)}, {.3:(-1.,1.),.5:(-1.,0.,1.)},
                     {.3:(0.,-1.,1.),.5:(-1.,0.,1.)},
                     {.3:(-1.,0.,np.nan),.5:(-1.,0.,1.)}):
            with self.assertRaises(ValueError): Config(H_grid=(.3,.5),mu_grid_by_h=grid)


class BankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name)/'bank'
        cls.cfg = small_cfg()
        run_experiment(cls.cfg, cls.path, batch_size=16, M_validation=32)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_loading_completeness_and_paired_statistics(self):
        manifest, nodes = load_experiment_statistics(self.path,gain_mode='paired')
        self.assertEqual(manifest['family_size'],15)
        self.assertEqual(len(nodes),15)
        self.assertTrue(nodes.complete.all() and nodes.paired_complete.all())
        self.assertEqual({h:tuple(m) for h,m in nodes.attrs['expected_mu_by_h'].items()},self.cfg.mu_grid_by_h)
        _, _, bounds=load_experiment(self.path,epsilon=.1)
        self.assertEqual(bounds.query('H == .5').window_low.tolist(),[-1.,-1.])
        with patch('adapter.simulate_paths',side_effect=AssertionError('recomputed')):
            run_experiment(self.cfg,self.path,batch_size=16,M_validation=32)

    def test_bank_and_value_lookup_use_the_selected_row(self):
        bank=PolicyBank(self.path); values=ValueTable.from_run(self.path)
        self.assertEqual(bank.coverage(),1.)
        self.assertEqual(bank.nearest_node(.49,2.5),(.5,1.))
        self.assertEqual(values.nearest_node(.49,2.5),(.5,1.))
        self.assertTrue(np.isnan(values.value(.49,2.5)))
        with self.assertRaisesRegex(ValueError,'local mu range'): bank.nearest(.49,2.5)
        self.assertEqual(bank.nearest_node(.69,2.5),values.nearest_node(.69,2.5))

    def test_middle_regime_rejects_missing_range_but_cash_hold_work(self):
        bank=PolicyBank(self.path); values=ValueTable.from_run(self.path)
        boundary=Boundaries(np.array([.3,.5,.7]),np.array([-10.,-10.,-10.]),
                            np.array([10.,10.,10.]),.1)
        est=ParamEstimate(0,.05,.5,2.,.5,0,.01,32,2,'rs')
        with self.assertRaisesRegex(ValueError,'local mu range'):
            decide_block(np.array([0,.01,.02]),est,bank,boundary,values)
        b=Boundaries.brownian()
        self.assertEqual(decide_block(np.array([0,.01,.02]),est,bank,b,values).regime,HOLD)
        est=ParamEstimate(0,.05,.5,-2.,.5,0,.01,32,2,'rs')
        self.assertEqual(decide_block(np.array([0,.01,.02]),est,bank,b,values).regime,CASH)

    def test_missing_declared_node_is_not_an_intentional_gap(self):
        data=ideal_nodes(self.cfg)
        full=relative_boundaries(data,T=1.,alpha=.1,gain_mode='paired')
        self.assertEqual(full.attrs['family_size'],15)
        self.assertTrue(full.mu2_status.isin(['localized_grid','analytic']).all())
        incomplete=data.drop(data.index[0])
        table=relative_boundaries(incomplete,T=1.,alpha=.1,gain_mode='paired').set_index('H')
        self.assertEqual(table.loc[.3,'mu1_status'],'incomplete_test')
        invalid=data.copy(); invalid.loc[invalid.H.eq(.5)&invalid.mu.eq(1.),'mu']=2.
        with self.assertRaisesRegex(ValueError,'per-H'):relative_boundaries(invalid,T=1.)

    def test_small_tuning_and_frozen_backtest_with_individual_bank(self):
        config=TuningConfig(H_windows=(32,),drift_windows=(4,),sigma_windows=(8,),
                            methods=('rs',),alphas=(.1,),true_H=(.3,.5,.7),
                            stationary_mu=(-.5,.5),profiles=('drift12',),D=2,
                            coarse_replicates=2,validation_replicates=2,test_replicates=2,
                            coarse_months=2,validation_months=2,test_months=2,top_k=1)
        with tempfile.TemporaryDirectory() as d:
            with patch('boundary_analysis.preparation.load_experiment_statistics',
                       return_value=({},ideal_nodes(self.cfg))):
                result=run_synthetic_tuning(self.path,d,config)
            self.assertEqual(len(result['test']),1)
            selection=load_frozen_selection(d)
            bank=PolicyBank(self.path)
            rng=np.random.default_rng(9)
            logp=np.r_[0,np.cumsum(rng.normal(0,.01,48))]
            backtest=selection.backtest(logp,pd.date_range('2000-01-01',periods=49),
                                         bank=bank,values=ValueTable.from_run(self.path))
            self.assertTrue(len(backtest)>0)
            for row in backtest.itertuples():
                self.assertIn(row.node_mu,self.cfg.mu_values(row.node_H))
            from visualization.relative import plot_relative_boundaries
            import matplotlib.pyplot as plt
            figure=plot_relative_boundaries(fit_monotone_boundaries(relative_boundaries(
                ideal_nodes(self.cfg),T=1.,alpha=.1,gain_mode='paired')),alpha=.1)
            figure.savefig(Path(d)/'boundaries.png')
            self.assertTrue((Path(d)/'boundaries.png').exists())
            plt.close('all')


class PilotTests(unittest.TestCase):
    def test_append_selected_nodes_reuses_existing_policies_and_moments(self):
        cfg=Config(n_fine=4,n_exercise=2,M_train=16,M_test=32,K=1,H_grid=(.3,.5),
                   mu_grid=(-2.,-1.,0.,1.,2.))
        with tempfile.TemporaryDirectory() as d:
            run_experiment(cfg,d,batch_size=16,M_validation=16,selected_nodes=[(.3,0.)])
            before={p:p.read_bytes() for folder in ['policies','states','nodes']
                    for p in (Path(d)/folder).glob('*.json')}
            run_experiment(cfg,d,batch_size=16,M_validation=16,
                           selected_nodes=[(.3,0.),(.3,1.),(.3,2.)])
            self.assertEqual(before,{p:p.read_bytes() for p in before})
            _,nodes=load_experiment_statistics(d,gain_mode='paired')
            self.assertEqual(len(nodes),3)
            with self.assertRaises(ValueError):
                run_experiment(cfg,d,selected_nodes=[(.5,3.)])

    def test_expansion_direction_and_precision_failure(self):
        nodes=pd.DataFrame(dict(H=[.3]*3,mu=[-1.,0.,1.],V=[.1,1.,2.],paired_gain=[2.,1.,.1]))
        nodes['n']=64
        nodes['paired_n']=64
        nodes['SE']=0.
        nodes['paired_SE']=0.
        row=dict(H=.3,alpha=.1,epsilon=.05,mu1_status='expand_window',mu2_status='expand_window')
        self.assertEqual(expansion_sides(pd.DataFrame([row]),nodes),(True,True))
        row['mu1_status']='localized_grid'
        self.assertEqual(expansion_sides(pd.DataFrame([row]),nodes),(False,True))
        row['mu2_status']='insufficient_precision'
        with self.assertRaisesRegex(ValueError,'insufficient_precision'):
            expansion_sides(pd.DataFrame([row]),nodes)

    def test_expand_for_interval_even_when_point_crossing_is_inside(self):
        nodes=pd.DataFrame(dict(H=[.3]*3,mu=[-1.,0.,1.],V=[0.,1.,2.],
                                paired_gain=[2.,1.,-.05],n=[64]*3,paired_n=[64]*3,
                                SE=[0.]*3,paired_SE=[.2]*3))
        row=dict(H=.3,alpha=.05,epsilon=.05,mu1_status='localized_grid',mu2_status='expand_window')
        self.assertEqual(expansion_sides(pd.DataFrame([row]),nodes),(False,True))

    def test_envelopes_neighbours_round_outward_at_every_h(self):
        cfg=Config(H_grid=(.3,.5,.7),mu_grid=tuple(np.arange(-3.,3.01,.25)))
        frame=fit_monotone_boundaries(relative_boundaries(ideal_nodes(cfg),T=1.,alpha=.1,gain_mode='paired'))
        settings=RangeSearchConfig(dense_step=.01)
        grids=grids_from_boundaries([frame],settings)
        self.assertAlmostEqual(min(grids[.5]), np.floor((frame.mu1_low.min() - .5) * 100) / 100)
        self.assertAlmostEqual(max(grids[.5]), np.ceil((frame.mu2_high.max() + .5) * 100) / 100)
        self.assertGreaterEqual(max(grids[.3]),frame.mu2_high.max()+.5-1e-10)
        for grid in grids.values():
            self.assertIn(0.,grid)
            np.testing.assert_allclose(np.diff(grid),.01)

    def test_fresh_pilot_local_expansion_freeze_and_resume(self):
        cfg=Config(n_fine=4,n_exercise=2,M_train=16,M_test=32,K=1,seed=77,
                   H_grid=(.3,.5,.7),mu_grid=(-1.,0.,1.))
        settings=RangeSearchConfig(alphas=(.1,),initial_min=-1.,initial_max=1.,
                                  pilot_step=.25,expansion=2.,limit=5.,dense_step=.05)
        visited=[]
        def ideal_saved(path,**kw):
            manifest=json.loads((Path(path)/'experiment.json').read_text())
            pilot_cfg=_cfg(manifest)
            data=ideal_nodes(pilot_cfg)
            selected=set(visited)
            data=data.loc[[(h,m) in selected for h,m in zip(data.H,data.mu)]].copy()
            return manifest,data
        def fake_run(config,path,**kw):
            visited.extend(node for node in kw['selected_nodes'] if node not in visited)
        # Boundary value c=0.5 crosses within [-1,1]; move one H's right
        # crossing to 2 so only that row must expand to 3, not double to 2.
        original=ideal_saved
        def shifted(path,**kw):
            manifest,data=original(path,**kw)
            mask=data.H.eq(.3)
            mu=data.loc[mask,'mu'].to_numpy()
            data.loc[mask,'V']=np.maximum.reduce([np.zeros(len(mu)),.8+.6*mu,mu])
            data.loc[mask,'paired_gain']=data.loc[mask,'V']-mu
            return manifest,data
        with tempfile.TemporaryDirectory() as d:
            with patch('experiments.adaptive.run_experiment',side_effect=fake_run),\
                 patch('experiments.adaptive.load_experiment_statistics',side_effect=shifted):
                result,summary=prepare_adaptive_grid(cfg,d,pilot_seed=78,settings=settings,
                                                    batch_size=16,M_validation=16)
            self.assertTrue(any(h==.3 and m>1 for h,m in visited))
            self.assertFalse(any(h==.7 and m>1 for h,m in visited))
            self.assertTrue((Path(d)/'grid_selection.json').exists())
            self.assertEqual(result.node_count,int(summary.nodes.sum()))
            with patch('experiments.adaptive.run_experiment',side_effect=AssertionError('pilot rerun')):
                again,_=prepare_adaptive_grid(cfg,d,pilot_seed=78,settings=settings,
                                              batch_size=16,M_validation=16)
            self.assertEqual(again,result)
            with self.assertRaisesRegex(ValueError,'settings/source'):
                prepare_adaptive_grid(cfg,d,pilot_seed=79,settings=settings,batch_size=16,M_validation=16)

    def test_search_limit_stops_without_freezing_main_grid(self):
        cfg=Config(n_fine=4,n_exercise=2,M_train=16,M_test=32,K=1,seed=80,
                   H_grid=(.3,.5),mu_grid=(-1.,0.,1.))
        settings=RangeSearchConfig(alphas=(.1,),initial_min=-1.,initial_max=1.,limit=3.)
        maxima=[]
        def fake_run(config,path,**kw):
            maxima.append(max(mu for h,mu in kw['selected_nodes']))
        def fake_saved(path,**kw):
            manifest=json.loads((Path(path)/'experiment.json').read_text())
            return manifest,ideal_nodes(_cfg(manifest))
        with tempfile.TemporaryDirectory() as d:
            with patch('experiments.adaptive.run_experiment',side_effect=fake_run),\
                 patch('experiments.adaptive.load_experiment_statistics',side_effect=fake_saved),\
                 patch('experiments.adaptive.expansion_sides',return_value=(False,True)):
                with self.assertRaisesRegex(ValueError,'reached'):
                    prepare_adaptive_grid(cfg,d,pilot_seed=81,settings=settings,batch_size=16,M_validation=16)
            self.assertEqual(maxima,[1.,3.])
            self.assertFalse((Path(d)/'grid_selection.json').exists())


if __name__=='__main__':unittest.main()
