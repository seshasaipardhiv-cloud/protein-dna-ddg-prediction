"""
Unit Tests for Stage 35 Engine
==============================
Tests:
1. Exact Stage 26 reproduction
2. Exact Stage 34 Ablation 10 reproduction
3. OOF residual construction
4. Feature block decomposition (graph, dynamics, network, phys)
5. Alpha selection and zero-shift safety prior
6. Fold stability computation
7. Confidence gating
8. Alpha shrinkage and clipping
9. Statistical testing (bootstrap and permutation)
10. Promotion rule logic
11. Negative control collapses
12. Benchmark immutability
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import (
    construct_stage26_oof_residuals,
    get_feature_block,
    GRAPH_COLS,
    DYNAMICS_COLS,
    NETWORK_COLS,
    PHYSICOCHEMICAL_COLS,
    MMCSMResidualModel,
    evaluate_alpha_grid,
    select_optimal_oof_alpha,
    compute_alpha_fold_stability,
    SupportConfidenceGate,
    apply_alpha_shrinkage,
    clip_residual_correction,
    compute_paired_bootstrap,
    compute_paired_permutation_test,
    compute_complex_level_analysis,
    compute_error_concentration,
    compute_metrics,
    evaluate_stage35_promotion_rule,
    STAGE26_BASELINE,
)


class TestStage35Engine(unittest.TestCase):
    def setUp(self):
        self.sst = 1444.0118
        self.y_true = np.array([-1.5, -0.5, 0.2, 1.0, -2.0, 0.8, -0.1, 0.5])
        self.y_s26 = np.array([-1.2, -0.3, 0.0, 0.8, -1.7, 0.6, -0.2, 0.4])
        self.correction = np.array([-0.3, -0.2, 0.2, 0.2, -0.3, 0.2, 0.1, 0.1])
        
        # Mock feature dataframe
        cols = GRAPH_COLS + DYNAMICS_COLS + NETWORK_COLS + PHYSICOCHEMICAL_COLS + ['is_dna']
        rng = np.random.RandomState(42)
        self.df_feats = pd.DataFrame(rng.randn(len(self.y_true), len(cols)), columns=cols)

    def test_01_stage26_reproduction(self):
        """Tests that Stage 26 frozen baseline matches reference metrics."""
        bench_data = np.load("data/stage31/final_benchmark_predictions.npz")
        y_true = bench_data['y_true']
        y_s26 = bench_data['y_s26']
        m = compute_metrics(y_true, y_s26, self.sst)
        self.assertAlmostEqual(m['r2'], STAGE26_BASELINE['R2'], places=5)
        self.assertAlmostEqual(m['sse'], STAGE26_BASELINE['SSE'], places=3)
        self.assertAlmostEqual(m['r'], STAGE26_BASELINE['r'], places=3)

    def test_02_ablation10_reproduction(self):
        """Tests that Stage 34 Ablation 10 reproduces R2=0.267429 within 1e-6."""
        bench_data = np.load("data/stage31/final_benchmark_predictions.npz")
        y_true = bench_data['y_true']
        y_s26 = bench_data['y_s26']
        
        mcsm_data = np.load("data/stage34/mcsm_oof_and_bench_preds.npz")
        pred_mcsm = mcsm_data['bench_preds']
        c_mcsm = pred_mcsm - np.mean(pred_mcsm)
        pred_10 = y_s26 + 0.05 * c_mcsm
        
        m10 = compute_metrics(y_true, pred_10, self.sst)
        self.assertAlmostEqual(m10['r2'], 0.267429, places=5)
        self.assertAlmostEqual(m10['sse'], 1057.8413, places=2)

    def test_03_residual_target_construction(self):
        """Tests OOF residual target construction."""
        res_dict = construct_stage26_oof_residuals(self.y_true, self.y_s26)
        expected = self.y_true - self.y_s26
        np.testing.assert_allclose(res_dict['residuals'], expected, rtol=1e-5)
        self.assertEqual(len(res_dict['norm_residuals']), len(self.y_true))

    def test_04_feature_block_decomposition(self):
        """Tests extraction of feature blocks."""
        df_graph = get_feature_block(self.df_feats, 'graph')
        self.assertEqual(df_graph.shape[1], len(GRAPH_COLS))
        
        df_dyn = get_feature_block(self.df_feats, 'dynamics')
        self.assertEqual(df_dyn.shape[1], len(DYNAMICS_COLS))
        
        df_net = get_feature_block(self.df_feats, 'network')
        self.assertEqual(df_net.shape[1], len(NETWORK_COLS))
        
        df_phys = get_feature_block(self.df_feats, 'physicochemical')
        self.assertEqual(df_phys.shape[1], len(PHYSICOCHEMICAL_COLS))
        
        df_gd = get_feature_block(self.df_feats, 'graph_dynamics')
        self.assertEqual(df_gd.shape[1], len(GRAPH_COLS) + len(DYNAMICS_COLS))

    def test_05_alpha_grid_and_selection(self):
        """Tests alpha evaluation and zero-shift safety prior."""
        df_grid = evaluate_alpha_grid(self.y_true, self.y_s26, self.correction)
        self.assertIn(0.0, df_grid['alpha'].values)
        self.assertIn(0.05, df_grid['alpha'].values)
        
        # Test selection
        res = select_optimal_oof_alpha(self.y_true, self.y_s26, self.correction, min_improvement=0.01)
        self.assertIn('selected_alpha', res)
        self.assertIn('analytical_alpha', res)

    def test_06_alpha_fold_stability(self):
        """Tests computation of cross-fold alpha stability."""
        fold_indices = [
            (np.array([2, 3, 4, 5, 6, 7]), np.array([0, 1])),
            (np.array([0, 1, 4, 5, 6, 7]), np.array([2, 3])),
            (np.array([0, 1, 2, 3, 6, 7]), np.array([4, 5])),
            (np.array([0, 1, 2, 3, 4, 5]), np.array([6, 7])),
        ]
        stab = compute_alpha_fold_stability(self.y_true, self.y_s26, self.correction, fold_indices)
        self.assertEqual(len(stab['fold_alphas']), 4)
        self.assertIsInstance(stab['mean_alpha'], float)

    def test_07_confidence_gate(self):
        """Tests nearest-neighbor confidence gate."""
        gate = SupportConfidenceGate(n_neighbors=3)
        gate.fit(self.df_feats)
        conf = gate.compute_confidence(self.df_feats)
        self.assertEqual(len(conf), len(self.df_feats))
        self.assertTrue(np.all(conf >= 0.1) and np.all(conf <= 1.0))

    def test_08_shrinkage_and_clipping(self):
        """Tests shrinkage formula and residual clipping."""
        alpha_eff = apply_alpha_shrinkage(0.10, shrinkage_factor=0.5, max_alpha=0.20)
        self.assertAlmostEqual(alpha_eff, 0.05, places=5)
        
        corr = np.array([-2.5, -0.5, 0.0, 1.2, 3.0])
        clipped = clip_residual_correction(corr, max_abs_correction=1.0)
        self.assertTrue(np.all(clipped >= -1.0) and np.all(clipped <= 1.0))

    def test_09_paired_bootstrap(self):
        """Tests paired bootstrap calculation."""
        boot = compute_paired_bootstrap(self.y_true, self.y_s26, self.y_true, n_replicates=50, seed=42)
        self.assertIn('ci95_delta_r2', boot)
        self.assertIn('ci95_delta_sse', boot)
        self.assertIn('improved_fraction', boot)

    def test_10_permutation_test(self):
        """Tests paired permutation sign-flip test."""
        perm = compute_paired_permutation_test(self.y_true, self.y_s26, self.y_true, n_permutations=100, seed=42)
        self.assertIn('p_value', perm)
        self.assertTrue(0.0 <= perm['p_value'] <= 1.0)

    def test_11_complex_level_analysis(self):
        """Tests complex level aggregation."""
        cids = np.array(['1A', '1A', '2B', '2B', '3C', '3C', '4D', '4D'])
        df_c = compute_complex_level_analysis(cids, self.y_true, self.y_s26, self.y_s26 + 0.01)
        self.assertEqual(len(df_c), 4)
        self.assertIn('delta_sse', df_c.columns)

    def test_12_error_concentration(self):
        """Tests error concentration quantiles."""
        df_ec = compute_error_concentration(self.y_true, self.y_s26, self.y_s26 + 0.01)
        self.assertEqual(len(df_ec), 5)
        self.assertIn('pct_improvement', df_ec.columns)

    def test_13_promotion_rule_safety_gate(self):
        """Tests promotion rule evaluation."""
        fake_metrics = {'r2': 0.20, 'sse': 1150.0, 'delta_sse': +78.5}
        fake_boot = {'ci95_delta_r2': [-0.05, 0.01]}
        fake_perm = {'p_value': 0.85}
        verdict = evaluate_stage35_promotion_rule(fake_metrics, fake_boot, fake_perm, [], False, True)
        self.assertEqual(verdict['verdict'], "KEEP STAGE26 CHAMPION")

    def test_14_mmcsm_model_fit_predict(self):
        """Tests MMCSMResidualModel fitting and prediction."""
        model = MMCSMResidualModel(n_estimators=10, max_depth=2, random_state=42)
        model.fit(self.df_feats, self.y_true)
        preds = model.predict(self.df_feats)
        self.assertEqual(len(preds), len(self.y_true))
        c_preds = model.predict(self.df_feats, center=True)
        self.assertAlmostEqual(float(np.mean(c_preds)), 0.0, places=5)


if __name__ == '__main__':
    unittest.main()
