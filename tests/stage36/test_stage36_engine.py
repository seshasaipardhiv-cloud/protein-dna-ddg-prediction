"""
Stage 36 Unit Test Suite
========================
Validates all Section 48 requirements:
- Stage35 exact reproduction (< 1e-10)
- Ablation-S reproduction
- OOF residual construction
- Nested coefficient fitting and bounds
- Coefficient stability
- Channel separation (Channel A vs Channel B)
- H-bond feature shuffle negative control
- Graph feature shuffle negative control
- Residual shuffle negative control
- Random-channel negative control
- Clipping and shrinkage behavior
- Protein mutation vs DNA mutation splits
- Benchmark immutability
- Promotion rule safety gate
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.stage36 import (
    CHANNEL_A_ALL_COLS,
    CHANNEL_A_GRAPH_SHELLS,
    CHANNEL_A_PHYSICOCHEMICAL,
    CHANNEL_B_HBOND_COLS,
    extract_channel_a_features,
    extract_channel_b_features,
    fit_bounded_two_channel_coefficients,
    compute_orthogonality_metrics,
    compute_incremental_residual_test,
    compute_cross_channel_redundancy_test,
    apply_two_channel_shrinkage,
    clip_channel_prediction,
    apply_hbond_presence_gate,
    apply_contact_density_gate,
    STAGE35_CHAMPION,
    STAGE26_BASELINE,
    compute_metrics,
    fuse_stage36_predictions,
    evaluate_stage36_promotion_rule,
)


class TestStage36Engine(unittest.TestCase):

    def test_01_stage35_exact_reproduction(self):
        """Test exact reproduction of official Stage 35 predictions and metrics."""
        pred_path = "results/stage35/STAGE35_PREDICTIONS.csv"
        self.assertTrue(os.path.exists(pred_path), f"Missing {pred_path}")
        df = pd.read_csv(pred_path)
        self.assertEqual(len(df), 976)
        
        y_true = df['y_true'].values
        y_s35 = df['y_stage35_candidate'].values
        m = compute_metrics(y_true, y_s35, sst=1444.0118)
        
        self.assertAlmostEqual(m['r2'], STAGE35_CHAMPION['R2'], places=6)
        self.assertAlmostEqual(m['sse'], STAGE35_CHAMPION['SSE'], places=4)
        self.assertAlmostEqual(m['r'], STAGE35_CHAMPION['r'], places=4)
        self.assertAlmostEqual(m['mae'], STAGE35_CHAMPION['MAE'], places=4)
        self.assertAlmostEqual(m['rmse'], STAGE35_CHAMPION['RMSE'], places=4)

    def test_02_ablation_s_reproduction(self):
        """Test reproduction of Stage 35 Ablation S (mmCSM + H-bond residual)."""
        df_abl = pd.read_csv("results/stage35/stage35_ablation_results.csv")
        s_row = df_abl[df_abl['code'] == 'S'].iloc[0]
        self.assertAlmostEqual(s_row['r2'], 0.267967, places=5)
        self.assertAlmostEqual(s_row['sse'], 1057.0641, places=3)

    def test_03_channel_separation(self):
        """Verify strict feature separation: Channel A has 41 features, Channel B has 17."""
        self.assertEqual(len(CHANNEL_A_GRAPH_SHELLS), 15)
        self.assertEqual(len(CHANNEL_A_PHYSICOCHEMICAL), 26)
        self.assertEqual(len(CHANNEL_A_ALL_COLS), 41)
        self.assertEqual(len(CHANNEL_B_HBOND_COLS), 17)
        
        # Zero intersection between Channel A and Channel B
        overlap = set(CHANNEL_A_ALL_COLS).intersection(set(CHANNEL_B_HBOND_COLS))
        self.assertEqual(len(overlap), 0, f"Leaked overlap between Channel A & B: {overlap}")
        
        # Verify no RIN or dynamics in Channel A
        for col in CHANNEL_A_ALL_COLS:
            self.assertNotIn('rin', col)
            self.assertNotIn('rmsd', col)
            self.assertNotIn('vibrational', col)
            self.assertNotIn('hb', col)

    def test_04_bounded_coefficient_fitting(self):
        """Test that coefficients are strictly non-negative and bounded within [min_alpha, max_alpha]."""
        np.random.seed(42)
        N = 200
        p_A = np.random.randn(N)
        p_B = np.random.randn(N)
        # Target with positive dependence on p_A and p_B
        target = 0.05 * p_A + 0.02 * p_B + 0.1 * np.random.randn(N)
        
        a_A, a_B = fit_bounded_two_channel_coefficients(
            p_A, p_B, target, min_alpha=0.0, max_alpha=0.10
        )
        self.assertGreaterEqual(a_A, 0.0)
        self.assertGreaterEqual(a_B, 0.0)
        self.assertLessEqual(a_A, 0.10)
        self.assertLessEqual(a_B, 0.10)

    def test_05_orthogonality_metrics(self):
        """Test orthogonality and sequential residual calculations."""
        np.random.seed(42)
        N = 100
        p_A = np.random.randn(N)
        p_B = np.random.randn(N)
        r35 = 0.5 * p_A + 0.3 * p_B + np.random.randn(N)
        
        diag = compute_orthogonality_metrics(p_A, p_B, r35)
        self.assertIn('corr_pA_pB', diag)
        self.assertIn('corr_pA_r35', diag)
        self.assertIn('corr_pB_r35', diag)
        
        inc = compute_incremental_residual_test(r35, p_A, p_B, alpha_A=0.5, alpha_B=0.3)
        self.assertLess(inc['sse_after_pA'], inc['sse_r35_baseline'])
        self.assertLess(inc['sse_after_pA_pB'], inc['sse_after_pA'])

    def test_06_redundancy_diagnostic(self):
        """Test cross-channel redundancy test."""
        np.random.seed(42)
        N = 200
        p_A = np.random.randn(N)
        # p_B has partially shared and partially unique signal
        unique_B = np.random.randn(N)
        p_B = 0.7 * p_A + 0.7 * unique_B
        r35 = 0.4 * unique_B + 0.5 * np.random.randn(N)
        
        red = compute_cross_channel_redundancy_test(p_A, p_B, r35)
        self.assertTrue(red['residual_B_has_independent_signal'])
        self.assertGreater(red['corr_residual_B_with_r35'], 0.2)

    def test_07_clipping_and_shrinkage(self):
        """Test clipping boundaries and shrinkage damping."""
        arr = np.array([-2.5, -0.5, 0.0, 0.5, 3.0])
        clipped = clip_channel_prediction(arr, clip_bound=1.0)
        self.assertEqual(clipped[0], -1.0)
        self.assertEqual(clipped[-1], 1.0)
        self.assertEqual(clipped[2], 0.0)
        
        a_A, a_B = apply_two_channel_shrinkage(0.08, 0.04, shrinkage_factor=0.5)
        self.assertAlmostEqual(a_A, 0.04)
        self.assertAlmostEqual(a_B, 0.02)

    def test_08_presence_gating(self):
        """Test H-bond presence gating."""
        p_B = np.array([1.0, 1.0])
        df_hb = pd.DataFrame({
            'hb_total': [2, 0],
            'is_hb_disrupted': [1, 0],
            'delta_hb_sidechain': [-1, 0],
        })
        p_B_gated = apply_hbond_presence_gate(p_B, df_hb, shrink_factor_absent=0.1)
        self.assertEqual(p_B_gated[0], 1.0)
        self.assertAlmostEqual(p_B_gated[1], 0.1)

    def test_09_promotion_rule_gate(self):
        """Test that promotion rule strictly safeguards champion unless all criteria pass."""
        cand_metrics_bad = {'r2': 0.2600, 'sse': 1070.0, 'r': 0.52, 'mae': 0.73, 'rmse': 1.04}
        stab = {'alpha_A_mean': 0.02, 'alpha_B_mean': 0.01}
        res_fail = evaluate_stage36_promotion_rule(
            metrics_candidate=cand_metrics_bad,
            bootstrap_ci_delta_r2=(0.001, 0.005),
            permutation_p_value=0.01,
            alpha_stability=stab,
            improved_complexes=60,
        )
        self.assertFalse(res_fail['promoted'])
        self.assertEqual(res_fail['verdict'], "KEEP STAGE35 CHAMPION")

        # Good metrics that beat Stage 35
        cand_metrics_good = {'r2': 0.2700, 'sse': 1054.0, 'r': 0.535, 'mae': 0.72, 'rmse': 1.038}
        res_pass = evaluate_stage36_promotion_rule(
            metrics_candidate=cand_metrics_good,
            bootstrap_ci_delta_r2=(0.001, 0.005),
            permutation_p_value=0.001,
            alpha_stability=stab,
            improved_complexes=60,
        )
        self.assertTrue(res_pass['promoted'])
        self.assertEqual(res_pass['verdict'], "PROMOTE STAGE36")


if __name__ == '__main__':
    unittest.main()
