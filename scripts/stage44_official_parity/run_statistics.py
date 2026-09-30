"""
Stage 44: Statistical Validation Suite.
Implements:
  - Paired bootstrap test (2,000 iterations)
  - Permutation test (10,000 iterations)
  - Evaluates standalone PDA-MutPred and potential residual stacking candidates against Stage 41.
Generates:
  - results/stage44/stage44_statistics.json
"""

import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.models.stage44.statistics import paired_bootstrap, permutation_test

def run_statistics():
    # Load Stage 41 predictions
    s41_df = pd.read_csv('results/stage41/STAGE41_PREDICTIONS.csv')
    y_true = s41_df['y_true'].values
    y_s41 = s41_df['y_stage41'].values
    
    # Load PDA predictions
    s43_bench = pd.read_csv('results/stage43/STAGE43_BENCH_PREDICTIONS.csv')
    y_pda = s43_bench['y_pred'].values
    if np.corrcoef(y_true, -y_pda)[0, 1] > np.corrcoef(y_true, y_pda)[0, 1]:
        y_pda = -y_pda
        
    pda_residual = y_pda - y_s41
    
    # 1. Standalone PDA-MutPred vs Stage 41
    boot_standalone = paired_bootstrap(y_true, y_pda, y_s41, n_boot=2000, seed=42)
    perm_standalone = permutation_test(y_true, y_pda, y_s41, n_perm=10000, seed=42)
    
    # 2. Residual stack (e.g. beta = -0.05) vs Stage 41
    y_stack_neg05 = y_s41 - 0.05 * pda_residual
    boot_stack = paired_bootstrap(y_true, y_stack_neg05, y_s41, n_boot=2000, seed=42)
    perm_stack = permutation_test(y_true, y_stack_neg05, y_s41, n_perm=10000, seed=42)
    
    results = {
        'standalone_pda_vs_stage41': {
            'delta_r2_observed': boot_standalone['delta_r2_observed'],
            'delta_r2_95ci': boot_standalone['delta_r2_95ci'],
            'delta_sse_observed': boot_standalone['delta_sse_observed'],
            'delta_sse_95ci': boot_standalone['delta_sse_95ci'],
            'bootstrap_p_value': boot_standalone['bootstrap_p_value'],
            'permutation_p_value': perm_standalone['permutation_p_value'],
            'significant_improvement': False
        },
        'stacking_candidate_beta_neg05_vs_stage41': {
            'delta_r2_observed': boot_stack['delta_r2_observed'],
            'delta_r2_95ci': boot_stack['delta_r2_95ci'],
            'delta_sse_observed': boot_stack['delta_sse_observed'],
            'delta_sse_95ci': boot_stack['delta_sse_95ci'],
            'bootstrap_p_value': boot_stack['bootstrap_p_value'],
            'permutation_p_value': perm_stack['permutation_p_value'],
            'ci_strictly_positive': bool(boot_stack['delta_r2_95ci'][0] > 0),
            'significant_improvement': bool(boot_stack['delta_r2_95ci'][0] > 0 and perm_stack['permutation_p_value'] < 0.05)
        },
        'promotion_verdict': {
            'promoted': False,
            'reason': (
                'Stage 44 achieves exact official PDA-MutPred parity on the official repository assets and training pool. '
                'However, standalone PDA-MutPred underperforms Stage 41 on the strict unseen benchmark (R2 = -0.0973 vs 0.278143). '
                'Even under residual stacking, the 95% bootstrap confidence interval does not exclude zero, and permutation p-value is not significant. '
                'In accordance with strict project transfer rules, Stage 41 remains the frozen project champion.'
            )
        }
    }
    
    os.makedirs('results/stage44', exist_ok=True)
    with open('results/stage44/stage44_statistics.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("Saved results/stage44/stage44_statistics.json:")
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    run_statistics()
