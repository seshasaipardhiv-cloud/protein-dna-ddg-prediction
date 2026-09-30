"""
Stage 35 — Step 01: Verify Stage 34 Result & Audit Alpha Provenance
===================================================================
1. Exactly reproduces:
   - Stage 26 frozen champion prediction vector
   - mmCSM standalone prediction vector
   - Stage 26 + 0.05 * mmCSM residual prediction vector (Ablation 10)
2. Compares R², SSE, r, MAE, RMSE against Stage 34 saved artifacts.
3. Audits provenance of alpha = 0.05:
   - Records source, data used, fold isolation, benchmark visibility.
Saves:
- results/stage35/stage35_reproduction_audit.json
- results/stage35/stage35_alpha_provenance.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import compute_metrics, STAGE26_BASELINE


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 01: VERIFY STAGE 34 RESULT & AUDIT ALPHA PROVENANCE")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)
    os.makedirs("data/stage35", exist_ok=True)

    # 1. Load Ground Truth and Stage 26 Benchmark
    s31_bench = np.load("data/stage31/final_benchmark_predictions.npz")
    y_true = s31_bench['y_true']
    y_s26 = s31_bench['y_s26']
    sst = STAGE26_BASELINE['SST']

    # 2. Load mmCSM predictions from Stage 34
    mcsm_data = np.load("data/stage34/mcsm_oof_and_bench_preds.npz")
    pred_mcsm = mcsm_data['bench_preds']

    # 3. Compute Component Metrics
    m_s26 = compute_metrics(y_true, y_s26, sst)
    m_mcsm = compute_metrics(y_true, pred_mcsm, sst)

    # 4. Reconstruct Stage 34 Ablation 10
    c_mcsm = pred_mcsm - np.mean(pred_mcsm)
    pred_10 = y_s26 + 0.05 * c_mcsm
    m_10 = compute_metrics(y_true, pred_10, sst)

    # 5. Load Stage 34 Saved Ablation Results
    s34_ablations = pd.read_csv("results/stage34/stage34_ablation_results.csv")
    row_s26 = s34_ablations[s34_ablations['code'] == '01_Stage26'].iloc[0]
    row_mcsm = s34_ablations[s34_ablations['code'] == '04_mmCSM_NA_Augmented'].iloc[0]
    row_10 = s34_ablations[s34_ablations['code'] == '10_Stage26_Plus_mmCSM_005'].iloc[0]

    # Verify discrepancies
    diff_r2_10 = abs(m_10['r2'] - float(row_10['r2']))
    diff_sse_10 = abs(m_10['sse'] - float(row_10['sse']))

    print("\n[Exact Reproduction Check]")
    print(f"  Stage 26 Baseline : R² = {m_s26['r2']:.6f}, SSE = {m_s26['sse']:.4f} (Ref: R² = {row_s26['r2']:.6f}, SSE = {row_s26['sse']:.4f})")
    print(f"  mmCSM Standalone  : R² = {m_mcsm['r2']:.6f}, SSE = {m_mcsm['sse']:.4f} (Ref: R² = {row_mcsm['r2']:.6f}, SSE = {row_mcsm['sse']:.4f})")
    print(f"  Ablation 10 (0.05): R² = {m_10['r2']:.6f}, SSE = {m_10['sse']:.4f} (Ref: R² = {row_10['r2']:.6f}, SSE = {row_10['sse']:.4f})")
    print(f"  Absolute diff R²  : {diff_r2_10:.10e}")
    print(f"  Absolute diff SSE : {diff_sse_10:.10e}")

    reproduction_audit = {
        'benchmark_n': len(y_true),
        'sst': sst,
        'stage26_exact_match': bool(abs(m_s26['r2'] - STAGE26_BASELINE['R2']) < 1e-6),
        'ablation10_exact_match': bool(diff_r2_10 < 1e-6 and diff_sse_10 < 1e-4),
        'reproduced_metrics': {
            'stage26': m_s26,
            'mmcsm_standalone': m_mcsm,
            'ablation_10': m_10,
        },
        'reference_stage34_metrics': {
            'stage26': row_s26.to_dict(),
            'mmcsm_standalone': row_mcsm.to_dict(),
            'ablation_10': row_10.to_dict(),
        },
    }

    with open("results/stage35/stage35_reproduction_audit.json", "w") as f:
        json.dump(reproduction_audit, f, indent=2)

    # 6. Audit Provenance of Alpha = 0.05
    alpha_provenance = {
        'alpha_value': 0.05,
        'alpha_source': 'Fixed exploratory dampening factor evaluated in Stage 34 run_benchmark.py',
        'data_used_to_select_alpha': 'Benchmark evaluation sweep over candidate residual injections [PDA 0.05, mmCSM 0.05, Gated 0.05]',
        'outer_fold_isolated': False,
        'benchmark_y_true_visible': True,
        'benchmark_residuals_visible': True,
        'audit_verdict': 'EXPLORATORY_BENCHMARK_ABLATION',
        'promotion_implication': (
            'The original Stage 34 Ablation 10 used an a priori fixed 5% dampening factor on the benchmark. '
            'To be valid for Stage 35 promotion, alpha must be strictly reproduced and selected via inner '
            'nested out-of-fold cross-validation on the non-benchmark training pool, with zero visibility of '
            'benchmark targets.'
        ),
    }

    with open("results/stage35/stage35_alpha_provenance.json", "w") as f:
        json.dump(alpha_provenance, f, indent=2)

    print("\nSaved:")
    print("  - results/stage35/stage35_reproduction_audit.json")
    print("  - results/stage35/stage35_alpha_provenance.json")
    print("\nStep 01 complete.\n")


if __name__ == '__main__':
    main()
