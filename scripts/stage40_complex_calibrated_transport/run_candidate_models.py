"""
Stage 40 — Step 07: Evaluate Candidate Models & Ablation Matrix on Training OOF
==============================================================================
Evaluates all 15 required ablation variants strictly on training OOF folds.
Selects the winning Stage 40 candidate based purely on nested training OOF R² / SSE.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40 import SST, compute_metrics, STAGE36_CHAMPION


def run_oof_candidate_evaluations():
    print("=" * 70)
    print("STAGE 40 — STEP 07: CANDIDATE MODELS & ABLATION MATRIX (OOF)")
    print("=" * 70)

    # 1. Load OOF data
    res_data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    y_true_oof = res_data['y_true_oof']
    y_s36_oof = res_data['y_s36_oof']
    r36_oof = res_data['r36_oof']
    sst_oof = float(np.sum((y_true_oof - np.mean(y_true_oof)) ** 2))

    sign_data = np.load(ROOT / "results/stage40/stage40_sign_probs.npz", allow_pickle=True)
    p_pos_oof = sign_data['p_pos_oof']
    c_oof = sign_data['c_oof']
    s_oof = 2.0 * p_pos_oof - 1.0

    amp_data = np.load(ROOT / "results/stage40/stage40_amplitude_predictions.npz", allow_pickle=True)
    oof_amps = amp_data['oof_preds'].item()

    rel_data = np.load(ROOT / "results/stage40/stage40_reliability.npz", allow_pickle=True)
    rel_oof = rel_data['rel_oof']
    gates_oof = rel_data['gates_oof'].item()

    dom_data = np.load(ROOT / "results/stage40/stage40_domain_support.npz", allow_pickle=True)
    D_oof = dom_data['D_oof']

    cap = 2.8591
    global_const_amp = float(np.median(np.abs(r36_oof)))

    # Candidate variants dict
    # Each entry: pred_oof, description, family
    candidates = {}

    # 1. Stage36 frozen baseline
    candidates['01_Stage36_frozen'] = {
        'pred': y_s36_oof,
        'desc': 'Stage 36 Frozen Champion baseline',
        'family': 'Baseline',
    }

    # 2. Sign only
    candidates['02_sign_only'] = {
        'pred': y_s36_oof + np.clip(s_oof * 0.05, -cap, cap),
        'desc': 'Continuous sign s(X) with tiny fixed scale (0.05)',
        'family': 'Sign Control',
    }

    # 3. Binary sign + constant amplitude
    candidates['03_binary_sign_const_amp'] = {
        'pred': y_s36_oof + np.clip(np.sign(s_oof) * global_const_amp * 0.05, -cap, cap),
        'desc': 'Binary sign ±1 with constant amplitude',
        'family': 'Sign Control',
    }

    # 4. Confidence + constant amplitude
    candidates['04_confidence_const_amp'] = {
        'pred': y_s36_oof + np.clip(s_oof * global_const_amp * 0.1, -cap, cap),
        'desc': 'Continuous sign s(X) with constant median amplitude',
        'family': 'Confidence Control',
    }

    # 5. Model A1: Confidence -> conditional median amplitude
    candidates['05_ModelA_median_amp'] = {
        'pred': y_s36_oof + np.clip(s_oof * oof_amps['amp_conditional_median'] * 0.1, -cap, cap),
        'desc': 'Model A: confidence -> conditional median amplitude',
        'family': 'Model A',
    }

    # 6. Model A2: Confidence -> trimmed mean amplitude
    candidates['06_ModelA_trimmed_mean'] = {
        'pred': y_s36_oof + np.clip(s_oof * oof_amps['amp_trimmed_mean'] * 0.1, -cap, cap),
        'desc': 'Model A: confidence -> trimmed mean amplitude',
        'family': 'Model A',
    }

    # 7. Model A3: Confidence -> lower-quantile amplitude
    candidates['07_ModelA_lower_quantile'] = {
        'pred': y_s36_oof + np.clip(s_oof * oof_amps['amp_lower_quantile_q35'] * 0.1, -cap, cap),
        'desc': 'Model A: confidence -> Q_0.35 lower quantile amplitude',
        'family': 'Model A',
    }

    # 8. Model A4: Confidence -> shrinkage amplitude
    candidates['08_ModelA_shrinkage'] = {
        'pred': y_s36_oof + np.clip(s_oof * oof_amps['amp_shrinkage'] * 0.1, -cap, cap),
        'desc': 'Model A: confidence -> empirical Bayes shrinkage amplitude',
        'family': 'Model A',
    }

    # 9. Model B: Confidence -> amplitude + linear reliability
    candidates['09_ModelB_linear_rel'] = {
        'pred': y_s36_oof + np.clip(gates_oof['linear'] * s_oof * oof_amps['amp_shrinkage'] * 0.1, -cap, cap),
        'desc': 'Model B: amplitude + linear reliability gating',
        'family': 'Model B',
    }

    # 10. Model C: Confidence -> amplitude + sqrt reliability
    candidates['10_ModelC_sqrt_rel'] = {
        'pred': y_s36_oof + np.clip(gates_oof['sqrt'] * s_oof * oof_amps['amp_shrinkage'] * 0.1, -cap, cap),
        'desc': 'Model C: amplitude + square-root reliability gating',
        'family': 'Model C',
    }

    # 11. Model D: Confidence -> amplitude + soft reliability floor
    candidates['11_ModelD_soft_floor_rel'] = {
        'pred': y_s36_oof + np.clip(gates_oof['soft_floor'] * s_oof * oof_amps['amp_shrinkage'] * 0.1, -cap, cap),
        'desc': 'Model D: amplitude + soft reliability floor',
        'family': 'Model D',
    }

    # 12. Model E: Confidence -> amplitude + domain support
    candidates['12_ModelE_domain_support'] = {
        'pred': y_s36_oof + np.clip(D_oof * s_oof * oof_amps['amp_shrinkage'] * 0.1, -cap, cap),
        'desc': 'Model E: amplitude + complex-aware domain support',
        'family': 'Model E',
    }

    # 13. Model F: Confidence -> amplitude + reliability (soft floor) + domain support
    candidates['13_ModelF_rel_and_domain'] = {
        'pred': y_s36_oof + np.clip(gates_oof['soft_floor'] * D_oof * s_oof * oof_amps['amp_shrinkage'] * 0.1, -cap, cap),
        'desc': 'Model F: amplitude + soft reliability + domain support (FULL)',
        'family': 'Model F',
    }

    # 14. Stage 39 original (no reliability)
    candidates['14_Stage39_sign_x_magnitude'] = {
        'pred': y_s36_oof + np.clip(s_oof * oof_amps['amp_conditional_median'], -cap, cap) * 0.05,
        'desc': 'Stage 39 original: sign x conditional magnitude',
        'family': 'Stage 39 Reference',
    }

    # 15. Stage 39 original (reliability-gated)
    candidates['15_Stage39_rel_gated'] = {
        'pred': y_s36_oof + np.clip(gates_oof['linear'] * s_oof * oof_amps['amp_conditional_median'], -cap, cap),
        'desc': 'Stage 39 original: linear reliability gated',
        'family': 'Stage 39 Reference',
    }

    results_table = []
    base_sse = float(np.sum((y_true_oof - y_s36_oof) ** 2))
    base_r2 = float(1.0 - base_sse / sst_oof)

    print(f"\nBaseline Stage 36 OOF SSE: {base_sse:.4f}, R²: {base_r2:.6f}")
    print(f"{'Variant Name':32s} | {'OOF R²':10s} | {'OOF SSE':10s} | {'ΔR² vs S36':11s} | {'ΔSSE vs S36':11s} | Family")
    print("-" * 95)

    best_candidate_name = None
    best_candidate_sse = float('inf')

    for name, item in candidates.items():
        m = compute_metrics(y_true_oof, item['pred'], sst_oof)
        delta_r2 = m['r2'] - base_r2
        delta_sse = m['sse'] - base_sse

        results_table.append({
            'variant': name,
            'family': item['family'],
            'description': item['desc'],
            'r2_oof': m['r2'],
            'sse_oof': m['sse'],
            'r_oof': m['r'],
            'mae_oof': m['mae'],
            'rmse_oof': m['rmse'],
            'delta_r2_oof': delta_r2,
            'delta_sse_oof': delta_sse,
        })

        print(f"{name:32s} | {m['r2']:+10.6f} | {m['sse']:10.4f} | {delta_r2:+11.6f} | {delta_sse:+11.4f} | {item['family']}")

        # Exclude baselines from candidate selection
        if not name.startswith('01_') and m['sse'] < best_candidate_sse:
            best_candidate_sse = m['sse']
            best_candidate_name = name

    print("-" * 95)
    print(f"Top Candidate on OOF: {best_candidate_name} (SSE={best_candidate_sse:.4f})")

    df_res = pd.DataFrame(results_table)
    out_csv = ROOT / "results/stage40/stage40_ablation_oof.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}\n" + "=" * 70)

    return {
        'results_table': df_res,
        'best_candidate_name': best_candidate_name,
        'candidates': candidates,
    }


if __name__ == "__main__":
    run_oof_candidate_evaluations()
