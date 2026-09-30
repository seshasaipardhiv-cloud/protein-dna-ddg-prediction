"""
Stage 40 — Step 11: Benchmark Evaluation (Single Untouched Run)
==============================================================
Freezes all configuration parameters derived strictly from training data,
evaluates the final Stage 40 candidate on the untouched 976 benchmark
(93 unseen PDB complexes, SST=1444.0118), and evaluates all required ablations.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40 import (
    STAGE36_CHAMPION,
    STAGE35_CHAMPION,
    SST,
    N_BENCH,
    compute_metrics,
)
from src.models.stage40.inference import predict_stage40


def run_benchmark_evaluation():
    print("=" * 70)
    print("STAGE 40 — STEP 11: FROZEN CONFIGURATION & BENCHMARK EVALUATION")
    print("=" * 70)

    # 1. Freeze Configuration
    frozen_config = {
        'stage': 40,
        'name': 'Complex-Calibrated Sign-to-Amplitude Transport',
        'direction_model': 'logistic_regression_platt_calibrated',
        'confidence_definition': '|2*p_pos - 1|',
        'amplitude_model': 'monotonic_piecewise_constant_trimmed_mean',
        'amplitude_bins': 5,
        'reliability_gate_mode': 'soft_floor',
        'reliability_floor_rho': 0.05,
        'domain_support': 'complex_centroid_distance_decay',
        'correction_cap': 2.8591,
        'scale_factor': 0.1,
        'benchmark_isolation_preserved': True,
    }

    config_path = ROOT / "results/stage40/STAGE40_FROZEN_CONFIG.json"
    with open(config_path, "w") as fp:
        json.dump(frozen_config, fp, indent=2)
    print(f"  Configuration frozen and saved: {config_path}")

    # 2. Load Benchmark Predictions and Ground Truth
    bench_preds = pd.read_csv(ROOT / "results/stage36/STAGE36_PREDICTIONS.csv")
    y_true_bm = bench_preds['y_true'].values.astype(np.float64)
    y_s35_bm = bench_preds['y_stage35'].values.astype(np.float64)
    y_s36_bm = bench_preds['y_stage36_candidate'].values.astype(np.float64)
    complex_ids_bm = bench_preds['complex_id'].values
    mutation_ids_bm = bench_preds['mutation_id'].values

    # 3. Load Frozen Benchmark Signals
    sign_data = np.load(ROOT / "results/stage40/stage40_sign_probs.npz", allow_pickle=True)
    p_pos_bm = sign_data['p_pos_bench']
    c_bm = sign_data['c_bench']
    s_bm = 2.0 * p_pos_bm - 1.0

    amp_data = np.load(ROOT / "results/stage40/stage40_amplitude_predictions.npz", allow_pickle=True)
    bench_amps = amp_data['bench_preds'].item()
    m_amp_bm = bench_amps['amp_trimmed_mean']

    rel_data = np.load(ROOT / "results/stage40/stage40_reliability.npz", allow_pickle=True)
    rel_bm = rel_data['rel_bench']
    gates_bm = rel_data['gates_bench'].item()
    gate_bm = gates_bm['soft_floor']

    dom_data = np.load(ROOT / "results/stage40/stage40_domain_support.npz", allow_pickle=True)
    D_bm = dom_data['D_bench']

    cap = frozen_config['correction_cap']
    scale = frozen_config['scale_factor']

    # 4. Generate Final Stage 40 Predictions
    y_s40_bm, corr_bm = predict_stage40(
        y_stage36=y_s36_bm,
        p_pos=p_pos_bm,
        m_amp=m_amp_bm * scale,
        gate_multiplier=gate_bm,
        domain_multiplier=D_bm,
        cap_value=cap,
    )

    # 5. Benchmark Performance
    m35 = compute_metrics(y_true_bm, y_s35_bm, SST)
    m36 = compute_metrics(y_true_bm, y_s36_bm, SST)
    m40 = compute_metrics(y_true_bm, y_s40_bm, SST)

    delta_r2_vs_36 = m40['r2'] - m36['r2']
    delta_sse_vs_36 = m40['sse'] - m36['sse']
    delta_r2_vs_35 = m40['r2'] - m35['r2']
    delta_sse_vs_35 = m40['sse'] - m35['sse']

    print("\n[Official Benchmark Evaluation]")
    print(f"  Stage 35 Baseline    : R² = {m35['r2']:.6f}, SSE = {m35['sse']:.4f}")
    print(f"  Stage 36 Champion    : R² = {m36['r2']:.6f}, SSE = {m36['sse']:.4f}")
    print(f"  Stage 40 Candidate   : R² = {m40['r2']:.6f}, SSE = {m40['sse']:.4f}")
    print(f"  ΔR² vs Stage 36      : {delta_r2_vs_36:+.6f}")
    print(f"  ΔSSE vs Stage 36     : {delta_sse_vs_36:+.4f} kcal/mol²")
    print(f"  ΔR² vs Stage 35      : {delta_r2_vs_35:+.6f}")
    print(f"  ΔSSE vs Stage 35     : {delta_sse_vs_35:+.4f} kcal/mol²")

    # 6. Overcorrection Diagnostics
    abs_corr = np.abs(corr_bm)
    err_36 = np.abs(y_true_bm - y_s36_bm)
    severe_overcorrections = int(np.sum((abs_corr > 2.0 * err_36) & (abs_corr > 0.5)))
    p95_corr = float(np.percentile(abs_corr, 95))
    p99_corr = float(np.percentile(abs_corr, 99))
    max_corr = float(np.max(abs_corr))

    print(f"\n[Overcorrection Diagnostics]")
    print(f"  Mean abs correction:  {np.mean(abs_corr):.4f} kcal/mol")
    print(f"  Median correction:    {np.median(abs_corr):.4f} kcal/mol")
    print(f"  95th percentile:      {p95_corr:.4f} kcal/mol")
    print(f"  99th percentile:      {p99_corr:.4f} kcal/mol")
    print(f"  Max abs correction:   {max_corr:.4f} kcal/mol")
    print(f"  Severe overcorrections: {severe_overcorrections}")

    # 7. Complex-Level Analysis on 93 Benchmark Complexes
    df_bm_analysis = pd.DataFrame({
        'mutation_id': mutation_ids_bm,
        'complex_id': complex_ids_bm,
        'y_true': y_true_bm,
        'y_s36': y_s36_bm,
        'y_s40': y_s40_bm,
        'correction': corr_bm,
        'confidence': c_bm,
        'reliability': rel_bm,
        'domain_support': D_bm,
    })

    complex_bm_records = []
    for c, grp in df_bm_analysis.groupby('complex_id'):
        sse36 = float(np.sum((grp['y_true'] - grp['y_s36']) ** 2))
        sse40 = float(np.sum((grp['y_true'] - grp['y_s40']) ** 2))
        dsse = sse40 - sse36
        complex_bm_records.append({
            'complex_id': c,
            'n_mutations': len(grp),
            'sse_stage36': sse36,
            'sse_stage40': sse40,
            'delta_sse': dsse,
            'improved': int(dsse < -1e-6),
            'worsened': int(dsse > 1e-6),
            'unchanged': int(abs(dsse) <= 1e-6),
        })

    df_c_bm = pd.DataFrame(complex_bm_records)
    n_imp_bm = int(df_c_bm['improved'].sum())
    n_wor_bm = int(df_c_bm['worsened'].sum())
    n_unc_bm = int(df_c_bm['unchanged'].sum())

    print(f"\n[Complex-Level Breakdown (93 Complexes)]")
    print(f"  Improved:  {n_imp_bm}/93 ({n_imp_bm/93*100:.1f}%)")
    print(f"  Worsened:  {n_wor_bm}/93 ({n_wor_bm/93*100:.1f}%)")
    print(f"  Unchanged: {n_unc_bm}/93 ({n_unc_bm/93*100:.1f}%)")
    print(f"  Median complex ΔSSE: {df_c_bm['delta_sse'].median():+.4f} kcal/mol²")

    # 8. Save STAGE40_PREDICTIONS.csv
    df_bm_analysis['error_stage36'] = np.abs(y_true_bm - y_s36_bm)
    df_bm_analysis['error_stage40'] = np.abs(y_true_bm - y_s40_bm)
    df_bm_analysis['delta_abs_error'] = df_bm_analysis['error_stage40'] - df_bm_analysis['error_stage36']

    out_preds_csv = ROOT / "results/stage40/STAGE40_PREDICTIONS.csv"
    df_bm_analysis.to_csv(out_preds_csv, index=False)
    print(f"  Saved: {out_preds_csv}")

    out_complex_csv = ROOT / "results/stage40/stage40_benchmark_complex_analysis.csv"
    df_c_bm.to_csv(out_complex_csv, index=False)
    print(f"  Saved: {out_complex_csv}")

    # 9. Evaluate Benchmark Ablation Matrix
    ablation_items = [
        ('01_Stage36_frozen', y_s36_bm),
        ('02_sign_only', y_s36_bm + np.clip(s_bm * 0.05, -cap, cap)),
        ('03_binary_sign_const_amp', y_s36_bm + np.clip(np.sign(s_bm) * 0.7094 * 0.05, -cap, cap)),
        ('04_confidence_const_amp', y_s36_bm + np.clip(s_bm * 0.7094 * 0.1, -cap, cap)),
        ('05_ModelA_median_amp', y_s36_bm + np.clip(s_bm * bench_amps['amp_conditional_median'] * 0.1, -cap, cap)),
        ('06_ModelA_trimmed_mean', y_s36_bm + np.clip(s_bm * bench_amps['amp_trimmed_mean'] * 0.1, -cap, cap)),
        ('07_ModelA_lower_quantile', y_s36_bm + np.clip(s_bm * bench_amps['amp_lower_quantile_q35'] * 0.1, -cap, cap)),
        ('08_ModelA_shrinkage', y_s36_bm + np.clip(s_bm * bench_amps['amp_shrinkage'] * 0.1, -cap, cap)),
        ('09_ModelB_linear_rel', y_s36_bm + np.clip(gates_bm['linear'] * s_bm * bench_amps['amp_shrinkage'] * 0.1, -cap, cap)),
        ('10_ModelC_sqrt_rel', y_s36_bm + np.clip(gates_bm['sqrt'] * s_bm * bench_amps['amp_shrinkage'] * 0.1, -cap, cap)),
        ('11_ModelD_soft_floor_rel', y_s36_bm + np.clip(gates_bm['soft_floor'] * s_bm * bench_amps['amp_shrinkage'] * 0.1, -cap, cap)),
        ('12_ModelE_domain_support', y_s36_bm + np.clip(D_bm * s_bm * bench_amps['amp_shrinkage'] * 0.1, -cap, cap)),
        ('13_ModelF_rel_and_domain', y_s40_bm),
    ]

    bm_ablation_records = []
    for ab_name, ab_pred in ablation_items:
        m_ab = compute_metrics(y_true_bm, ab_pred, SST)
        bm_ablation_records.append({
            'variant': ab_name,
            'r2_bench': m_ab['r2'],
            'sse_bench': m_ab['sse'],
            'r_bench': m_ab['r'],
            'mae_bench': m_ab['mae'],
            'rmse_bench': m_ab['rmse'],
            'delta_r2_vs_s36': m_ab['r2'] - m36['r2'],
            'delta_sse_vs_s36': m_ab['sse'] - m36['sse'],
        })

    df_bm_ab = pd.DataFrame(bm_ablation_records)
    out_bm_ab = ROOT / "results/stage40/stage40_ablation_bench.csv"
    df_bm_ab.to_csv(out_bm_ab, index=False)
    print(f"  Saved: {out_bm_ab}\n" + "=" * 70)

    return {
        'm35': m35,
        'm36': m36,
        'm40': m40,
        'delta_r2': delta_r2_vs_36,
        'delta_sse': delta_sse_vs_36,
        'n_imp_bm': n_imp_bm,
        'n_wor_bm': n_wor_bm,
        'df_c_bm': df_c_bm,
        'df_bm_ab': df_bm_ab,
        'severe_overcorrections': severe_overcorrections,
        'max_corr': max_corr,
        'p95_corr': p95_corr,
        'y_s40_bm': y_s40_bm,
    }


if __name__ == "__main__":
    run_benchmark_evaluation()
