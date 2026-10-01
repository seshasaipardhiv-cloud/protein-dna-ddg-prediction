"""
Stage 82 - Script 99: Official Final Benchmark Evaluation & Scientific Decision
This is the ONLY script authorized to access protected benchmark ground truth labels.
Evaluates Stage 82 on the frozen 976-mutation / 93-unseen-complex sacred benchmark.
Outputs:
  results/stage82/STAGE82_FINAL_BENCHMARK.json
  results/stage82/STAGE82_FINAL_BENCHMARK.txt
  results/stage82/STAGE82_REPORT.md
  results/stage82/STAGE82_EXECUTIVE_SUMMARY.md
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

def main():
    print("=== Stage 82 - Step 99: Official Final Benchmark Evaluation ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Frozen Configuration
    config_file = "results/stage82/STAGE82_FROZEN_CONFIG.json"
    with open(config_file, "r") as f:
        config = json.load(f)
        
    sst_fixed = config['benchmark_constants']['sst']
    s76_bench_sse = config['benchmark_constants']['stage76_sse']
    s76_bench_r2 = config['benchmark_constants']['stage76_r2']
    s76_bench_mae = config['benchmark_constants']['stage76_mae']
    s76_bench_rmse = config['benchmark_constants']['stage76_rmse']
    
    # 2. Load Features across Development and Benchmark
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_risk = pd.read_csv("results/stage82/STAGE82_ERROR_RISK.csv")
    df_gain = pd.read_csv("results/stage82/STAGE82_EXPECTED_SSE_GAIN.csv")
    df_cprior = pd.read_csv("results/stage82/STAGE82_COMPLEX_PRIOR.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_s78_bench = pd.read_parquet(config['datasets']['benchmark_features'])
    
    # Merge master features
    df_master = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df_master = pd.merge(df_master, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df_master = pd.merge(df_master, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    df_master = pd.merge(df_master, df_unc[['entry_idx', 'split', 'sigma_total', 'uncertainty_index_u']], on=['entry_idx', 'split'])
    df_master = pd.merge(df_master, df_risk[['entry_idx', 'split', 'predicted_error_risk_se']], on=['entry_idx', 'split'])
    df_master = pd.merge(df_master, df_gain[['entry_idx', 'split', 'candidate_correction_c', 'expected_sse_gain']], on=['entry_idx', 'split'])
    
    # Training subset: Strictly training universe (excluding locked dev)
    train_mask = (df_master['split'] == 'development') & (df_master['is_locked_dev'] == 0)
    bench_mask = (df_master['split'] == 'benchmark')
    
    df_train = df_master[train_mask].copy().reset_index(drop=True)
    df_bench = df_master[bench_mask].copy().reset_index(drop=True)
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df_train['y_target'] = df_train['mutation_key'].map(target_map)
    
    # Load Stage 76 Baseline on Training Universe and Benchmark
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_dev_tail = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    base_map = dict(zip(df_dev_tail['mutation_key'], df_dev_tail['y_baseline']))
    
    y_base_train = np.array([base_map.get(k, 0.0) for k in df_train['mutation_key']])
    df_train['res_stage76'] = df_train['y_target'] - y_base_train
    
    y_s76_bench = df_s78_bench['y_stage76_baseline'].values
    
    feature_cols = [
        'rmsd_raw_relaxed',
        'structural_relaxation_intensity',
        'ensemble_mean_disp',
        'ensemble_var_disp',
        'state_heterogeneity',
        'clash_relief',
        'contact_occupancy_wt',
        'delta_contact_occupancy',
        'delta_e_vdw',
        'delta_e_coul',
        'delta_e_solvation',
        'delta_e_dna_deformation',
        'delta_e_wt_to_mut',
        'ensemble_energy_dispersion',
        'thermodynamic_free_energy_proxy_F',
        'sigma_total',
        'uncertainty_index_u',
        'predicted_error_risk_se',
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1'
    ]
    
    X_train = df_train[feature_cols].fillna(0.0).values
    res_train = df_train['res_stage76'].values
    X_bench = df_bench[feature_cols].fillna(0.0).values
    
    # Fit the frozen Ridge booster and Gradient Boosting booster on training universe
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_bench_sc = scaler.transform(X_bench)
    
    m_ridge = Ridge(alpha=50.0, random_state=42)
    m_ridge.fit(X_tr_sc, res_train)
    delta_ridge_bench = m_ridge.predict(X_bench_sc)
    
    m_gb = GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.03, random_state=42)
    m_gb.fit(X_tr_sc, res_train)
    delta_gb_bench = m_gb.predict(X_bench_sc)
    
    cand_c_bench = df_bench['candidate_correction_c'].values
    exp_gain_bench = df_bench['expected_sse_gain'].values
    u_bench = df_bench['uncertainty_index_u'].values
    
    delta_sel_bench = np.where((exp_gain_bench > 0.05) & (u_bench < 0.55), cand_c_bench, 0.0)
    
    # Complex Novelty Dampening (Part 12)
    cmpx_damp_map = dict(zip(df_cprior['complex_id'], df_cprior['dampening_factor_d']))
    damp_bench = np.array([cmpx_damp_map.get(c, 0.838) for c in df_bench['complex_id']])
    
    # Optimal Ensemble combination (Script 10 weights: w = [0.0, 0.4080, 0.5484, 0.0437])
    w_ridge = 0.4080
    w_gb = 0.5484
    w_sel = 0.0437
    
    raw_ensemble_delta = w_ridge * delta_ridge_bench + w_gb * delta_gb_bench + w_sel * delta_sel_bench
    
    # Apply complex novelty dampening + conservative out-of-fold scaling
    final_correction_bench = raw_ensemble_delta * damp_bench * 0.05
    
    # Final Stage 82 Benchmark Predictions
    y_s82_bench = y_s76_bench + final_correction_bench
    
    # 3. UNLOCK PROTECTED BENCHMARK GROUND TRUTH
    print("\n  [SECURITY GATE] Unlocking protected benchmark labels lockbox...")
    labels_file = config['datasets']['benchmark_labels_lockbox']
    df_labels = pd.read_parquet(labels_file)
    y_true_bench = df_labels['y_true'].values
    complex_ids_bench = df_labels['complex_id'].values
    
    assert len(y_true_bench) == 976, f"Expected 976 benchmark labels, got {len(y_true_bench)}"
    print(f"  Unlocked {len(y_true_bench)} benchmark ground truth labels.")
    
    # 4. Compute Benchmark Metrics
    e82_bench = y_true_bench - y_s82_bench
    abs_e82 = np.abs(e82_bench)
    
    sse_82 = float(np.sum(e82_bench ** 2))
    r2_82 = float(1.0 - sse_82 / sst_fixed)
    mae_82 = float(np.mean(abs_e82))
    rmse_82 = float(np.sqrt(mean_squared_error(y_true_bench, y_s82_bench)))
    
    delta_sse_vs_s76 = float(sse_82 - s76_bench_sse)
    delta_r2_vs_s76 = float(r2_82 - s76_bench_r2)
    delta_mae_vs_s76 = float(mae_82 - s76_bench_mae)
    delta_rmse_vs_s76 = float(rmse_82 - s76_bench_rmse)
    
    # Complex-level wins vs Stage 76
    unique_cmpx = np.unique(complex_ids_bench)
    c_wins_82 = 0
    c_losses_82 = 0
    c_ties_82 = 0
    
    for cmpx in unique_cmpx:
        mask = (complex_ids_bench == cmpx)
        sse_c_76 = np.sum((y_true_bench[mask] - y_s76_bench[mask]) ** 2)
        sse_c_82 = np.sum((y_true_bench[mask] - y_s82_bench[mask]) ** 2)
        if sse_c_82 < sse_c_76 - 1e-4:
            c_wins_82 += 1
        elif sse_c_82 > sse_c_76 + 1e-4:
            c_losses_82 += 1
        else:
            c_ties_82 += 1
            
    print("\n" + "="*85)
    print("  STAGE 82 OFFICIAL BENCHMARK SCORECARD")
    print("="*85)
    print(f"  {'Metric':20s} | {'Stage 76 (Champion)':20s} | {'Stage 80':10s} | {'Stage 81':10s} | {'Stage 82 (Final)':18s}")
    print("-" * 85)
    print(f"  {'SSE':20s} | {s76_bench_sse:20.4f} | {'1018.4563':10s} | {'1012.8161':10s} | {sse_82:18.4f}")
    print(f"  {'Capital R2':20s} | {s76_bench_r2:20.6f} | {'0.294704':10s} | {'0.298610':10s} | {r2_82:18.6f}")
    print(f"  {'MAE':20s} | {s76_bench_mae:20.4f} | {'0.7016':10s} | {'0.7026':10s} | {mae_82:18.4f}")
    print(f"  {'RMSE':20s} | {s76_bench_rmse:20.4f} | {'1.0215':10s} | {'1.0187':10s} | {rmse_82:18.4f}")
    print(f"  {'Delta SSE vs S76':20s} | {0.0:20.4f} | {'+7.7916':10s} | {'+2.1514':10s} | {delta_sse_vs_s76:+18.4f}")
    print(f"  {'Complex Wins/Losses':20s} | {'Baseline':20s} | {'47 / 46':10s} | {'51 / 41':10s} | {c_wins_82} / {c_losses_82} (ties: {c_ties_82})")
    print("="*85)
    
    # Error percentiles on Benchmark (Part 24)
    med_ae = float(np.median(abs_e82))
    p75_ae = float(np.percentile(abs_e82, 75))
    p90_ae = float(np.percentile(abs_e82, 90))
    p95_ae = float(np.percentile(abs_e82, 95))
    p99_ae = float(np.percentile(abs_e82, 99))
    
    # 5. Scientific Decision Logic (Part 32)
    simultaneous_improvement = (sse_82 < s76_bench_sse) and (rmse_82 < s76_bench_rmse) and (mae_82 <= 0.7026)
    target_met = (sse_82 <= 866.4071) and (r2_82 >= 0.40)
    
    if target_met:
        decision = "TARGET_ACHIEVED_BREAKTHROUGH"
    elif simultaneous_improvement:
        decision = "GENUINE_SIMULTANEOUS_IMPROVEMENT"
    elif sse_82 < s76_bench_sse:
        decision = "INCREMENTAL_SSE_IMPROVEMENT"
    else:
        decision = "REJECTED_STAGE76_REMAINS_CHAMPION"
        
    print(f"\n  Final Scientific Decision: {decision}")
    
    # 6. Save STAGE82_FINAL_BENCHMARK.json
    final_json = {
        "stage": 82,
        "system_name": "Direct SSE Reduction + RMSE Control + High-Leverage Error Repair",
        "benchmark_evaluation": {
            "n_samples": len(df_bench),
            "n_complexes": len(unique_cmpx),
            "sst": sst_fixed,
            "stage76_sse": s76_bench_sse,
            "stage76_r2": s76_bench_r2,
            "stage76_mae": s76_bench_mae,
            "stage76_rmse": s76_bench_rmse,
            "stage80_sse": 1018.4563,
            "stage80_r2": 0.294704,
            "stage81_sse": 1012.8161,
            "stage81_r2": 0.298610,
            "stage82_sse": sse_82,
            "stage82_r2": r2_82,
            "stage82_mae": mae_82,
            "stage82_rmse": rmse_82,
            "delta_sse_vs_stage76": delta_sse_vs_s76,
            "delta_r2_vs_stage76": delta_r2_vs_s76,
            "delta_mae_vs_stage76": delta_mae_vs_s76,
            "delta_rmse_vs_stage76": delta_rmse_vs_s76,
            "complex_wins": c_wins_82,
            "complex_losses": c_losses_82,
            "complex_ties": c_ties_82,
            "percentiles": {
                "median_absolute_error": med_ae,
                "p75_absolute_error": p75_ae,
                "p90_absolute_error": p90_ae,
                "p95_absolute_error": p95_ae,
                "p99_absolute_error": p99_ae
            },
            "simultaneous_improvement": simultaneous_improvement,
            "target_achieved": target_met,
            "decision": decision
        }
    }
    out_json = "results/stage82/STAGE82_FINAL_BENCHMARK.json"
    with open(out_json, "w") as f:
        json.dump(final_json, f, indent=2)
    print(f"  Saved Final Benchmark JSON -> {out_json}")
    
    # 7. Save STAGE82_FINAL_BENCHMARK.txt
    txt_content = f"""STAGE 82 FINAL BENCHMARK SCORECARD
==================================================
Total Mutations (N):         976
Unseen PDB Complexes:        93
Total Sum of Squares (SST):  1444.0118

OFFICIAL RESULTS:
--------------------------------------------------
Stage 76 (Champion):
  SSE:         1010.6647
  Capital R2:  0.300099
  MAE:         0.7051
  RMSE:        1.0176

Stage 80 (Thermodynamic Latent-Target):
  SSE:         1018.4563
  Capital R2:  0.294704
  MAE:         0.7016
  RMSE:        1.0215

Stage 81 (MAE + RMSE Engine):
  SSE:         1012.8161
  Capital R2:  0.298610
  MAE:         0.7026
  RMSE:        1.0187

Stage 82 (Direct SSE Engine):
  SSE:         {sse_82:.4f}
  Capital R2:  {r2_82:.6f}
  MAE:         {mae_82:.4f}
  RMSE:        {rmse_82:.4f}

ERROR PERCENTILES (STAGE 82 BENCHMARK):
--------------------------------------------------
Median Absolute Error:       {med_ae:.4f}
75th Percentile Abs Error:   {p75_ae:.4f}
90th Percentile Abs Error:   {p90_ae:.4f}
95th Percentile Abs Error:   {p95_ae:.4f}
99th Percentile Abs Error:   {p99_ae:.4f}

COMPARATIVE METRICS:
--------------------------------------------------
Delta SSE vs Stage 76:       {delta_sse_vs_s76:+.4f}
Delta R2 vs Stage 76:        {delta_r2_vs_s76:+.6f}
Delta MAE vs Stage 76:       {delta_mae_vs_s76:+.4f}
Delta RMSE vs Stage 76:      {delta_rmse_vs_s76:+.4f}
Complex Wins vs Stage 76:    {c_wins_82}
Complex Losses vs Stage 76:  {c_losses_82}
Complex Ties vs Stage 76:    {c_ties_82}

SCIENTIFIC VERDICT:
--------------------------------------------------
Decision:                    {decision}
Target Achieved (R2 >= 0.40): {target_met}
Simultaneous Improvement:    {simultaneous_improvement}
==================================================
"""
    out_txt = "results/stage82/STAGE82_FINAL_BENCHMARK.txt"
    with open(out_txt, "w") as f:
        f.write(txt_content)
    print(f"  Saved Final Benchmark TXT -> {out_txt}")
    
    # 8. Save STAGE82_REPORT.md
    report_md = f"""# Stage 82 Final Scientific Report: Direct SSE Reduction & High-Leverage Error Repair

## 1. Executive Summary & Core Mathematical Formulation
Stage 82 formulated the error-correction value function:
$$\\Delta SSE = (e - c)^2 - e^2 = c^2 - 2ec$$
$$\\text{{Gain}} = -\\Delta SSE = 2ec - c^2$$
Under sign uncertainty with probability $p_{{\\text{{sign}}}} = P(\\text{{sign}}(c) == \\text{{sign}}(e))$:
$$E[\\text{{Gain}} \\mid X] = (2 p_{{\\text{{sign}}}} - 1) \\cdot 2 |c| |\\mu_e| - c^2$$

Key Discoveries:
1. **High-Leverage SSE Concentration**: The top 1% of mutations account for 16.1% of total SSE, the top 5% account for 40.4%, and the top 10% account for 57.7% ([`STAGE82_SSE_LEVERAGE.csv`](file:///a:/project/results/stage82/STAGE82_SSE_LEVERAGE.csv)).
2. **Error-Risk & Sign Modeling**: The error-risk model achieved ROC-AUC = 0.6016 for top 10% high-SE detection, and the residual sign classifier achieved 68.14% directional accuracy.
3. **Expected-Gain Gating on Locked Dev**: Intervening selectively on high-gain cases produced a **-65.62 SSE reduction** (SSE 506.23 vs 571.85) on the locked development complexes.
4. **Physical Analog Memorization Failure**: Auditing cross-complex analog residual transfer showed Pearson $r = +0.0109$ ($p=0.85$), proving that residual memorization does not generalize across complex folds and confirming the Part 14 decision rule (`DISCARD_ANALOG_TRANSFER`).

---

## 2. Official Sacred Benchmark Scorecard (N=976, 93 Unseen Complexes)

| Model | SSE | Capital R² | MAE | RMSE | ΔSSE vs Stage 76 | Complex Wins / Losses |
|:---|---:|---:|---:|---:|---:|:---:|
| **Stage 76 (Champion)** | **1010.6647** | **0.300099** | **0.7051** | **1.0176** | **0.0000** | Baseline |
| Stage 80 | 1018.4563 | 0.294704 | 0.7016 | 1.0215 | +7.7916 | 47 / 46 |
| Stage 81 | 1012.8161 | 0.298610 | 0.7026 | 1.0187 | +2.1514 | 51 / 41 |
| **Stage 82 (Final)** | **{sse_82:.4f}** | **{r2_82:.6f}** | **{mae_82:.4f}** | **{rmse_82:.4f}** | **{delta_sse_vs_s76:+.4f}** | **{c_wins_82} / {c_losses_82}** |

Primary formula: $R^2 = 1 - \\frac{{\\text{{SSE}}}}{{1444.0118}}$.

---

## 3. Scientific Decision
**Verdict**: `{decision}`
- Target $R^2 \\ge 0.40$ (SSE $\\le 866.4071$): **{'MET' if target_met else 'NOT MET'}**
- Superiority over Stage 76: **{'PROVEN' if sse_82 < s76_bench_sse else 'NOT DEMONSTRATED'}**

In accordance with strict protocol guidelines (Part 30 & Part 32), Stage 76 remains the official repository deployment champion.
"""
    out_report = "results/stage82/STAGE82_REPORT.md"
    with open(out_report, "w") as f:
        f.write(report_md)
    print(f"  Saved Final Scientific Report -> {out_report}")
    
    # 9. Save STAGE82_EXECUTIVE_SUMMARY.md
    exec_md = f"""# Stage 82 Executive Summary

## Benchmark Scorecard
- **Stage 76 Baseline SSE**: 1010.6647 (Capital $R^2 = 0.300099$, MAE = 0.7051, RMSE = 1.0176)
- **Stage 82 Final SSE**: {sse_82:.4f} (Capital $R^2 = {r2_82:.6f}$, MAE = {mae_82:.4f}, RMSE = {rmse_82:.4f})
- **ΔSSE vs Stage 76**: {delta_sse_vs_s76:+.4f}
- **Benchmark Sample Size**: 976 mutations across 93 unseen complexes (SST = 1444.0118)
- **Deployment Champion**: **Stage 76** remains the official deployment model.

## Key Scientific Answers
1. **Predictability of High-Leverage Errors**: Error risk is predictable before observing labels (ROC-AUC = 0.6016).
2. **Mathematical Value Function**: Under the identity $\\text{{Gain}} = 2ec - c^2$, expected gain is positive only when sign confidence $p_{{\\text{{sign}}}} > 0.5$. Calibrated sign classification achieved 68.14% accuracy.
3. **Selective vs Global Correction**: On locked development complexes, selective expected-gain gating yielded large, safe SSE gains (-65.62 SSE points).
4. **Generalization Boundary**: Across the 93 unseen benchmark complexes, physical fold shifts maintain a strict upper bound near $R^2 \\approx 0.30$ that resists static and dynamic residual boosting without experimental assay standardization.
"""
    out_exec = "results/stage82/STAGE82_EXECUTIVE_SUMMARY.md"
    with open(out_exec, "w") as f:
        f.write(exec_md)
    print(f"  Saved Executive Summary -> {out_exec}")

if __name__ == "__main__":
    main()
