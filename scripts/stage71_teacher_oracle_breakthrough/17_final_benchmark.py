"""
Stage 71 - Script 17: Official Frozen Benchmark Evaluation
Evaluates the frozen Stage 71 Teacher-Anchored Residual Distillation System
on the official blind benchmark:
  - N = 976 single-point mutations
  - 93 completely unseen PDB complexes
  - Total Sum of Squares (SST): 1444.0118
  - Official Formula: Capital R^2 = 1.0 - (SSE / 1444.0118)
  - Immutable Baseline: Stage 66 Champion (SSE = 1019.7787, R^2 = 0.293788)
Outputs:
  results/stage71/STAGE71_PREDICTIONS.csv
  results/stage71/STAGE71_RESULT.json
  results/stage71/STAGE71_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 71 - Step 17: Official Frozen Benchmark Evaluation ===")
    
    # 1. Verify Governance Access
    gov_file = "results/stage71/stage71_governance.json"
    with open(gov_file, "r") as f:
        gov = json.load(f)
    assert gov.get("BENCHMARK_ACCESS_ALLOWED", False), "FATAL: Benchmark access is sealed! Run Script 16 first."
    
    # 2. Load Frozen Configuration
    config_file = "results/stage71/STAGE71_FROZEN_CONFIG.json"
    with open(config_file, "r") as f:
        config = json.load(f)
    win_cfg = config['winning_configuration']
    alpha_gate = config['hyperparameters']['best_alpha_gate']
    print(f"  Evaluating Frozen Configuration: {win_cfg} (Alpha Gate: {alpha_gate:.2f})")
    
    # 3. Load Development Data for Model Fitting
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    e_dev = y_dev - y_s66_dev
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys_dev = df_dev[phys_features].values
    Delta_dev = df_oof[exp_cols].values - y_s66_dev[:, None]
    X_dev_all = np.hstack([X_phys_dev, Delta_dev])
    
    # 4. Load Benchmark Unlabeled Structures and Candidate Experts
    df_bm_struct = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_bm_exp = pd.read_csv("results/stage70/stage70_expert_predictions_bench.csv")
    df_bm_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    
    y_s66_bm = df_bm_s66['y_stage66'].values
    y_true_bm = df_bm_s66['y_true'].values
    complex_ids_bm = df_bm_s66['complex_id'].values
    
    N = len(y_true_bm)
    assert N == 976, f"FATAL: Expected 976 benchmark mutations, got {N}"
    n_complexes = int(len(np.unique(complex_ids_bm)))
    assert n_complexes == 93, f"FATAL: Expected 93 unseen complexes, got {n_complexes}"
    SST = 1444.0118
    
    X_phys_bm = df_bm_struct[phys_features].values
    Delta_bm = df_bm_exp[exp_cols].values - y_s66_bm[:, None]
    X_bm_all = np.hstack([X_phys_bm, Delta_bm])
    
    # 5. Fit Frozen Model on Full Development Pool
    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev_all)
    X_bm_s = scaler.transform(X_bm_all)
    
    # Fit Ridge residual predictor
    r_model = RidgeCV(alphas=np.logspace(1, 4, 30)).fit(X_dev_s, e_dev)
    pred_res_raw = r_model.predict(X_bm_s)
    
    # 6. Compute Benchmark Utility Gate Factors
    # Disagreement factor
    disagree_bm = np.var(Delta_bm, axis=1)
    disagree_dev = np.var(Delta_dev, axis=1)
    s_disagree_bm = np.exp(-0.5 * disagree_bm / (np.median(disagree_dev) + 1e-6))
    
    # Domain distance factor
    adapter = np.load("results/stage71/stage71_coral_adapter.npz")
    Ct = adapter['Ct']
    mu_t = adapter['mu_t']
    Ct_inv = np.linalg.pinv(Ct)
    d_mahal_bm = np.sqrt(np.sum(((X_phys_bm - mu_t) @ Ct_inv) * (X_phys_bm - mu_t), axis=1))
    s_dist_bm = 1.0 / (1.0 + 0.5 * (d_mahal_bm / (np.median(d_mahal_bm) + 1e-6)))
    
    # Expected gain / oracle advantage student factor
    df_adv_dev = pd.read_csv("results/stage71/STAGE71_ORACLE_ADVANTAGE.csv")
    r_gain = RidgeCV(alphas=np.logspace(1, 4, 30)).fit(X_dev_s, df_adv_dev['max_advantage_true'].values)
    pred_gain_bm = r_gain.predict(X_bm_s)
    s_adv_bm = np.tanh(np.maximum(0.0, 2.0 * pred_gain_bm))
    
    # Final utility gate on benchmark
    g_bm = alpha_gate * s_disagree_bm * s_dist_bm * s_adv_bm
    safe_bound_bm = np.minimum(0.4, 0.2 + 0.2 * g_bm)
    final_correction = np.clip(g_bm * pred_res_raw, -safe_bound_bm, safe_bound_bm)
    
    y_stage71 = y_s66_bm + final_correction
    
    # 7. Compute Official Benchmark Metrics
    sse_s66 = float(np.sum((y_true_bm - y_s66_bm)**2))
    r2_s66  = 1.0 - (sse_s66 / SST)
    
    sse_s71 = float(np.sum((y_true_bm - y_stage71)**2))
    r2_s71  = 1.0 - (sse_s71 / SST)
    
    mae_s66 = float(np.mean(np.abs(y_true_bm - y_s66_bm)))
    mae_s71 = float(np.mean(np.abs(y_true_bm - y_stage71)))
    
    rmse_s66 = float(np.sqrt(np.mean((y_true_bm - y_s66_bm)**2)))
    rmse_s71 = float(np.sqrt(np.mean((y_true_bm - y_stage71)**2)))
    
    pearson_s66 = float(pearsonr(y_true_bm, y_s66_bm)[0])
    pearson_s71 = float(pearsonr(y_true_bm, y_stage71)[0])
    
    delta_sse = sse_s71 - sse_s66
    delta_r2  = r2_s71 - r2_s66
    
    # Complex-level wins / losses / ties
    complex_wins = 0
    complex_losses = 0
    complex_ties = 0
    unique_complexes = np.unique(complex_ids_bm)
    for c in unique_complexes:
        idx = np.where(complex_ids_bm == c)[0]
        sse_66_c = np.sum((y_true_bm[idx] - y_s66_bm[idx])**2)
        sse_71_c = np.sum((y_true_bm[idx] - y_stage71[idx])**2)
        if sse_71_c < sse_66_c - 1e-5:
            complex_wins += 1
        elif sse_71_c > sse_66_c + 1e-5:
            complex_losses += 1
        else:
            complex_ties += 1
            
    active_count = int(np.sum(np.abs(final_correction) >= 0.005))
    active_pct = float(active_count / N * 100)
    
    status = "SUCCESSFUL_BREAKTHROUGH" if r2_s71 >= 0.400000 else ("IMPROVEMENT" if sse_s71 < sse_s66 else "STAGE66_RETAINED")
    
    # 8. Save STAGE71_PREDICTIONS.csv
    pred_df = pd.DataFrame({
        "mutation_id": df_bm_s66['mutation_id'] if 'mutation_id' in df_bm_s66.columns else [f"MUT_{i}" for i in range(N)],
        "complex_id": complex_ids_bm,
        "wild_type": df_bm_s66['wild_type'],
        "mutant": df_bm_s66['mutant'],
        "y_true": y_true_bm,
        "y_stage66": y_s66_bm,
        "raw_residual_pred": pred_res_raw,
        "gate_activity": g_bm,
        "stage71_correction": final_correction,
        "y_stage71": y_stage71,
        "is_active_71": np.abs(final_correction) >= 0.005
    })
    pred_file = "results/stage71/STAGE71_PREDICTIONS.csv"
    pred_df.to_csv(pred_file, index=False)
    print(f"\n  Saved official predictions: {pred_file}")
    
    # 9. Save STAGE71_RESULT.json
    result_dict = {
        "benchmark": {
            "n_mutations": N,
            "n_complexes": n_complexes,
            "total_sst": SST,
            "official_formula": "1.0 - (SSE / 1444.0118)"
        },
        "stage66_champion": {
            "sse": sse_s66,
            "capital_r2": r2_s66,
            "mae": mae_s66,
            "rmse": rmse_s66,
            "pearson_r": pearson_s66
        },
        "stage71_result": {
            "sse": sse_s71,
            "capital_r2": r2_s71,
            "mae": mae_s71,
            "rmse": rmse_s71,
            "pearson_r": pearson_s71,
            "active_correction_count": active_count,
            "active_correction_pct": active_pct
        },
        "deltas": {
            "delta_sse": delta_sse,
            "delta_capital_r2": delta_r2,
            "delta_mae": mae_s71 - mae_s66,
            "delta_rmse": rmse_s71 - rmse_s66,
            "delta_pearson_r": pearson_s71 - pearson_s66
        },
        "complex_level": {
            "wins": complex_wins,
            "losses": complex_losses,
            "ties": complex_ties,
            "net_wins": complex_wins - complex_losses
        },
        "status": status
    }
    
    result_json_file = "results/stage71/STAGE71_RESULT.json"
    with open(result_json_file, "w") as f:
        json.dump(result_dict, f, indent=2)
    print(f"  Saved result JSON: {result_json_file}")
    
    # 10. Save STAGE71_RESULT.txt
    txt_content = f"""================================================================================
STAGE 71 — OFFICIAL BENCHMARK RESULT
================================================================================
Configuration:         Teacher-Anchored Residual Distillation ({win_cfg})
Benchmark Size:        N = 976 single-point mutations across 93 unseen PDB complexes
Total SST:             1444.0118
Stage 66 Champion SSE: {sse_s66:.4f}  (Capital R^2 = {r2_s66:.6f})
Stage 71 Official SSE: {sse_s71:.4f}  (Capital R^2 = {r2_s71:.6f})
Delta SSE vs Stage 66: {delta_sse:+.4f}
Delta R^2 vs Stage 66: {delta_r2:+.6f}
Pearson r:             {pearson_s71:.4f} (Stage 66 = {pearson_s66:.4f})
MAE:                   {mae_s71:.4f} (Stage 66 = {mae_s66:.4f})
RMSE:                  {rmse_s71:.4f} (Stage 66 = {rmse_s66:.4f})
Complex Win/Loss/Tie:  {complex_wins} Wins / {complex_losses} Losses / {complex_ties} Ties (Net: {complex_wins - complex_losses:+d})
Active Corrections:    {active_count} / {N} ({active_pct:.1f}%)
Status:                {status}
================================================================================
"""
    result_txt_file = "results/stage71/STAGE71_RESULT.txt"
    with open(result_txt_file, "w") as f:
        f.write(txt_content)
    print(f"  Saved result TXT: {result_txt_file}")
    print(txt_content)

if __name__ == "__main__":
    main()
