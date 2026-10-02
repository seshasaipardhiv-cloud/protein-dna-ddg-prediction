"""
Stage 95 - Script 08: Stage 95 Out-of-Fold Evaluation & Bootstrap CI
Author: Antigravity AI
Date: October 2026

Mission:
Generate official out-of-fold prediction table and comprehensive statistical evaluation:
1. Compile STAGE95_OOF_PREDICTIONS.csv:
   - Contains y_true, y_stage76, y_stage95, residuals, complex gates, action states, and squared errors.
2. Calculate full statistical suite:
   - SSE, capital R2, RMSE, MAE, Pearson r, Spearman rho
   - Complex-level wins, losses, ties with exact two-sided binomial sign test
   - 2,000 cluster bootstrap resamples grouped by complex
3. Outputs:
   - results/stage95/STAGE95_OOF_PREDICTIONS.csv
   - results/stage95/STAGE95_BOOTSTRAP_CI.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest

MECHANISMS = [
    'base_readout',
    'phosphate_contact',
    'packing_cavity',
    'electrostatic',
    'structural_coupling',
    'steric_disruption'
]

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 08: OFFICIAL OUT-OF-FOLD EVALUATION & BOOTSTRAP CI")
    print("=" * 80)
    
    gates_path = "results/stage95/stage95_calibrated_gates.parquet"
    mut_path = "results/stage95/stage95_mutation_episodes.parquet"
    
    assert os.path.exists(gates_path), f"Missing {gates_path}"
    assert os.path.exists(mut_path), f"Missing {mut_path}"
    
    df_gates = pd.read_parquet(gates_path)
    df_mut = pd.read_parquet(mut_path)
    
    # Merge gates into mutations
    cols_to_merge = [
        "complex_id", "gate_Model_D_RandomForest", "gate_domain_support", "mahalanobis_dist",
        "G_C_raw", "G_C_effective", "action_state"
    ] + [f"gate_{m}" for m in MECHANISMS]
    
    df = pd.merge(df_mut, df_gates[cols_to_merge], on="complex_id", how="left")
    
    y_true = df["y_true"].values
    y_s76 = df["y_stage76"].values
    res_s76 = df["residual_s76"].values
    
    # Hierarchical correction: G_C_effective * sum_k (G_k * c_k)
    c_s95 = np.zeros(len(df))
    for m in MECHANISMS:
        c_s95 += df["G_C_effective"].values * df[f"gate_{m}"].values * df[f"c_{m}"].values
        
    y_s95 = y_s76 + c_s95
    res_s95 = y_true - y_s95
    
    se_s76 = res_s76 ** 2
    se_s95 = res_s95 ** 2
    delta_se = se_s95 - se_s76
    
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s76 = float(np.sum(se_s76))
    sse_s95 = float(np.sum(se_s95))
    delta_sse = sse_s95 - sse_s76
    
    r2_s76 = float(1.0 - sse_s76 / sst)
    r2_s95 = float(1.0 - sse_s95 / sst)
    delta_r2 = r2_s95 - r2_s76
    
    rmse_s76 = float(np.sqrt(np.mean(se_s76)))
    rmse_s95 = float(np.sqrt(np.mean(se_s95)))
    
    mae_s76 = float(np.mean(np.abs(res_s76)))
    mae_s95 = float(np.mean(np.abs(res_s95)))
    
    r_s76, _ = pearsonr(y_true, y_s76)
    r_s95, _ = pearsonr(y_true, y_s95)
    
    rho_s76, _ = spearmanr(y_true, y_s76)
    rho_s95, _ = spearmanr(y_true, y_s95)
    
    # Complex-level wins, losses, ties
    df["se_s76"] = se_s76
    df["se_s95"] = se_s95
    comp_perf = df.groupby("complex_id")[["se_s76", "se_s95"]].sum()
    wins = int(np.sum(comp_perf["se_s95"] < comp_perf["se_s76"]))
    losses = int(np.sum(comp_perf["se_s95"] > comp_perf["se_s76"]))
    ties = int(np.sum(comp_perf["se_s95"] == comp_perf["se_s76"]))
    sign_test = binomtest(wins, wins + losses, p=0.5, alternative="two-sided")
    
    print("\n[STAGE 95 DEVELOPMENT PERFORMANCE SUMMARY]")
    print(f"  Sample Size:       N = {len(df)} mutations, {df['complex_id'].nunique()} complexes")
    print(f"  Stage 76 Baseline: SSE = {sse_s76:.4f}, R2 = {r2_s76:.6f}, RMSE = {rmse_s76:.4f}, MAE = {mae_s76:.4f}, r = {r_s76:.4f}, rho = {rho_s76:.4f}")
    print(f"  Stage 95 Gated:    SSE = {sse_s95:.4f}, R2 = {r2_s95:.6f}, RMSE = {rmse_s95:.4f}, MAE = {mae_s95:.4f}, r = {r_s95:.4f}, rho = {rho_s95:.4f}")
    print(f"  Delta SSE:         {delta_sse:+.4f}")
    print(f"  Delta R2:          {delta_r2:+.6f}")
    print(f"  Delta MAE:         {mae_s95 - mae_s76:+.4f}")
    print(f"  Delta Pearson r:   {r_s95 - r_s76:+.4f}")
    print(f"  Complex Records:   {wins} Wins / {losses} Losses / {ties} Ties (Net +{wins - losses}, p={sign_test.pvalue:.4e})")
    
    # Action distributions
    n_base = int(np.sum(df["action_state"] == "BASELINE"))
    n_part = int(np.sum(df["action_state"] == "PARTIAL_CORRECTION"))
    n_full = int(np.sum(df["action_state"] == "FULL_CORRECTION"))
    print(f"\n[ACTION DISTRIBUTION AT MUTATION LEVEL]")
    print(f"  BASELINE (Deferred):       {n_base} ({n_base/len(df)*100:.1f}%)")
    print(f"  PARTIAL_CORRECTION:        {n_part} ({n_part/len(df)*100:.1f}%)")
    print(f"  FULL_CORRECTION:           {n_full} ({n_full/len(df)*100:.1f}%)")
    
    # 2,000 Cluster Bootstrap Resamples by Complex
    print("\nComputing 2,000 clustered bootstrap iterations by complex...")
    np.random.seed(42)
    unique_complexes = df["complex_id"].unique()
    n_c = len(unique_complexes)
    
    boot_delta_sse = []
    boot_delta_r2 = []
    boot_delta_mae = []
    
    comp_to_idx = {c: np.where(df["complex_id"].values == c)[0] for c in unique_complexes}
    
    for _ in range(2000):
        boot_comps = np.random.choice(unique_complexes, size=n_c, replace=True)
        boot_idx = np.concatenate([comp_to_idx[c] for c in boot_comps])
        
        yt_b = y_true[boot_idx]
        s76_b = y_s76[boot_idx]
        s95_b = y_s95[boot_idx]
        
        sst_b = np.sum((yt_b - np.mean(yt_b)) ** 2)
        sse76_b = np.sum((yt_b - s76_b) ** 2)
        sse95_b = np.sum((yt_b - s95_b) ** 2)
        
        boot_delta_sse.append(sse95_b - sse76_b)
        boot_delta_r2.append((1.0 - sse95_b / sst_b) - (1.0 - sse76_b / sst_b))
        boot_delta_mae.append(np.mean(np.abs(yt_b - s95_b)) - np.mean(np.abs(yt_b - s76_b)))
        
    ci_sse = (np.percentile(boot_delta_sse, 2.5), np.percentile(boot_delta_sse, 97.5))
    ci_r2 = (np.percentile(boot_delta_r2, 2.5), np.percentile(boot_delta_r2, 97.5))
    ci_mae = (np.percentile(boot_delta_mae, 2.5), np.percentile(boot_delta_mae, 97.5))
    
    print(f"  Delta SSE 95% Clustered CI: [{ci_sse[0]:+.4f}, {ci_sse[1]:+.4f}]")
    print(f"  Delta R2  95% Clustered CI: [{ci_r2[0]:+.6f}, {ci_r2[1]:+.6f}]")
    print(f"  Delta MAE 95% Clustered CI: [{ci_mae[0]:+.4f}, {ci_mae[1]:+.4f}]")
    
    # Save Bootstrap CI Table
    df_boot = pd.DataFrame([{
        "metric": "delta_sse", "point_estimate": delta_sse, "ci_lower_2.5": ci_sse[0], "ci_upper_97.5": ci_sse[1]
    }, {
        "metric": "delta_r2", "point_estimate": delta_r2, "ci_lower_2.5": ci_r2[0], "ci_upper_97.5": ci_r2[1]
    }, {
        "metric": "delta_mae", "point_estimate": mae_s95 - mae_s76, "ci_lower_2.5": ci_mae[0], "ci_upper_97.5": ci_mae[1]
    }])
    out_ci_csv = "results/stage95/STAGE95_BOOTSTRAP_CI.csv"
    df_boot.to_csv(out_ci_csv, index=False)
    
    # Save Official Out-of-Fold Predictions
    df_out = pd.DataFrame({
        "mutation_identifier": df["mutation_identifier"],
        "complex_id": df["complex_id"],
        "y_true": y_true,
        "y_stage76": y_s76,
        "residual_s76": res_s76,
        "c_candidate": df["c_candidate"],
        "gate_meta": df["gate_Model_D_RandomForest"],
        "gate_domain": df["gate_domain_support"],
        "mahalanobis_dist": df["mahalanobis_dist"],
        "G_C_raw": df["G_C_raw"],
        "G_C_effective": df["G_C_effective"],
        "action_state": df["action_state"],
        "correction_stage95": c_s95,
        "y_stage95": y_s95,
        "residual_s95": res_s95,
        "se_s76": se_s76,
        "se_s95": se_s95,
        "delta_sq_err": delta_se
    })
    out_oof_csv = "results/stage95/STAGE95_OOF_PREDICTIONS.csv"
    df_out.to_csv(out_oof_csv, index=False)
    
    print(f"\nOutputs written:")
    print(f"  - {out_oof_csv} ({df_out.shape})")
    print(f"  - {out_ci_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
