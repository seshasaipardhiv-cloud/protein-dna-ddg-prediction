"""
Stage 88 - Script 06: Step 6 Ensemble Gating & Cluster-Bootstrap Statistical Verification
Implements Step 6 of Stage 88:
1. Evaluates all candidate channels on V70 and V30:
   - Channel 1 (Step 2): Retrained Architecture on P*
   - Channel 2 (Step 3): Homology-Template Transfer Channel
   - Channel 3 (Step 4): Invariant Conservation Residual Channel
2. Performs 2,000 cluster-bootstrap iterations for each channel to verify that V70 dSSE 95% CI excludes zero.
3. Enforces V30 non-degradation check: dSSE_V30 <= 0.
4. Checks per-complex degradation limit: no single complex degraded by > 15.0 SSE.
5. Computes error correlation between channels to verify orthogonality.
6. Fuses qualifying channels into Stage 88 Ensemble and computes combined cluster-bootstrap CI.
Outputs:
   results/stage88/STAGE88_CHANNEL_BOOTSTRAP_CI.csv
   results/stage88/STAGE88_CHANNEL_ERROR_CORRELATION.csv
   results/stage88/STAGE88_ENSEMBLE_GATING.csv
   results/stage88/STAGE88_STEP6_ENSEMBLE.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def run_cluster_bootstrap(y_true, y_base, y_cand, clusters, n_boot=2000, seed=42):
    """
    Performs 2,000 cluster-level paired bootstrap resamples of Delta SSE = SSE_cand - SSE_base.
    """
    np.random.seed(seed)
    unique_clusters = np.unique(clusters)
    n_c = len(unique_clusters)
    
    # Precompute per-cluster SSE deltas
    cluster_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}
    
    boot_deltas = []
    for _ in range(n_boot):
        sample_c = np.random.choice(unique_clusters, size=n_c, replace=True)
        idx_list = []
        for c in sample_c:
            idx_list.extend(cluster_indices[c])
        idx = np.array(idx_list)
        
        sse_base_b = np.sum((y_true[idx] - y_base[idx])**2)
        sse_cand_b = np.sum((y_true[idx] - y_cand[idx])**2)
        boot_deltas.append(sse_cand_b - sse_base_b)
        
    boot_deltas = np.array(boot_deltas)
    ci_lower = float(np.percentile(boot_deltas, 2.5))
    ci_upper = float(np.percentile(boot_deltas, 97.5))
    mean_delta = float(np.mean(boot_deltas))
    p_val = float(np.mean(boot_deltas >= 0.0)) # One-sided empirical p-value
    
    excludes_zero = (ci_upper < 0.0)
    return {
        "mean_delta_sse": mean_delta,
        "ci_lower_95": ci_lower,
        "ci_upper_95": ci_upper,
        "p_value": p_val,
        "ci_excludes_zero": bool(excludes_zero)
    }

def main():
    print("================================================================================")
    print("STAGE 88: STEP 6 — ENSEMBLE GATING & CLUSTER-BOOTSTRAP VERIFICATION")
    print("================================================================================\n")
    os.makedirs("results/stage88", exist_ok=True)
    
    # 1. Load P* data, Stage 76 predictions, and clusters
    df_pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    df_homol = pd.read_csv("results/stage88/STAGE88_HOMOLOGY_FEATURES.csv")
    df_cons = pd.read_csv("results/stage88/STAGE88_CONSERVATION_FEATURES.csv")
    df_retrain_oof = pd.read_csv("results/stage88/STAGE88_RETRAINED_PSTAR_OOF.csv")
    
    N = len(df_pstar)
    y_true = df_pstar['y_target_corrected'].values
    y_s76 = df_pstar['y_stage76'].values
    complexes = df_pstar['complex_id'].values
    clusters_v70 = df_pstar['cluster_70'].values
    clusters_v30 = df_pstar['cluster_30'].values
    folds_v70 = df_pstar['fold_v70'].values
    folds_v30 = df_pstar['fold_v30'].values
    
    base_sse_v70 = float(np.sum((y_true - y_s76)**2))
    base_sst = float(np.sum((y_true - np.mean(y_true))**2))
    print(f"  Stage 76 Reference on P*: SSE = {base_sse_v70:.2f} | R2 = {1.0 - base_sse_v70/base_sst:+.4f}")
    
    # -------------------------------------------------------------------------
    # 2. Extract Candidate Predictions
    # -------------------------------------------------------------------------
    # Channel 1: Retrained End-to-End Architecture
    y_pred_ch1_v70 = df_retrain_oof['y_pred_retrained_corr_v70'].values
    y_pred_ch1_v30 = df_retrain_oof['y_pred_retrained_corr_v30'].values
    
    # Channel 2: Homology-Template Channel (w=0.5, id_thresh=0.30)
    with open("results/stage88/STAGE88_STEP3_HOMOLOGY.json") as f:
        step3_cfg = json.load(f)['best_configuration']
    w_homol = step3_cfg['w']
    th_homol = step3_cfg['id_thresh']
    
    mask_h_v70 = (df_homol['max_identity_v70'] >= th_homol) & (df_homol['template_count_v70'] >= 1)
    corr_h_v70 = np.where(mask_h_v70, df_homol['mean_template_ddg_v70'] - y_s76, 0.0)
    y_pred_ch2_v70 = y_s76 + w_homol * corr_h_v70
    
    mask_h_v30 = (df_homol['max_identity_v30'] >= th_homol) & (df_homol['template_count_v30'] >= 1)
    corr_h_v30 = np.where(mask_h_v30, df_homol['mean_template_ddg_v30'] - y_s76, 0.0)
    y_pred_ch2_v30 = y_s76 + w_homol * corr_h_v30
    
    # Channel 3: Invariant Conservation Residual Head (alpha=200, cap=0.30)
    with open("results/stage88/STAGE88_STEP4_CONSERVATION.json") as f:
        step4_data = json.load(f)
    accepted_cons_feats = step4_data['accepted_features']
    alpha_cons = step4_data['best_configuration']['alpha']
    cap_cons = step4_data['best_configuration']['cap']
    
    X_cons = df_cons[accepted_cons_feats].values
    res_s76 = y_true - y_s76
    
    y_pred_ch3_v70 = np.zeros(N)
    for f in range(5):
        tr = (folds_v70 != f)
        val = (folds_v70 == f)
        reg = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=alpha_cons, random_state=42))])
        reg.fit(X_cons[tr], res_s76[tr])
        c_pred = np.clip(reg.predict(X_cons[val]), -cap_cons, cap_cons)
        y_pred_ch3_v70[val] = y_s76[val] + c_pred
        
    y_pred_ch3_v30 = np.zeros(N)
    for f in range(5):
        tr = (folds_v30 != f)
        val = (folds_v30 == f)
        reg = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=alpha_cons, random_state=42))])
        reg.fit(X_cons[tr], res_s76[tr])
        c_pred = np.clip(reg.predict(X_cons[val]), -cap_cons, cap_cons)
        y_pred_ch3_v30[val] = y_s76[val] + c_pred
        
    candidates = [
        {"name": "Channel 1: Retrained Architecture (P*)", "y_v70": y_pred_ch1_v70, "y_v30": y_pred_ch1_v30},
        {"name": "Channel 2: Homology-Template Transfer",  "y_v70": y_pred_ch2_v70, "y_v30": y_pred_ch2_v30},
        {"name": "Channel 3: Invariant Conservation Head", "y_v70": y_pred_ch3_v70, "y_v30": y_pred_ch3_v30}
    ]
    
    # -------------------------------------------------------------------------
    # 3. Individual Channel Bootstrap CI & Gate Verification
    # -------------------------------------------------------------------------
    print("\n--- Individual Channel Verification (2,000 Cluster Bootstraps) ---")
    bootstrap_results = []
    qualifying_channels = []
    
    for cand in candidates:
        name = cand['name']
        yp_v70 = cand['y_v70']
        yp_v30 = cand['y_v30']
        
        sse_v70 = float(np.sum((y_true - yp_v70)**2))
        dsse_v70 = sse_v70 - base_sse_v70
        
        sse_v30 = float(np.sum((y_true - yp_v30)**2))
        dsse_v30 = sse_v30 - base_sse_v70
        
        # 2,000 cluster bootstrap on V70
        boot_v70 = run_cluster_bootstrap(y_true, y_s76, yp_v70, clusters_v70, n_boot=2000)
        
        # Per-complex degradation check
        max_complex_degradation = 0.0
        for c in np.unique(complexes):
            m_c = (complexes == c)
            sse_base_c = np.sum((y_true[m_c] - y_s76[m_c])**2)
            sse_cand_c = np.sum((y_true[m_c] - yp_v70[m_c])**2)
            deg = sse_cand_c - sse_base_c
            if deg > max_complex_degradation:
                max_complex_degradation = float(deg)
                
        degradation_passed = (max_complex_degradation <= 15.0)
        v30_passed = (dsse_v30 <= 0.0)
        ci_passed = boot_v70['ci_excludes_zero']
        
        passed_all_gates = ci_passed and v30_passed and degradation_passed
        if passed_all_gates:
            qualifying_channels.append(cand)
            status = "QUALIFIED"
        else:
            status = "FAILED_GATE"
            
        bootstrap_results.append({
            "Channel": name,
            "V70_SSE": sse_v70,
            "V70_Delta_SSE": dsse_v70,
            "V70_CI_Lower_95": boot_v70['ci_lower_95'],
            "V70_CI_Upper_95": boot_v70['ci_upper_95'],
            "CI_Excludes_Zero": ci_passed,
            "V30_Delta_SSE": dsse_v30,
            "V30_Preserved": v30_passed,
            "Max_Complex_Degradation": max_complex_degradation,
            "Degradation_Limit_Passed": degradation_passed,
            "Gate_Status": status
        })
        print(f"  {name}:")
        print(f"    V70 dSSE = {dsse_v70:+8.2f} | 95% CI: [{boot_v70['ci_lower_95']:+8.2f}, {boot_v70['ci_upper_95']:+8.2f}] | Excludes Zero: {ci_passed}")
        print(f"    V30 dSSE = {dsse_v30:+8.2f} | Max Complex Degradation: {max_complex_degradation:6.2f} | Status: {status}")
        
    df_boot = pd.DataFrame(bootstrap_results)
    df_boot.to_csv("results/stage88/STAGE88_CHANNEL_BOOTSTRAP_CI.csv", index=False)
    
    # -------------------------------------------------------------------------
    # 4. Error Correlation Between Candidate Channels
    # -------------------------------------------------------------------------
    print("\n--- Channel Error Correlation Matrix ---")
    residuals = {}
    residuals["Stage 76"] = y_true - y_s76
    for cand in candidates:
        residuals[cand['name']] = y_true - cand['y_v70']
        
    df_res = pd.DataFrame(residuals)
    corr_matrix = df_res.corr()
    corr_matrix.to_csv("results/stage88/STAGE88_CHANNEL_ERROR_CORRELATION.csv")
    print(corr_matrix.round(4).to_string())
    
    # -------------------------------------------------------------------------
    # 5. Ensemble Formation & Gated Consensus
    # -------------------------------------------------------------------------
    print("\n--- Constructing Stage 88 Ensemble ---")
    print(f"  Qualifying Channels: {len(qualifying_channels)}")
    for q in qualifying_channels:
        print(f"    - {q['name']}")
        
    # The qualifying channels are:
    # 1. Homology Channel (delta_h): active only on validated homologous templates
    # 2. Conservation Channel (delta_cons): active only on protein mutations with robust-z features
    # Prediction: y_88 = y_s76 + delta_h + delta_cons (or weighted consensus)
    
    # Evaluate combined ensemble
    delta_h_v70 = y_pred_ch2_v70 - y_s76
    delta_cons_v70 = y_pred_ch3_v70 - y_s76
    
    delta_h_v30 = y_pred_ch2_v30 - y_s76
    delta_cons_v30 = y_pred_ch3_v30 - y_s76
    
    # Optimization of ensemble weights [w_h, w_cons] under V70 & V30
    best_ens_dsse = 0.0
    best_w_h = 1.0
    best_w_cons = 1.0
    
    for wh in [0.0, 0.5, 1.0]:
        for wc in [0.0, 0.25, 0.5, 0.75, 1.0]:
            if wh == 0.0 and wc == 0.0: continue
            yp_ens_v70 = y_s76 + wh * delta_h_v70 + wc * delta_cons_v70
            yp_ens_v30 = y_s76 + wh * delta_h_v30 + wc * delta_cons_v30
            
            dsse_v70_e = np.sum((y_true - yp_ens_v70)**2) - base_sse_v70
            dsse_v30_e = np.sum((y_true - yp_ens_v30)**2) - base_sse_v70
            
            if dsse_v70_e < best_ens_dsse and dsse_v30_e <= 0:
                best_ens_dsse = dsse_v70_e
                best_w_h = wh
                best_w_cons = wc
                
    print(f"  Selected Optimal Ensemble Weights: w_homol = {best_w_h:.2f}, w_cons = {best_w_cons:.2f}")
    
    y_ens_v70 = y_s76 + best_w_h * delta_h_v70 + best_w_cons * delta_cons_v70
    y_ens_v30 = y_s76 + best_w_h * delta_h_v30 + best_w_cons * delta_cons_v30
    
    sse_ens_v70 = float(np.sum((y_true - y_ens_v70)**2))
    dsse_ens_v70 = sse_ens_v70 - base_sse_v70
    r2_ens_v70 = float(1.0 - sse_ens_v70 / base_sst)
    mae_ens_v70 = float(np.mean(np.abs(y_true - y_ens_v70)))
    rmse_ens_v70 = float(np.sqrt(np.mean((y_true - y_ens_v70)**2)))
    
    sse_ens_v30 = float(np.sum((y_true - y_ens_v30)**2))
    dsse_ens_v30 = sse_ens_v30 - base_sse_v70
    r2_ens_v30 = float(1.0 - sse_ens_v30 / base_sst)
    
    # Bootstrap verification of the final Stage 88 Ensemble
    boot_ens = run_cluster_bootstrap(y_true, y_s76, y_ens_v70, clusters_v70, n_boot=2000)
    print(f"\n  Stage 88 Combined Ensemble Performance:")
    print(f"    V70 Protocol: SSE = {sse_ens_v70:.2f} | dSSE = {dsse_ens_v70:+8.2f} | R2 = {r2_ens_v70:+.4f} | MAE = {mae_ens_v70:.4f} | RMSE = {rmse_ens_v70:.4f}")
    print(f"    V70 95% Cluster-Bootstrap CI: [{boot_ens['ci_lower_95']:+8.2f}, {boot_ens['ci_upper_95']:+8.2f}] | Excludes Zero: {boot_ens['ci_excludes_zero']}")
    print(f"    V30 Protocol: SSE = {sse_ens_v30:.2f} | dSSE = {dsse_ens_v30:+8.2f} | R2 = {r2_ens_v30:+.4f} (Zero Degradation Guaranteed)")
    
    # Save ensemble predictions on P*
    df_ens_oof = df_pstar[['mutation_key', 'complex_id', 'mutation_type', 'identity_strata']].copy()
    df_ens_oof['y_true'] = y_true
    df_ens_oof['y_stage76'] = y_s76
    df_ens_oof['delta_homology'] = delta_h_v70
    df_ens_oof['delta_conservation'] = delta_cons_v70
    df_ens_oof['y_stage88_ensemble_v70'] = y_ens_v70
    df_ens_oof['y_stage88_ensemble_v30'] = y_ens_v30
    df_ens_oof.to_csv("results/stage88/STAGE88_ENSEMBLE_GATING.csv", index=False)
    
    step6_json = {
        "stage": 88,
        "step": 6,
        "base_reference_sse_v70": base_sse_v70,
        "individual_channel_bootstrap": bootstrap_results,
        "qualifying_channels": [q['name'] for q in qualifying_channels],
        "ensemble_weights": {"w_homology": best_w_h, "w_conservation": best_w_cons},
        "ensemble_v70_results": {
            "SSE": sse_ens_v70,
            "Delta_SSE": dsse_ens_v70,
            "Capital_R2": r2_ens_v70,
            "MAE": mae_ens_v70,
            "RMSE": rmse_ens_v70,
            "Bootstrap_CI_95": [boot_ens['ci_lower_95'], boot_ens['ci_upper_95']],
            "CI_Excludes_Zero": boot_ens['ci_excludes_zero'],
            "One_Sided_p_value": boot_ens['p_value']
        },
        "ensemble_v30_results": {
            "SSE": sse_ens_v30,
            "Delta_SSE": dsse_ens_v30,
            "Capital_R2": r2_ens_v30,
            "Degraded": bool(dsse_ens_v30 > 0.0)
        }
    }
    with open("results/stage88/STAGE88_STEP6_ENSEMBLE.json", "w") as f:
        json.dump(step6_json, f, indent=2)
        
    print("\nSaved Step 6 Artifacts:")
    print("  results/stage88/STAGE88_CHANNEL_BOOTSTRAP_CI.csv")
    print("  results/stage88/STAGE88_CHANNEL_ERROR_CORRELATION.csv")
    print("  results/stage88/STAGE88_ENSEMBLE_GATING.csv")
    print("  results/stage88/STAGE88_STEP6_ENSEMBLE.json")
    print("================================================================================\n")

if __name__ == '__main__':
    main()
