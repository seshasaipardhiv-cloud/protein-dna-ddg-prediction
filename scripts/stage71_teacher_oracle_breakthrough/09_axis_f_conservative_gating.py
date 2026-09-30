"""
Stage 71 - Script 09: Axis F — Conservative Gated Correction
Builds a utility-aware monotonic gate:
  g_i = alpha * s_disagree * s_dist * s_advantage in [0, 1]
Enforces safety constraints:
  - If expert disagreement increases, gate activity shrinks.
  - If structural domain distance increases, maximum correction bound shrinks.
  - If predicted oracle advantage <= 0, gate is strictly deactivated (0).
  - Adaptive hard bounds: |correction| <= min(0.5, 0.2 + 0.3 * g_i)
Learns optimal global alpha strictly from development OOF GroupKFold.
Outputs:
  results/stage71/STAGE71_GATE_ANALYSIS.csv
  results/stage71/stage71_axis_f_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def main():
    print("=== Stage 71 - Step 09: Axis F — Conservative Gated Correction ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    X_all = np.hstack([X_phys, Delta])
    
    # 1. Base Residual Prediction under GroupKFold
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    raw_res_pred = np.zeros(len(e_true))
    
    for tr_idx, val_idx in gkf.split(X_all, e_true, groups=groups):
        X_tr = scaler.fit_transform(X_all[tr_idx])
        X_val = scaler.transform(X_all[val_idx])
        r = RidgeCV(alphas=np.logspace(1, 4, 30)).fit(X_tr, e_true[tr_idx])
        raw_res_pred[val_idx] = r.predict(X_val)
        
    # 2. Gate Factors:
    # A. Expert Disagreement Variance
    disagree_var = np.var(Delta, axis=1)
    med_var = np.median(disagree_var) + 1e-6
    s_disagree = np.exp(-0.5 * disagree_var / med_var)
    
    # B. Domain Distance (from Axis E adaptation diagnostics)
    df_adapt = pd.read_csv("results/stage71/STAGE71_DOMAIN_ADAPTATION.csv")
    d_mahal = df_adapt[df_adapt['split'] == 'development']['mahalanobis_dist'].values
    med_dist = np.median(d_mahal) + 1e-6
    s_dist = 1.0 / (1.0 + 0.5 * (d_mahal / med_dist))
    
    # C. Predicted Oracle Advantage
    df_adv = pd.read_csv("results/stage71/STAGE71_ORACLE_ADVANTAGE.csv")
    pred_gain = df_adv['max_advantage_pred'].values
    s_adv = np.tanh(np.maximum(0.0, 2.0 * pred_gain))
    
    # Base Utility Score: u_i = s_disagree * s_dist * s_adv
    u_base = s_disagree * s_dist * s_adv
    
    # Sweep alpha under GroupKFold OOF to select optimal global scale
    sse_base = float(np.sum(e_true**2))
    sweep_results = []
    
    alphas = [0.0, 0.25, 0.50, 0.70, 0.75, 1.00]
    best_alpha = 0.0
    best_sse = sse_base
    best_g = np.zeros(len(e_true))
    best_corr_final = np.zeros(len(e_true))
    
    print("\n  Evaluating Gating under Complete-Complex GroupKFold:")
    for alpha in alphas:
        g = alpha * u_base
        bound = np.minimum(0.5, 0.2 + 0.3 * g)
        corr_gated = np.clip(g * raw_res_pred, -bound, bound)
        sse_gated = float(np.sum((e_true - corr_gated)**2))
        delta_sse = sse_gated - sse_base
        active_pct = float(np.mean(np.abs(corr_gated) > 1e-4) * 100)
        
        sweep_results.append({
            "alpha": alpha,
            "sse": sse_gated,
            "delta_sse": delta_sse,
            "active_percentage": active_pct,
            "mean_correction_magnitude": float(np.mean(np.abs(corr_gated)))
        })
        print(f"    Alpha={alpha:.2f} | SSE={sse_gated:9.2f} (dSSE={delta_sse:+7.2f}) | Active={active_pct:5.1f}% | Mean|c|={float(np.mean(np.abs(corr_gated))):.4f}")
        
        if sse_gated < best_sse:
            best_sse = sse_gated
            best_alpha = alpha
            best_g = g
            best_corr_final = corr_gated
            
    print(f"\n  Selected Frozen Gate Alpha: {best_alpha:.2f} (Achieved dSSE: {best_sse - sse_base:+.2f})")
    
    # Save Gate Analysis CSV
    gate_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "y_true": y_true,
        "y_stage66": y_s66,
        "e_true": e_true,
        "raw_res_pred": raw_res_pred,
        "s_disagree": s_disagree,
        "s_dist": s_dist,
        "s_advantage": s_adv,
        "gate_activity": best_g,
        "safe_bound": np.minimum(0.5, 0.2 + 0.3 * best_g),
        "final_correction": best_corr_final,
        "y_pred_gated": y_s66 + best_corr_final
    })
    
    out_file = "results/stage71/STAGE71_GATE_ANALYSIS.csv"
    gate_df.to_csv(out_file, index=False)
    print(f"  Saved gate analysis: {out_file}")
    
    metrics = {
        "best_alpha": best_alpha,
        "baseline_sse": sse_base,
        "best_gated_sse": best_sse,
        "delta_sse": best_sse - sse_base,
        "active_correction_pct": float(np.mean(np.abs(best_corr_final) > 1e-4) * 100),
        "mean_correction_mag": float(np.mean(np.abs(best_corr_final))),
        "median_correction_mag": float(np.median(np.abs(best_corr_final))),
        "max_correction_mag": float(np.max(np.abs(best_corr_final))),
        "alpha_sweep": sweep_results
    }
    
    metric_file = "results/stage71/stage71_axis_f_metrics.json"
    with open(metric_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved Axis F metrics: {metric_file}")

if __name__ == "__main__":
    main()
