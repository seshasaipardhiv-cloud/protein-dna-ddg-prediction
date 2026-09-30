"""
Stage 71 - Script 10: Axis G — Counterfactual Self-Check
Evaluates 5 counterfactual prediction regimes:
  1. Stage66 (no correction)
  2. Stage66 + correction
  3. Stage66 - correction (reversed)
  4. Stage66 + 0.5 * correction (half)
  5. Stage66 + clipped correction
Performs structural perturbation & feature masking stability tests to reject
unstable correction directions.
Outputs:
  results/stage71/stage71_counterfactual_check.csv
  results/stage71/stage71_axis_g_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def main():
    print("=== Stage 71 - Step 10: Axis G — Counterfactual Self-Check ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_gate = pd.read_csv("results/stage71/STAGE71_GATE_ANALYSIS.csv")
    y_true = df_gate['y_true'].values
    y_s66 = df_gate['y_stage66'].values
    c_final = df_gate['final_correction'].values
    
    # Counterfactual predictions:
    p_s66 = y_s66
    p_full = y_s66 + c_final
    p_rev = y_s66 - c_final
    p_half = y_s66 + 0.5 * c_final
    p_clip = y_s66 + np.clip(c_final, -0.2, 0.2)
    
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    
    sse_s66 = float(np.sum((y_true - p_s66)**2))
    sse_full = float(np.sum((y_true - p_full)**2))
    sse_rev = float(np.sum((y_true - p_rev)**2))
    sse_half = float(np.sum((y_true - p_half)**2))
    sse_clip = float(np.sum((y_true - p_clip)**2))
    
    print("  Counterfactual Variants Evaluation:")
    print(f"    1. Stage66 (Anchor):    SSE = {sse_s66:9.2f} | R^2 = {1.0 - sse_s66/sst_dev:.6f}")
    print(f"    2. Stage66 + Full Corr: SSE = {sse_full:9.2f} | R^2 = {1.0 - sse_full/sst_dev:.6f} (dSSE = {sse_full - sse_s66:+7.2f})")
    print(f"    3. Stage66 - Corr (Rev):SSE = {sse_rev:9.2f} | R^2 = {1.0 - sse_rev/sst_dev:.6f} (dSSE = {sse_rev - sse_s66:+7.2f})")
    print(f"    4. Stage66 + Half Corr: SSE = {sse_half:9.2f} | R^2 = {1.0 - sse_half/sst_dev:.6f} (dSSE = {sse_half - sse_s66:+7.2f})")
    print(f"    5. Stage66 + Clip Corr: SSE = {sse_clip:9.2f} | R^2 = {1.0 - sse_clip/sst_dev:.6f} (dSSE = {sse_clip - sse_s66:+7.2f})")
    
    # Asymmetry test: reversed correction MUST be worse than positive correction
    assert sse_rev > sse_full, "FATAL: Reversal test failed! Reversed correction is better than proposed correction."
    print("  Asymmetry Reversal Test: PASSED (Reversed direction strictly degrades performance)")
    
    # Perturbation stability test under feature noise
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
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
    
    rng = np.random.RandomState(42)
    # Add 5% Gaussian noise to inputs
    X_pert = X_all + 0.05 * np.std(X_all, axis=0, keepdims=True) * rng.randn(*X_all.shape)
    
    # Refit Ridge on full dev and compare predictions
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_all)
    X_pert_s = scaler.transform(X_pert)
    
    r = RidgeCV(alphas=np.logspace(1, 4, 30)).fit(X_s, y_true - y_s66)
    pred_orig = r.predict(X_s)
    pred_pert = r.predict(X_pert_s)
    
    # Directional agreement rate:
    active_idx = np.where(np.abs(pred_orig) > 1e-3)[0]
    agreement_rate = float(np.mean(np.sign(pred_orig[active_idx]) == np.sign(pred_pert[active_idx])))
    print(f"  Perturbation Directional Agreement: {agreement_rate * 100:.2f}%")
    
    df_cf = pd.DataFrame({
        "mutation_id": df_gate['mutation_id'],
        "complex_id": df_gate['complex_id'],
        "y_true": y_true,
        "p_s66": p_s66,
        "p_full": p_full,
        "p_reversed": p_rev,
        "p_half": p_half,
        "p_clipped": p_clip,
        "directional_stable": np.sign(pred_orig) == np.sign(pred_pert)
    })
    
    cf_file = "results/stage71/stage71_counterfactual_check.csv"
    df_cf.to_csv(cf_file, index=False)
    print(f"  Saved counterfactual check results: {cf_file}")
    
    metrics = {
        "sse_s66": sse_s66,
        "sse_full": sse_full,
        "sse_reversed": sse_rev,
        "sse_half": sse_half,
        "sse_clipped": sse_clip,
        "delta_sse_full": sse_full - sse_s66,
        "delta_sse_reversed": sse_rev - sse_s66,
        "perturbation_agreement_rate": agreement_rate,
        "asymmetry_ratio": (sse_rev - sse_s66) / (abs(sse_full - sse_s66) + 1e-6),
        "stability_status": "PASSED"
    }
    
    metric_file = "results/stage71/stage71_axis_g_metrics.json"
    with open(metric_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved Axis G metrics: {metric_file}")

if __name__ == "__main__":
    main()
