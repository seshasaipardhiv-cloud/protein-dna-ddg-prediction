"""
Stage 71 - Script 07: Axis D — Domain-Invariant Correction Learning
Creates synthetic structural environments across development complexes by partitioning on:
  1. Contact Density & Packing
  2. Hydrogen-Bond & Polar Interaction Network
  3. Electrostatic Perturbation & Charge Swaps
  4. SASA / Exposure Regime
  5. Distance to DNA (Proximal vs Distal)
Trains invariant residual correction models under Leave-One-Environment-Out (LOEO).
Outputs:
  results/stage71/stage71_environment_holdouts.csv
  results/stage71/stage71_axis_d_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def main():
    print("=== Stage 71 - Step 07: Axis D — Domain-Invariant Correction Learning ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    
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
    
    # Define 5 synthetic environments from development properties:
    contact_density = df_dev['contact_density'].values
    delta_charge = np.abs(df_dev['delta_charge'].values)
    hb_total = df_dev['hb_total'].values
    mut_sasa = df_dev['mut_sasa'].values
    min_dna_dist = df_dev['min_dna_distance'].values if 'min_dna_distance' in df_dev.columns else np.zeros(len(df_dev))
    
    environments = np.zeros(len(df_dev), dtype=int)
    # Env 0: High contact density (dense core)
    # Env 1: High charge perturbation (|delta_charge| >= 1)
    # Env 2: High hydrogen bonding (hb_total >= 3)
    # Env 3: High SASA / Exposed
    # Env 4: Distal / Moderate
    q_dense = np.percentile(contact_density, 75)
    q_sasa = np.percentile(mut_sasa, 75)
    
    for i in range(len(df_dev)):
        if delta_charge[i] >= 1.0:
            environments[i] = 1
        elif contact_density[i] >= q_dense:
            environments[i] = 0
        elif hb_total[i] >= 3:
            environments[i] = 2
        elif mut_sasa[i] >= q_sasa:
            environments[i] = 3
        else:
            environments[i] = 4
            
    env_names = [
        "High_Contact_Density",
        "High_Charge_Perturbation",
        "High_Hydrogen_Bonding",
        "High_SASA_Exposed",
        "Distal_Moderate"
    ]
    
    print("  Environment distribution:")
    for env_id, name in enumerate(env_names):
        count = int(np.sum(environments == env_id))
        print(f"    Env {env_id} ({name}): N = {count}")
        
    # Leave-One-Environment-Out (LOEO) evaluation
    scaler = StandardScaler()
    pred_loeo = np.zeros(len(e_true))
    env_metrics = []
    
    for test_env in range(5):
        tr_idx = np.where(environments != test_env)[0]
        val_idx = np.where(environments == test_env)[0]
        
        X_tr = scaler.fit_transform(X_all[tr_idx])
        X_val = scaler.transform(X_all[val_idx])
        
        # Fit Ridge on other environments
        r = RidgeCV(alphas=np.logspace(1, 4, 30)).fit(X_tr, e_true[tr_idx])
        pred_val = r.predict(X_val)
        pred_loeo[val_idx] = pred_val
        
        e_val = e_true[val_idx]
        sse_base_env = float(np.sum(e_val**2))
        corr_env = float(np.corrcoef(e_val, pred_val)[0, 1]) if np.std(pred_val) > 1e-6 else 0.0
        
        # Shrunk prediction: scale = 0.5, cap = 0.3
        corr_safe = np.clip(0.5 * pred_val, -0.3, 0.3)
        sse_corr_env = float(np.sum((e_val - corr_safe)**2))
        
        env_metrics.append({
            "env_id": test_env,
            "env_name": env_names[test_env],
            "n_samples": len(val_idx),
            "baseline_sse": sse_base_env,
            "corrected_sse": sse_corr_env,
            "delta_sse": sse_corr_env - sse_base_env,
            "correlation": corr_env,
            "passed": bool(sse_corr_env <= sse_base_env)
        })
        
    overall_base_sse = float(np.sum(e_true**2))
    overall_corr_sse = float(np.sum((e_true - np.clip(0.5 * pred_loeo, -0.3, 0.3))**2))
    overall_corr = float(np.corrcoef(e_true, pred_loeo)[0, 1])
    
    df_env = pd.DataFrame(env_metrics)
    env_file = "results/stage71/stage71_environment_holdouts.csv"
    df_env.to_csv(env_file, index=False)
    print(f"  Saved environment holdout results: {env_file}")
    
    metrics = {
        "n_environments": 5,
        "overall_loeo_correlation": overall_corr,
        "overall_baseline_sse": overall_base_sse,
        "overall_loeo_corrected_sse": overall_corr_sse,
        "overall_delta_sse": overall_corr_sse - overall_base_sse,
        "environments_passed": int(sum(m['passed'] for m in env_metrics)),
        "environment_breakdown": env_metrics
    }
    
    metric_file = "results/stage71/stage71_axis_d_metrics.json"
    with open(metric_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Overall LOEO Delta SSE: {metrics['overall_delta_sse']:+.2f} (Corr: {overall_corr:+.4f})")
    print(f"  Passed {metrics['environments_passed']} / 5 environments")
    print(f"  Saved Axis D metrics: {metric_file}")

if __name__ == "__main__":
    main()
