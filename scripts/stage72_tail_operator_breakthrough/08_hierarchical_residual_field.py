"""
Stage 72 - Script 08: Hierarchical Residual Field
Models the residual error hierarchically without complex-ID memorization:
  e_i = global_law + operator_effect + environment_effect + operator_x_environment_interaction
Applies hierarchical Bayesian shrinkage under complete-complex GroupKFold.
Outputs:
  results/stage72/STAGE72_RESIDUAL_FIELD.csv
  results/stage72/stage72_hierarchical_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 72 - Step 08: Hierarchical Residual Field ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_op = pd.read_csv("results/stage72/STAGE72_OPERATOR_FACTORS.csv")
    df_tensor = pd.read_csv("results/stage72/STAGE72_ENVIRONMENT_TENSOR.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    
    # 1. Global features
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_global = df_dev[phys_features].values
    
    # 2. Operator factors
    op_cols = [c for c in df_op.columns if c.startswith('f_')]
    X_op = df_op[op_cols].values
    
    # 3. Environment & Interaction tensor factors
    tensor_cols = [c for c in df_tensor.columns if c.startswith(('z_env', 't_interact'))]
    X_env_tensor = df_tensor[tensor_cols].values
    
    # Assemble full hierarchical feature space
    X_hierarchical = np.hstack([X_global, X_op, X_env_tensor])
    
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    
    pred_hierarchical = np.zeros(len(e_true))
    pred_global_only = np.zeros(len(e_true))
    
    print("  Fitting Hierarchical Bayesian Residual Field under GroupKFold...")
    for tr_idx, val_idx in gkf.split(X_hierarchical, e_true, groups=groups):
        X_tr = scaler.fit_transform(X_hierarchical[tr_idx])
        X_val = scaler.transform(X_hierarchical[val_idx])
        
        # Bayesian Ridge with automatic relevance determination (ARD shrinkage)
        bridge = BayesianRidge(max_iter=300, alpha_1=1e-3, alpha_2=1e-3, lambda_1=1e-3, lambda_2=1e-3)
        bridge.fit(X_tr, e_true[tr_idx])
        pred_hierarchical[val_idx] = bridge.predict(X_val)
        
        # Global only baseline
        r_glob = RidgeCV(alphas=np.logspace(1, 4, 25)).fit(
            scaler.fit_transform(X_global[tr_idx]), e_true[tr_idx]
        )
        pred_global_only[val_idx] = r_glob.predict(scaler.transform(X_global[val_idx]))
        
    corr_hier = float(np.corrcoef(e_true, pred_hierarchical)[0, 1])
    corr_glob = float(np.corrcoef(e_true, pred_global_only)[0, 1])
    
    sse_base = float(np.sum(e_true**2))
    sse_hier = float(np.sum((e_true - np.clip(0.6 * pred_hierarchical, -0.4, 0.4))**2))
    sse_glob = float(np.sum((e_true - np.clip(0.6 * pred_global_only, -0.4, 0.4))**2))
    
    print(f"  Global Only Model:   Corr={corr_glob:+.4f} | SSE={sse_glob:9.2f} (dSSE={sse_glob - sse_base:+7.2f})")
    print(f"  Hierarchical Field:  Corr={corr_hier:+.4f} | SSE={sse_hier:9.2f} (dSSE={sse_hier - sse_base:+7.2f})")
    
    df_field = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "residual_e": e_true,
        "pred_global_only": pred_global_only,
        "pred_hierarchical_field": pred_hierarchical,
        "correction_hierarchical_shrunk": np.clip(0.6 * pred_hierarchical, -0.4, 0.4)
    })
    
    out_file = "results/stage72/STAGE72_RESIDUAL_FIELD.csv"
    df_field.to_csv(out_file, index=False)
    print(f"  Saved hierarchical residual field: {out_file}")
    
    metrics = {
        "corr_global_only": corr_glob,
        "corr_hierarchical_field": corr_hier,
        "sse_baseline": sse_base,
        "sse_global": sse_glob,
        "sse_hierarchical": sse_hier,
        "delta_sse_hierarchical": sse_hier - sse_base
    }
    with open("results/stage72/stage72_hierarchical_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
