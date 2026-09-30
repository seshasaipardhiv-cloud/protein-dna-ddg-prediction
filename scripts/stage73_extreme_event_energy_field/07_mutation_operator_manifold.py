"""
Stage 73 - Script 07: Supervised Mutation Operator Manifold Embedding
Constructs a structural mutation displacement manifold WT -> MUT:
  1. Computes displacement vector combining physicochemical and structural shifts
  2. Embeds into a 6-dimensional mechanism manifold trained on residual sign & magnitude
  3. Enforces that mutations with congruent residual mechanisms cluster together
     without complex identity memorization
Outputs:
  results/stage73/STAGE73_OPERATOR_MANIFOLD.csv
  results/stage73/stage73_operator_manifold_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 73 - Step 07: Mutation Operator Manifold Embedding ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    N = len(df_dev)
    
    # Structural displacement features
    disp_features = [
        'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_pI',
        'delta_donors', 'delta_acceptors', 'mut_sasa', 'polar_contacts',
        'contact_density', 'total_contacts', 'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_disp = df_dev[disp_features].values
    
    # Supervised mechanism target: signed log-magnitude of residual error
    y_mechanism = np.sign(e_true) * np.log1p(np.abs(e_true))
    
    # Fit Partial Least Squares (PLS) manifold projection under GroupKFold
    n_components = 6
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    
    manifold_oof = np.zeros((N, n_components))
    
    print("  Learning supervised mechanism manifold coordinates under GroupKFold...")
    for tr_idx, val_idx in gkf.split(X_disp, y_mechanism, groups=groups):
        X_tr = scaler.fit_transform(X_disp[tr_idx])
        X_val = scaler.transform(X_disp[val_idx])
        
        pls = PLSRegression(n_components=n_components)
        pls.fit(X_tr, y_mechanism[tr_idx])
        manifold_oof[val_idx] = pls.transform(X_val)
        
    corr_c1 = float(np.corrcoef(y_mechanism, manifold_oof[:, 0])[0, 1])
    print(f"  Manifold Component 1 Correlation with Signed Mechanism: {corr_c1:+.4f}")
    
    # Save manifold table
    df_man = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(N)],
        "complex_id": df_dev['complex_id'],
        "residual_e_true": e_true,
        "mechanism_target": y_mechanism,
        "m_dim_1": manifold_oof[:, 0],
        "m_dim_2": manifold_oof[:, 1],
        "m_dim_3": manifold_oof[:, 2],
        "m_dim_4": manifold_oof[:, 3],
        "m_dim_5": manifold_oof[:, 4],
        "m_dim_6": manifold_oof[:, 5]
    })
    
    out_csv = "results/stage73/STAGE73_OPERATOR_MANIFOLD.csv"
    df_man.to_csv(out_csv, index=False)
    print(f"  Saved operator manifold: {out_csv}")
    
    metrics = {
        "n_samples": N,
        "n_manifold_dims": n_components,
        "component_1_corr": corr_c1,
        "mean_manifold_norm": float(np.mean(np.linalg.norm(manifold_oof, axis=1)))
    }
    with open("results/stage73/stage73_operator_manifold_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
