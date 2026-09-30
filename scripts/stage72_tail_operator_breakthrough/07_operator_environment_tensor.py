"""
Stage 72 - Script 07: Operator x Environment Factorized Tensor
Constructs the low-rank interaction tensor T(mutation_operator, environment_regime)
across rank R in {2, 4, 8, 12} without using complex ID as a feature.
Validates rank under nested complete-complex GroupKFold.
Outputs:
  results/stage72/STAGE72_ENVIRONMENT_TENSOR.csv
  results/stage72/stage72_tensor_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV

def main():
    print("=== Stage 72 - Step 07: Operator x Environment Tensor ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_op = pd.read_csv("results/stage72/STAGE72_OPERATOR_FACTORS.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    
    # 9 latent operator factors
    op_factors = [c for c in df_op.columns if c.startswith('f_')]
    O_mat = df_op[op_factors].values
    
    env_cols = [
        'contact_density', 'total_contacts', 'polar_contacts', 'nonpolar_contacts',
        'min_dna_distance', 'rsa_complex', 'rsa_free', 'is_buried_complex',
        'is_exposed_complex', 'is_interface_buried', 'hb_total', 'hb_backbone',
        'contacts_CP', 'contacts_NP', 'contacts_OP', 'rin_degree', 'rin_closeness',
        'rin_betweenness', 'ss_helix', 'ss_sheet', 'ss_coil'
    ]
    scaler = StandardScaler()
    E_mat = scaler.fit_transform(df_dev[env_cols].values)
    
    # Evaluate rank R in [2, 4, 8, 12] under GroupKFold
    ranks = [2, 4, 8, 12]
    rank_metrics = []
    best_rank = 4
    best_d_sse = 0.0
    
    gkf = GroupKFold(n_splits=5)
    sse_base = float(np.sum(e_true**2))
    
    for R in ranks:
        svd_o = TruncatedSVD(n_components=min(R, O_mat.shape[1]), random_state=42).fit(O_mat)
        svd_e = TruncatedSVD(n_components=R, random_state=42).fit(E_mat)
        
        Zo = svd_o.transform(O_mat)
        Ze = svd_e.transform(E_mat)
        
        # Bilinear interaction tensor: T_ij = Zo_i * Ze_j
        T_features = np.hstack([Zo, Ze, Zo[:, :min(4, Zo.shape[1])] * Ze[:, :min(4, Ze.shape[1])]])
        
        pred_oof = np.zeros(len(e_true))
        for tr_idx, val_idx in gkf.split(T_features, e_true, groups=groups):
            X_tr = scaler.fit_transform(T_features[tr_idx])
            X_val = scaler.transform(T_features[val_idx])
            r = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(X_tr, e_true[tr_idx])
            pred_oof[val_idx] = r.predict(X_val)
            
        corr_r = float(np.corrcoef(e_true, pred_oof)[0, 1])
        sse_r = float(np.sum((e_true - 0.4 * pred_oof)**2))
        d_sse_r = sse_r - sse_base
        
        rank_metrics.append({
            "rank": R,
            "correlation": corr_r,
            "sse": sse_r,
            "delta_sse": d_sse_r
        })
        print(f"  Rank R={R:2d} | Corr={corr_r:+.4f} | SSE={sse_r:9.2f} (dSSE={d_sse_r:+7.2f})")
        
        if d_sse_r < best_d_sse:
            best_d_sse = d_sse_r
            best_rank = R
            
    print(f"  Optimal Selected Tensor Rank: R = {best_rank}")
    
    # Generate final tensor features at optimal rank R
    svd_o = TruncatedSVD(n_components=min(best_rank, O_mat.shape[1]), random_state=42).fit(O_mat)
    svd_e = TruncatedSVD(n_components=best_rank, random_state=42).fit(E_mat)
    Zo_opt = svd_o.transform(O_mat)
    Ze_opt = svd_e.transform(E_mat)
    T_had_opt = Zo_opt * Ze_opt
    
    tensor_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "residual_e": e_true
    })
    for r in range(Zo_opt.shape[1]):
        tensor_df[f"z_op_{r+1}"] = Zo_opt[:, r]
        tensor_df[f"z_env_{r+1}"] = Ze_opt[:, r]
        tensor_df[f"t_interact_{r+1}"] = T_had_opt[:, r]
        
    out_file = "results/stage72/STAGE72_ENVIRONMENT_TENSOR.csv"
    tensor_df.to_csv(out_file, index=False)
    print(f"  Saved environment tensor: {out_file}")
    
    metrics = {
        "optimal_rank": best_rank,
        "rank_evaluation": rank_metrics
    }
    with open("results/stage72/stage72_tensor_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
