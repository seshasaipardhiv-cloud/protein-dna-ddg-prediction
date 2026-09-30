"""
Stage 68 - Script 13: Group-Conditioned Bayesian Hierarchical Field
Builds a generative hierarchical model:
  y_i = mu + f_mutation(m_i) + f_env(e_i) + f_interface(I_i) + f_cross(m_i, e_i, I_i)
        + u_complex(i) + u_family(i) + epsilon_i
with:
  u_complex ~ N(0, sigma_c^2)
  u_family  ~ N(0, sigma_f^2)
For unseen complexes (benchmark and LOCO validation folds):
  The latent complex effect u_complex is inferred strictly from structural context C^*:
  hat{u}_complex = g(C^*)
without using any experimental labels (NO Stage 11 target harmonization, zero leakage).
Outputs:
  results/stage68/stage68_bayesian_hierarchical_field.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 13: Bayesian Hierarchical Field ===")
    
    op_tensor = np.load("results/stage68/stage68_mutation_operator_tensor.npz")
    cross_tensor = np.load("results/stage68/stage68_cross_partner_tensor.npz")
    cmpx = np.load("results/stage68/stage68_complex_context.npz")
    het = np.load("results/stage68/stage68_heterogeneous_graph.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    fam_dev = het['fam_dev']
    fam_bm  = het['fam_bm']
    
    C_dev = cmpx['C_star_dev']
    C_bm  = cmpx['C_star_bm']
    
    # Structural feature matrix for fixed effects:
    # [Z_tensor (96), Z_cross (96)] = 192 dims
    X_fixed_dev = np.hstack([op_tensor['Z_tensor_dev'], cross_tensor['Z_cross_dev']])
    X_fixed_bm  = np.hstack([op_tensor['Z_tensor_bm'],  cross_tensor['Z_cross_bm']])
    
    scaler_fixed = StandardScaler()
    X_fixed_dev_s = scaler_fixed.fit_transform(X_fixed_dev)
    X_fixed_bm_s  = scaler_fixed.transform(X_fixed_bm)
    
    # 5-fold LOCO GroupKFold
    gkf = GroupKFold(n_splits=5)
    pred_bayes_oof = np.zeros_like(y_dev)
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_fixed_dev_s, y_dev, groups=groups)):
        # 1. Fit fixed effects on training fold
        reg_fixed = BayesianRidge(max_iter=300)
        reg_fixed.fit(X_fixed_dev_s[train_idx], y_dev[train_idx])
        pred_fixed_train = reg_fixed.predict(X_fixed_dev_s[train_idx])
        pred_fixed_val   = reg_fixed.predict(X_fixed_dev_s[val_idx])
        
        # Residuals for hierarchical shrinkage
        res_train = y_dev[train_idx] - pred_fixed_train
        
        # 2. Estimate family random effects via empirical Bayes shrinkage
        fam_tr = fam_dev[train_idx]
        u_fam_dict = {}
        var_eps = np.var(res_train) + 1e-4
        var_fam = np.var([np.mean(res_train[fam_tr == f]) for f in np.unique(fam_tr)]) + 1e-4
        
        for f in np.unique(fam_dev):
            idx_f = np.where(fam_tr == f)[0]
            if len(idx_f) > 0:
                n_f = len(idx_f)
                mean_f = np.mean(res_train[idx_f])
                shrink_f = (n_f * var_fam) / (n_f * var_fam + var_eps)
                u_fam_dict[f] = shrink_f * mean_f
            else:
                u_fam_dict[f] = 0.0
                
        # 3. Estimate complex random effects on training fold, and learn transfer function g(C^*)
        cmpx_tr = groups[train_idx]
        unique_cmpx_tr = np.unique(cmpx_tr)
        u_cmpx_vals = []
        C_cmpx_feats = []
        var_cmpx = np.var([np.mean(res_train[cmpx_tr == c]) for c in unique_cmpx_tr]) + 1e-4
        
        for c in unique_cmpx_tr:
            idx_c = np.where(cmpx_tr == c)[0]
            n_c = len(idx_c)
            mean_c = np.mean(res_train[idx_c])
            shrink_c = (n_c * var_cmpx) / (n_c * var_cmpx + var_eps)
            u_c = shrink_c * mean_c
            u_cmpx_vals.append(u_c)
            C_cmpx_feats.append(C_dev[idx_c[0]])
            
        # Fit transfer function predicting complex effect strictly from structural context C^*
        g_transfer = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(np.array(C_cmpx_feats), np.array(u_cmpx_vals))
        
        # Predict validation: fixed + family effect + structure-transferred complex effect
        u_fam_val = np.array([u_fam_dict.get(f, 0.0) for f in fam_dev[val_idx]])
        u_cmpx_val = g_transfer.predict(C_dev[val_idx])
        
        pred_bayes_oof[val_idx] = pred_fixed_val + u_fam_val + u_cmpx_val
        
    # Full fit for benchmark inference
    reg_fixed_full = BayesianRidge(max_iter=300).fit(X_fixed_dev_s, y_dev)
    pred_fixed_dev_full = reg_fixed_full.predict(X_fixed_dev_s)
    pred_fixed_bm_full  = reg_fixed_full.predict(X_fixed_bm_s)
    
    res_full = y_dev - pred_fixed_dev_full
    var_eps_full = np.var(res_full) + 1e-4
    var_fam_full = np.var([np.mean(res_full[fam_dev == f]) for f in np.unique(fam_dev)]) + 1e-4
    u_fam_full = {}
    for f in np.unique(fam_dev):
        idx_f = np.where(fam_dev == f)[0]
        n_f = len(idx_f)
        mean_f = np.mean(res_full[idx_f])
        shrink_f = (n_f * var_fam_full) / (n_f * var_fam_full + var_eps_full)
        u_fam_full[f] = shrink_f * mean_f
        
    unique_cmpx_full = np.unique(groups)
    u_cmpx_full = []
    C_cmpx_full = []
    var_cmpx_full = np.var([np.mean(res_full[groups == c]) for c in unique_cmpx_full]) + 1e-4
    for c in unique_cmpx_full:
        idx_c = np.where(groups == c)[0]
        n_c = len(idx_c)
        mean_c = np.mean(res_full[idx_c])
        shrink_c = (n_c * var_cmpx_full) / (n_c * var_cmpx_full + var_eps_full)
        u_cmpx_full.append(shrink_c * mean_c)
        C_cmpx_full.append(C_dev[idx_c[0]])
        
    g_transfer_full = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(np.array(C_cmpx_full), np.array(u_cmpx_full))
    
    u_fam_bm_full = np.array([u_fam_full.get(f, 0.0) for f in fam_bm])
    u_cmpx_bm_full = g_transfer_full.predict(C_bm)
    pred_bayes_bm = pred_fixed_bm_full + u_fam_bm_full + u_cmpx_bm_full
    
    sse_bayes = float(np.sum((y_dev - pred_bayes_oof)**2))
    r_bayes = float(np.corrcoef(y_dev, pred_bayes_oof)[0, 1])
    print(f"  Bayesian Hierarchical Field LOCO SSE: {sse_bayes:.2f} (r = {r_bayes:.4f})")
    
    out_path = "results/stage68/stage68_bayesian_hierarchical_field.npz"
    np.savez_compressed(
        out_path,
        pred_bayes_oof=pred_bayes_oof.astype(np.float32),
        pred_bayes_bm=pred_bayes_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
