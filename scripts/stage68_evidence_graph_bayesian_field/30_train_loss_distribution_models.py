"""
Stage 68 - Script 30: Train Loss Distribution Models
Predicts the complete loss distribution p(L_k | x) for each expert k:
  - Expected loss: E[L_k | x]
  - Loss variance: Var(L_k | x)
  - Tail risk:     CVaR_90(L_k | x)
Conditioned on complex context C^*, interface descriptors, and structural OOD score.
Outputs:
  results/stage68/stage68_loss_distribution_models.npz
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 30: Train Loss Distribution Models ===")
    
    df_oof = pd.read_csv("results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv")
    df_bm  = pd.read_csv("results/stage68/stage68_expert_predictions_bench.csv")
    cmpx   = np.load("results/stage68/stage68_complex_context.npz")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    y_dev = df_oof['y_true'].values
    groups = df_oof['complex_id'].values
    
    pred_cols = [c for c in df_oof.columns if c.startswith('pred_')]
    expert_names = [c.replace('pred_', '') for c in pred_cols]
    
    # Structural features for predicting risk: [C_star (32), Physics (38), OOD_score (1)]
    C_dev = cmpx['C_star_dev']
    C_bm  = cmpx['C_star_bm']
    P_dev = tr_feats['phys_feats']
    P_bm  = bm_feats['phys_feats']
    
    # Compute OOD score: Mahalanobis / Euclidean distance to centroid in structural space
    mean_dev = np.mean(P_dev, axis=0)
    ood_dev = np.linalg.norm(P_dev - mean_dev, axis=1, keepdims=True)
    ood_bm  = np.linalg.norm(P_bm - mean_dev, axis=1, keepdims=True)
    
    X_risk_dev = np.hstack([C_dev, P_dev, ood_dev])
    X_risk_bm  = np.hstack([C_bm,  P_bm,  ood_bm])
    
    scaler = StandardScaler()
    X_risk_dev_s = scaler.fit_transform(X_risk_dev)
    X_risk_bm_s  = scaler.transform(X_risk_bm)
    
    # Compute actual squared losses L_k = (y - hat{y}_k)^2
    losses_dev = {}
    for col, name in zip(pred_cols, expert_names):
        losses_dev[name] = (y_dev - df_oof[col].values)**2
        
    gkf = GroupKFold(n_splits=5)
    
    pred_exp_loss_oof = {}
    pred_exp_loss_bm  = {}
    pred_var_loss_oof = {}
    pred_var_loss_bm  = {}
    pred_cvar_oof     = {}
    pred_cvar_bm      = {}
    
    for name in expert_names:
        L_k = losses_dev[name]
        
        # 1. Expected loss E[L_k | x]
        p_loss_oof = np.zeros_like(y_dev)
        for train_idx, val_idx in gkf.split(X_risk_dev_s, L_k, groups=groups):
            reg = RidgeCV(alphas=np.logspace(-1, 4, 20))
            reg.fit(X_risk_dev_s[train_idx], L_k[train_idx])
            p_loss_oof[val_idx] = reg.predict(X_risk_dev_s[val_idx])
            
        final_reg = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(X_risk_dev_s, L_k)
        p_loss_bm = final_reg.predict(X_risk_bm_s)
        
        # 2. Loss variance Var(L_k | x) approx (L_k - E[L_k])^2
        sq_err_loss = (L_k - p_loss_oof)**2
        p_var_oof = np.zeros_like(y_dev)
        for train_idx, val_idx in gkf.split(X_risk_dev_s, sq_err_loss, groups=groups):
            reg_var = RidgeCV(alphas=np.logspace(-1, 4, 20))
            reg_var.fit(X_risk_dev_s[train_idx], sq_err_loss[train_idx])
            p_var_oof[val_idx] = np.maximum(reg_var.predict(X_risk_dev_s[val_idx]), 1e-4)
            
        final_var = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(X_risk_dev_s, sq_err_loss)
        p_var_bm = np.maximum(final_var.predict(X_risk_bm_s), 1e-4)
        
        # 3. CVaR_90 approx E[L] + 1.645 * sqrt(Var(L)) (parametric Gaussian tail upper bound)
        cvar_oof = p_loss_oof + 1.645 * np.sqrt(p_var_oof)
        cvar_bm  = p_loss_bm + 1.645 * np.sqrt(p_var_bm)
        
        pred_exp_loss_oof[name] = p_loss_oof
        pred_exp_loss_bm[name]  = p_loss_bm
        pred_var_loss_oof[name] = p_var_oof
        pred_var_loss_bm[name]  = p_var_bm
        pred_cvar_oof[name]     = cvar_oof
        pred_cvar_bm[name]      = cvar_bm
        
        print(f"  Expert {name:<12s}: Mean E[Loss] = {np.mean(p_loss_oof):.4f}, Mean CVaR90 = {np.mean(cvar_oof):.4f}")
        
    out_path = "results/stage68/stage68_loss_distribution_models.npz"
    np.savez_compressed(
        out_path,
        pred_exp_loss_oof=pred_exp_loss_oof,
        pred_exp_loss_bm=pred_exp_loss_bm,
        pred_var_loss_oof=pred_var_loss_oof,
        pred_var_loss_bm=pred_var_loss_bm,
        pred_cvar_oof=pred_cvar_oof,
        pred_cvar_bm=pred_cvar_bm,
        expert_names=expert_names
    )
    print(f"  Saved loss distribution models to {out_path}")

if __name__ == "__main__":
    main()
