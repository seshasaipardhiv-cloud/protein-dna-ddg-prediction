"""
Stage 69 - Script 31: Train Structural Risk & Uncertainty Model
Predicts expected risk and tail risk distribution for each expert k:
  - E[L_k | x]: Expected loss
  - CVaR_90(L_k | x): 90th percentile tail risk
Conditioned on causal representations, domain shift distance, and interface curvature.
Outputs:
  results/stage69/stage69_risk_model.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 31: Train Risk & Uncertainty Model ===")
    
    df_oof = pd.read_csv("results/stage69/STAGE69_EXPERT_PREDICTIONS_OOF.csv")
    df_bm  = pd.read_csv("results/stage69/stage69_expert_predictions_bench.csv")
    split  = np.load("results/stage69/stage69_causal_nuisance_split.npz")
    
    y_dev = df_oof['y_true'].values
    groups = df_oof['complex_id'].values
    
    X_dev = split['X_causal_dev']
    X_bm  = split['X_causal_bm']
    
    pred_cols = [c for c in df_oof.columns if c.startswith('pred_')]
    expert_names = [c.replace('pred_', '') for c in pred_cols]
    
    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev)
    scaler_bm = StandardScaler()
    X_bm_s  = scaler_bm.fit_transform(X_bm)
    
    gkf = GroupKFold(n_splits=5)
    
    pred_exp_loss_oof = {}
    pred_exp_loss_bm  = {}
    pred_cvar_oof     = {}
    pred_cvar_bm      = {}
    
    for name in expert_names:
        L_k = (y_dev - df_oof[f"pred_{name}"].values)**2
        
        p_loss_oof = np.zeros_like(y_dev)
        for train_idx, val_idx in gkf.split(X_dev_s, L_k, groups=groups):
            reg = RidgeCV(alphas=np.logspace(0, 5, 20))
            reg.fit(X_dev_s[train_idx], L_k[train_idx])
            p_loss_oof[val_idx] = reg.predict(X_dev_s[val_idx])
            
        final_reg = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X_dev_s, L_k)
        p_loss_bm = final_reg.predict(X_bm_s)
        
        # Ensure physical loss bounds
        p_loss_oof = np.maximum(p_loss_oof, 0.05)
        p_loss_bm  = np.maximum(p_loss_bm, 0.05)
        
        sq_err = (L_k - p_loss_oof)**2
        p_var_oof = np.zeros_like(y_dev)
        for train_idx, val_idx in gkf.split(X_dev_s, sq_err, groups=groups):
            reg_v = RidgeCV(alphas=np.logspace(0, 5, 20))
            reg_v.fit(X_dev_s[train_idx], sq_err[train_idx])
            p_var_oof[val_idx] = np.maximum(reg_v.predict(X_dev_s[val_idx]), 1e-4)
            
        final_var = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X_dev_s, sq_err)
        p_var_bm = np.maximum(final_var.predict(X_bm_s), 1e-4)
        
        cvar_oof = p_loss_oof + 1.645 * np.sqrt(p_var_oof)
        cvar_bm  = p_loss_bm  + 1.645 * np.sqrt(p_var_bm)
        
        pred_exp_loss_oof[name] = p_loss_oof
        pred_exp_loss_bm[name]  = p_loss_bm
        pred_cvar_oof[name]     = cvar_oof
        pred_cvar_bm[name]      = cvar_bm
        
        print(f"  Expert {name:<16s}: E[Loss] = {np.mean(p_loss_oof):.4f} | CVaR90 = {np.mean(cvar_oof):.4f}")
        
    out_path = "results/stage69/stage69_risk_model.npz"
    np.savez_compressed(
        out_path,
        pred_exp_loss_oof=pred_exp_loss_oof,
        pred_exp_loss_bm=pred_exp_loss_bm,
        pred_cvar_oof=pred_cvar_oof,
        pred_cvar_bm=pred_cvar_bm,
        expert_names=expert_names
    )
    print(f"  Saved risk model predictions to {out_path}")

if __name__ == "__main__":
    main()
