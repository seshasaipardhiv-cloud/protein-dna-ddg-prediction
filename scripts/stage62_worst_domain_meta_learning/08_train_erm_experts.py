"""
Stage 62 - Script 08: Train ERM Experts
Trains 8 independent Empirical Risk Minimization (ERM) residual experts
using 5-fold cross-validation on Stage 59 residuals e_59:
  Expert A: Chemistry-only
  Expert B: Structural-interface
  Expert C: Mutation-transformation
  Expert D: Interaction-change
  Expert E: Experimental-source-robust
  Expert F: Complex-background residual
  Expert G: Pairwise relational representation
  Expert H: Combined low-dimensional invariant representation
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 08: Train ERM Experts ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    
    folds = targets_df['fold'].values
    y_res = targets_df['e_59'].values
    
    expert_keys = ['XA', 'XB', 'XC', 'XD', 'XE', 'XF', 'XG', 'XH']
    expert_names = ['expA_chem', 'expB_struct', 'expC_mut', 'expD_interact', 
                    'expE_source', 'expF_backgrd', 'expG_relat', 'expH_lowdim']
                    
    oof_predictions = {name: np.zeros(len(targets_df)) for name in expert_names}
    
    for key, name in zip(expert_keys, expert_names):
        X = feats_dev[key]
        for f in sorted(np.unique(folds)):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            
            model = Ridge(alpha=20.0, random_state=42)
            model.fit(X_tr, y_res[tr_idx])
            oof_predictions[name][va_idx] = model.predict(X_va)
            
        corr = np.corrcoef(oof_predictions[name], y_res)[0, 1]
        rmse = np.sqrt(np.mean((oof_predictions[name] - y_res) ** 2))
        print(f"  {name} OOF correlation with e_59: {corr:.4f}, RMSE: {rmse:.4f}")
        
    out_df = pd.DataFrame({
        'mutation_id': targets_df['mutation_id'].values,
        'complex_id': targets_df['complex_id'].values,
        'fold': targets_df['fold'].values,
        'y_true': targets_df['y_true'].values,
        'y_stage59_dev': targets_df['y_stage59_dev'].values,
        'e_59': y_res
    })
    for name in expert_names:
        out_df[name] = oof_predictions[name]
        
    out_path = "results/stage62/stage62_oof_experts.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved ERM OOF expert predictions to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
