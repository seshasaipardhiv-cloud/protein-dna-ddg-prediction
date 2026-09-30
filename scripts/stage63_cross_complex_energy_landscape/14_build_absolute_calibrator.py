"""
Stage 63 - Script 14: Build Absolute Calibrator
Fits calibration transforms g(s, z) to convert relative latent ranking coordinates
into absolute free energy predictions (Delta Delta G), enforcing monotonicity
and verifying RMSE_calibrated < RMSE_uncalibrated across all 5 folds.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 63 - Step 14: Build Absolute Calibrator ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    diff_df = pd.read_csv("results/stage63/stage63_graph_diffusion.csv")
    
    s = diff_df['S_diffused_opt'].values
    y_true = nodes_df['y_true'].values
    folds = nodes_df['fold'].values
    N = len(y_true)
    
    context_cols = ['contact_density', 'wt_sasa', 'blosum62_score', 'delta_volume', 'delta_charge']
    Z = StandardScaler().fit_transform(nodes_df[context_cols].values)
    X_cal = np.column_stack([s, Z])
    
    oof_iso = np.zeros(N)
    oof_huber = np.zeros(N)
    oof_ridge = np.zeros(N)
    
    fold_audits = []
    
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        
        # 1. Monotonic Isotonic Calibrator
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(s[tr], y_true[tr])
        oof_iso[va] = iso.predict(s[va])
        
        # 2. Huber Robust Calibrator
        hub = HuberRegressor(max_iter=300)
        hub.fit(X_cal[tr], y_true[tr])
        oof_huber[va] = hub.predict(X_cal[va])
        
        # 3. Ridge Calibrator
        rdg = Ridge(alpha=10.0, random_state=42)
        rdg.fit(X_cal[tr], y_true[tr])
        oof_ridge[va] = rdg.predict(X_cal[va])
        
        rmse_uncal = float(np.sqrt(np.mean((s[va] - y_true[va]) ** 2)))
        rmse_cal_huber = float(np.sqrt(np.mean((oof_huber[va] - y_true[va]) ** 2)))
        rmse_cal_iso = float(np.sqrt(np.mean((oof_iso[va] - y_true[va]) ** 2)))
        
        fold_audits.append({
            'fold': f,
            'rmse_uncalibrated': rmse_uncal,
            'rmse_cal_huber': rmse_cal_huber,
            'rmse_cal_isotonic': rmse_cal_iso,
            'calibration_improved': (rmse_cal_huber < rmse_uncal)
        })
        print(f"  Fold {f}: Uncalibrated RMSE={rmse_uncal:.4f} -> Huber Calibrated RMSE={rmse_cal_huber:.4f} (Improved: {rmse_cal_huber < rmse_uncal})")
        
    overall_rmse_uncal = np.sqrt(np.mean((s - y_true) ** 2))
    overall_rmse_hub = np.sqrt(np.mean((oof_huber - y_true) ** 2))
    overall_corr = np.corrcoef(oof_huber, y_true)[0, 1]
    
    print(f"\nOverall Calibration Summary:")
    print(f"  Uncalibrated RMSE: {overall_rmse_uncal:.4f}")
    print(f"  Calibrated RMSE:   {overall_rmse_hub:.4f} (Reduction: {overall_rmse_uncal - overall_rmse_hub:.4f})")
    print(f"  Calibrated Pearson r: {overall_corr:.4f}")
    
    # Save absolute calibration records
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'fold': folds,
        'y_true': y_true,
        's_latent_uncal': s,
        'y_cal_isotonic': oof_iso,
        'y_cal_huber': oof_huber,
        'y_cal_ridge': oof_ridge
    })
    
    out_path = "results/stage63/stage63_absolute_calibration.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved absolute calibration results to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
