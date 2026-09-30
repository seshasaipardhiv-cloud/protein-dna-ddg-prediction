"""
Stage 44: Run original official PDA-MutPred model pipeline directly on recovered train_new.csv.
Generates:
  - results/stage44/original_predictions.csv
  - results/stage44/original_metrics.json
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

def run_original():
    dataset_path = 'data/stage44_official/train_new.csv'
    dataframex = pd.read_csv(dataset_path, low_memory=False)
    
    # Clean column names as done in pdpredict_new_github.py:1095
    dataframex.columns = dataframex.columns.str.replace("ddg_y", "ddg")
    dataframex = dataframex.loc[(dataframex["ddg"] >= -7) & (dataframex["ddg"] <= 7)].copy()
    
    # ── DOUBLE-STRANDED BRANCH (pdpredict_new_github.py:1097-1120) ──────
    df_ds = dataframex.loc[dataframex['strand_y'] == 'Double'].copy().reset_index(drop=True)
    combo_ds = [
        '37.2', '41', 'CN_mut_1', 'NP_wild_1_diff', 'ON',
        'SC_wild_diff', 'StabilityGroup2_mut', 'aa:aa_x', 'diff_donor', 'helix dipole'
    ]
    X_ds = df_ds[list(combo_ds)].values
    y_ds = df_ds.iloc[:, 29].values  # target ddg
    
    model_ds = make_pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf'))
    model_ds.fit(X_ds, y_ds)
    pred_ds = model_ds.predict(X_ds)
    
    mae_ds = mean_absolute_error(y_ds, pred_ds)
    rmse_ds = float(np.sqrt(mean_squared_error(y_ds, pred_ds)))
    r2_ds = r2_score(y_ds, pred_ds)
    r_ds, pval_ds = pearsonr(y_ds, pred_ds)
    
    # ── SINGLE-STRANDED BRANCH (pdpredict_new_github.py:658-681) ──────
    df_ss = dataframex.loc[dataframex['strand_y'] == 'Single'].copy().reset_index(drop=True)
    combo_ss = ['CN_wild_1_diff', 'Electrostatics_mut', 'SC_mut_1', 'SN_mutant', 'Van der Waals_diff', 'close']
    X_ss = df_ss[list(combo_ss)].values
    y_ss = df_ss.iloc[:, 29].values
    
    model_ss = make_pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf'))
    model_ss.fit(X_ss, y_ss)
    pred_ss = model_ss.predict(X_ss)
    
    mae_ss = mean_absolute_error(y_ss, pred_ss)
    rmse_ss = float(np.sqrt(mean_squared_error(y_ss, pred_ss)))
    r2_ss = r2_score(y_ss, pred_ss)
    r_ss, pval_ss = pearsonr(y_ss, pred_ss)
    
    # ── COMBINED METRICS ──────
    y_all = np.concatenate([y_ds, y_ss])
    pred_all = np.concatenate([pred_ds, pred_ss])
    mae_all = mean_absolute_error(y_all, pred_all)
    rmse_all = float(np.sqrt(mean_squared_error(y_all, pred_all)))
    r2_all = r2_score(y_all, pred_all)
    r_all, pval_all = pearsonr(y_all, pred_all)
    
    # Save predictions
    df_ds_out = pd.DataFrame({
        'pdb': df_ds['pdb_selected_new'] if 'pdb_selected_new' in df_ds.columns else df_ds['pdb_y'],
        'strand': 'Double',
        'y_true': y_ds,
        'y_pred_original': pred_ds
    })
    df_ss_out = pd.DataFrame({
        'pdb': df_ss['pdb_selected_new'] if 'pdb_selected_new' in df_ss.columns else df_ss['pdb_y'],
        'strand': 'Single',
        'y_true': y_ss,
        'y_pred_original': pred_ss
    })
    all_preds = pd.concat([df_ds_out, df_ss_out], ignore_index=True)
    
    os.makedirs('results/stage44', exist_ok=True)
    all_preds.to_csv('results/stage44/original_predictions.csv', index=False)
    print("Saved results/stage44/original_predictions.csv")
    
    metrics = {
        'double_stranded': {
            'N': len(y_ds),
            'pearson_r': round(float(r_ds), 4),
            'p_value': float(pval_ds),
            'mae': round(float(mae_ds), 4),
            'rmse': round(float(rmse_ds), 4),
            'r2': round(float(r2_ds), 4)
        },
        'single_stranded': {
            'N': len(y_ss),
            'pearson_r': round(float(r_ss), 4),
            'p_value': float(pval_ss),
            'mae': round(float(mae_ss), 4),
            'rmse': round(float(rmse_ss), 4),
            'r2': round(float(r2_ss), 4)
        },
        'combined': {
            'N': len(y_all),
            'pearson_r': round(float(r_all), 4),
            'p_value': float(pval_all),
            'mae': round(float(mae_all), 4),
            'rmse': round(float(rmse_all), 4),
            'r2': round(float(r2_all), 4)
        }
    }
    
    with open('results/stage44/original_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print("Saved results/stage44/original_metrics.json:")
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    run_original()
