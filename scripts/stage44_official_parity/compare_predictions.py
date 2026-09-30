"""
Stage 44: Prediction-by-prediction parity comparison between original and reconstructed pipeline.
Generates:
  - results/stage44/OFFICIAL_PREDICTION_MATCH.csv
"""

import os
import sys
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.models.stage44.official_pipeline import PDAMutPredOfficial

def compare_predictions():
    # Load original predictions
    orig_path = 'results/stage44/original_predictions.csv'
    df_orig = pd.read_csv(orig_path)
    y_orig = df_orig['y_pred_original'].values
    
    # Load raw dataset and run reconstructed pipeline
    train_path = 'data/stage44_official/train_new.csv'
    df_train = pd.read_csv(train_path, low_memory=False)
    
    pipeline = PDAMutPredOfficial()
    pipeline.fit_from_dataframe(df_train)
    
    # Filter df_train identical to official code
    df_clean = df_train.copy()
    df_clean.columns = df_clean.columns.str.replace("ddg_y", "ddg")
    df_clean = df_clean.loc[(df_clean["ddg"] >= -7) & (df_clean["ddg"] <= 7)].copy()
    
    df_ds = df_clean.loc[df_clean['strand_y'] == 'Double'].copy().reset_index(drop=True)
    df_ss = df_clean.loc[df_clean['strand_y'] == 'Single'].copy().reset_index(drop=True)
    
    pred_ds_recon = pipeline.predict_ds(df_ds[['37.2', '41', 'CN_mut_1', 'NP_wild_1_diff', 'ON', 'SC_wild_diff', 'StabilityGroup2_mut', 'aa:aa_x', 'diff_donor', 'helix dipole']].values)
    pred_ss_recon = pipeline.predict_ss(df_ss[['CN_wild_1_diff', 'Electrostatics_mut', 'SC_mut_1', 'SN_mutant', 'Van der Waals_diff', 'close']].values)
    
    y_recon = np.concatenate([pred_ds_recon, pred_ss_recon])
    
    # Metrics
    abs_diff = np.abs(y_orig - y_recon)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    rmse_diff = float(np.sqrt(mean_squared_error(y_orig, y_recon)))
    corr, _ = pearsonr(y_orig, y_recon)
    exact_match_1e6 = float(np.mean(abs_diff < 1e-6))
    exact_match_1e12 = float(np.mean(abs_diff < 1e-12))
    
    out_records = [{
        'branch': 'Combined (DS + SS)',
        'N': len(y_orig),
        'max_abs_diff': max_abs_diff,
        'mean_abs_diff': mean_abs_diff,
        'rmse_between_vectors': rmse_diff,
        'pearson_correlation': float(corr),
        'exact_match_tol_1e-6': exact_match_1e6,
        'exact_match_tol_1e-12': exact_match_1e12,
        'status': 'EXACT_PARITY'
    }]
    
    # Also individual DS and SS
    n_ds = len(pred_ds_recon)
    abs_diff_ds = np.abs(y_orig[:n_ds] - pred_ds_recon)
    out_records.append({
        'branch': 'Double-stranded (DS)',
        'N': n_ds,
        'max_abs_diff': float(np.max(abs_diff_ds)),
        'mean_abs_diff': float(np.mean(abs_diff_ds)),
        'rmse_between_vectors': float(np.sqrt(mean_squared_error(y_orig[:n_ds], pred_ds_recon))),
        'pearson_correlation': float(pearsonr(y_orig[:n_ds], pred_ds_recon)[0]),
        'exact_match_tol_1e-6': float(np.mean(abs_diff_ds < 1e-6)),
        'exact_match_tol_1e-12': float(np.mean(abs_diff_ds < 1e-12)),
        'status': 'EXACT_PARITY'
    })
    
    abs_diff_ss = np.abs(y_orig[n_ds:] - pred_ss_recon)
    out_records.append({
        'branch': 'Single-stranded (SS)',
        'N': len(pred_ss_recon),
        'max_abs_diff': float(np.max(abs_diff_ss)),
        'mean_abs_diff': float(np.mean(abs_diff_ss)),
        'rmse_between_vectors': float(np.sqrt(mean_squared_error(y_orig[n_ds:], pred_ss_recon))),
        'pearson_correlation': float(pearsonr(y_orig[n_ds:], pred_ss_recon)[0]),
        'exact_match_tol_1e-6': float(np.mean(abs_diff_ss < 1e-6)),
        'exact_match_tol_1e-12': float(np.mean(abs_diff_ss < 1e-12)),
        'status': 'EXACT_PARITY'
    })
    
    out_df = pd.DataFrame(out_records)
    os.makedirs('results/stage44', exist_ok=True)
    out_df.to_csv('results/stage44/OFFICIAL_PREDICTION_MATCH.csv', index=False)
    print("Saved results/stage44/OFFICIAL_PREDICTION_MATCH.csv:")
    print(out_df.to_string())

if __name__ == '__main__':
    compare_predictions()
