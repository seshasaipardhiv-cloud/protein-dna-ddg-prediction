import os
import numpy as np
import pandas as pd
from scipy import stats

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) < 3:
        return {'Pearson_r': np.nan, 'Spearman_rho': np.nan, 'MAE': np.nan, 'RMSE': np.nan, 'R2': np.nan}
    r, _ = stats.pearsonr(yt, yp)
    rho, _ = stats.spearmanr(yt, yp)
    mae = np.mean(np.abs(yt - yp))
    rmse = np.sqrt(np.mean((yt - yp)**2))
    sse = np.sum((yt - yp)**2)
    sst = np.sum((yt - np.mean(yt))**2)
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    return {'Pearson_r': round(r, 4), 'Spearman_rho': round(rho, 4), 'MAE': round(mae, 4), 'RMSE': round(rmse, 4), 'R2': round(r2, 4)}

def run():
    oof_gkf = pd.read_csv("results/final_benchmark/master_oof_predictions_groupkfold.csv")
    oof_10f = pd.read_csv("results/final_benchmark/master_oof_predictions_10fold.csv")
    feats = pd.read_csv("data/processed/pda_mutpred_feature_matrix.csv")

    merged_gkf = oof_gkf.merge(feats[['Entry_ID', 'DNA_IsDoubleStranded', 'Structure_State']], on='Entry_ID')
    merged_10f = oof_10f.merge(feats[['Entry_ID', 'DNA_IsDoubleStranded', 'Structure_State']], on='Entry_ID')

    models_to_eval = [
        ('GroupKFold', merged_gkf, 'Pred_ESM_Relaxed_Model_4', 'Model 4 (ESM + Relaxed Graph)'),
        ('GroupKFold', merged_gkf, 'Pred_Full_Multimodal', 'Model 8 (Full Multimodal)'),
        ('10-Fold CV', merged_10f, 'Pred_ESM_Relaxed_Model_4', 'Model 4 (ESM + Relaxed Graph)'),
        ('10-Fold CV', merged_10f, 'Pred_Stacking_Ensemble', 'Model 10 (Stacking Ensemble)'),
    ]

    subgroup_rows = []
    for proto_name, df, col, model_label in models_to_eval:
        subgroups = {
            'All Mutations': df,
            'dsDNA Complexes': df[df['DNA_IsDoubleStranded'] == 1],
            'ssDNA Complexes': df[df['DNA_IsDoubleStranded'] == 0],
            'Forward Crystal Mutations': df[df['Structure_State'] == 'WT_CRYSTAL'],
            'Reverse Alanine Pairs': df[df['Structure_State'] == 'WT_CRYSTAL_REVERSE_PAIR']
        }
        for s_name, s_df in subgroups.items():
            if len(s_df) == 0:
                continue
            m = compute_metrics(s_df['Experimental_DeltaDeltaG'].values, s_df[col].values)
            subgroup_rows.append({
                'Subgroup': s_name,
                'Protocol': proto_name,
                'Model': model_label,
                'N': len(s_df),
                'Pearson_r': m['Pearson_r'],
                'Spearman_rho': m['Spearman_rho'],
                'MAE': m['MAE'],
                'RMSE': m['RMSE'],
                'R2': m['R2']
            })

    df_sub = pd.DataFrame(subgroup_rows)
    df_sub.to_csv("results/final_benchmark/subgroup_analysis.csv", index=False)
    print("Updated results/final_benchmark/subgroup_analysis.csv")

    # Calibration Analysis
    calib_rows = []
    for proto_name, df, col, model_label in models_to_eval:
        yt = df['Experimental_DeltaDeltaG'].values
        yp = df[col].values
        slope, intercept, r_val, p_val, std_err = stats.linregress(yt, yp)
        # Expected ideal: slope=1.0, intercept=0.0
        calib_rows.append({
            'Protocol': proto_name,
            'Model': model_label,
            'Slope': round(slope, 4),
            'Intercept': round(intercept, 4),
            'Mean_Residual_Bias': round(np.mean(yp - yt), 4),
            'SD_Residual': round(np.std(yp - yt), 4),
            'R2': round(1.0 - np.sum((yt-yp)**2)/np.sum((yt-np.mean(yt))**2), 4)
        })
    df_calib = pd.DataFrame(calib_rows)
    df_calib.to_csv("results/final_benchmark/calibration_comparison.csv", index=False)
    print("Updated results/final_benchmark/calibration_comparison.csv")

    # Worst 10 and Best 10 Errors on GroupKFold Model 4
    df_err = merged_gkf.copy()
    df_err['Abs_Error'] = np.abs(df_err['Experimental_DeltaDeltaG'] - df_err['Pred_ESM_Relaxed_Model_4'])
    worst_10 = df_err.sort_values(by='Abs_Error', ascending=False).head(10)
    best_10 = df_err.sort_values(by='Abs_Error', ascending=True).head(10)

    worst_10[['Entry_ID', 'PDB', 'Experimental_DeltaDeltaG', 'Pred_ESM_Relaxed_Model_4', 'Abs_Error']].to_csv(
        "results/final_benchmark/worst_10_errors.csv", index=False
    )
    best_10[['Entry_ID', 'PDB', 'Experimental_DeltaDeltaG', 'Pred_ESM_Relaxed_Model_4', 'Abs_Error']].to_csv(
        "results/final_benchmark/best_10_predictions.csv", index=False
    )
    print("Updated worst_10_errors.csv and best_10_predictions.csv")

if __name__ == '__main__':
    run()
