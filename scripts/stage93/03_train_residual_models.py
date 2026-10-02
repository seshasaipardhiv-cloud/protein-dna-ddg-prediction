"""
Stage 93 — Step 3: Train Residual Models (Models A, B, C)
=========================================================
Trains baseline residual models to predict e = y_true - y_stage76 under strict 5-Fold GroupKFold
grouped by complex_id:
  - Model A: Ridge Residual Model
  - Model B: ElasticNet Residual Model
  - Model C: Conservative HistGradientBoostingRegressor

Outputs:
  results/stage93/STAGE93_MODEL_COMPARISON.csv
  results/stage93/STAGE93_OOF_PREDICTIONS.csv (initial models)
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def evaluate_predictions(y_true, y_pred, baseline_sse=1281.9364, sst=1490.0064):
    res = y_true - y_pred
    sse = float(np.sum(res**2))
    r2 = float(1.0 - sse / sst)
    rmse = float(np.sqrt(np.mean(res**2)))
    mae = float(np.mean(np.abs(res)))
    pr, _ = pearsonr(y_true, y_pred)
    sr, _ = spearmanr(y_true, y_pred)
    dsse = float(sse - baseline_sse)
    dr2 = float(r2 - (1.0 - baseline_sse / sst))
    return {
        'SSE': sse,
        'R2': r2,
        'RMSE': rmse,
        'MAE': mae,
        'Pearson_r': pr,
        'Spearman_rho': sr,
        'Delta_SSE': dsse,
        'Delta_R2': dr2
    }

def main():
    print("=" * 80)
    print("STAGE 93: STEP 3 — TRAIN RESIDUAL MODELS (MODELS A, B, C)")
    print("=" * 80)
    os.makedirs("results/stage93", exist_ok=True)
    
    df = pd.read_parquet("results/stage93/STAGE93_MECHANISM_TABLE.parquet")
    N = len(df)
    assert N == 1180, f"Expected 1180, got {N}"
    
    y_true = df['y_true'].values
    y_s76 = df['y_stage76'].values
    y_res = df['residual_s76'].values
    complexes = df['complex_id'].values
    
    sst = float(np.sum((y_true - np.mean(y_true))**2))
    base_sse = float(np.sum(y_res**2))
    
    # Feature columns: all continuous physical and mechanism descriptors
    exclude_cols = [
        'mutation_identifier', 'canon_key', 'complex_id', 'pdb_id', 'chain_id',
        'position', 'wild_type', 'mutant', 'y_true', 'y_stage76', 'residual_s76'
    ]
    # Filter numeric features
    feature_cols = [c for c in df.columns if c not in exclude_cols and np.issubdtype(df[c].dtype, np.number)]
    print(f"Selected {len(feature_cols)} continuous mechanism & structural features.")
    
    X_raw = df[feature_cols].fillna(0.0).values
    
    gkf = GroupKFold(n_splits=5)
    
    # Model definitions
    models = {
        'Model_A_Ridge': Ridge(alpha=100.0, random_state=42),
        'Model_B_ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        'Model_C_HGB': HistGradientBoostingRegressor(max_depth=2, learning_rate=0.01, min_samples_leaf=40, l2_regularization=10.0, random_state=42)
    }
    
    oof_predictions = {
        'mutation_identifier': df['mutation_identifier'].values,
        'complex_id': complexes,
        'y_true': y_true,
        'y_stage76': y_s76,
        'residual_s76': y_res
    }
    
    comparison_records = []
    
    # Baseline entry
    base_eval = evaluate_predictions(y_true, y_s76, base_sse, sst)
    comparison_records.append({
        'Model': 'Stage 76 Baseline',
        'Architecture': 'Counterfactual Mechanism Graph (Frozen)',
        'SSE': base_eval['SSE'],
        'R2': base_eval['R2'],
        'RMSE': base_eval['RMSE'],
        'MAE': base_eval['MAE'],
        'Pearson_r': base_eval['Pearson_r'],
        'Delta_SSE': 0.0,
        'Delta_R2': 0.0
    })
    
    for mname, model in models.items():
        print(f"\nEvaluating {mname} under 5-Fold GroupKFold by complex_id...")
        e_hat_oof = np.zeros(N)
        fold_metrics = []
        
        for fold, (tr, va) in enumerate(gkf.split(X_raw, y_res, complexes)):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_raw[tr])
            X_va = scaler.transform(X_raw[va])
            
            # Fit model on training fold
            model.fit(X_tr, y_res[tr])
            
            # Predict residual on validation fold
            pred_res_va = model.predict(X_va)
            
            # Conservative shrink/cap
            pred_res_va = np.clip(pred_res_va, -1.5, 1.5)
            e_hat_oof[va] = pred_res_va
            
            # Fold metrics
            fold_y_true = y_true[va]
            fold_y_pred = y_s76[va] + pred_res_va
            fold_sse = float(np.sum((fold_y_true - fold_y_pred)**2))
            fold_s76_sse = float(np.sum((fold_y_true - y_s76[va])**2))
            fold_metrics.append((fold_sse, fold_sse - fold_s76_sse))
            print(f"  Fold {fold}: Val SSE = {fold_sse:7.2f} (Delta: {fold_sse - fold_s76_sse:+.2f})")
            
        y_cand = y_s76 + e_hat_oof
        m_eval = evaluate_predictions(y_true, y_cand, base_sse, sst)
        oof_predictions[mname] = y_cand
        oof_predictions[f"{mname}_e_hat"] = e_hat_oof
        
        comparison_records.append({
            'Model': mname,
            'Architecture': model.__class__.__name__,
            'SSE': m_eval['SSE'],
            'R2': m_eval['R2'],
            'RMSE': m_eval['RMSE'],
            'MAE': m_eval['MAE'],
            'Pearson_r': m_eval['Pearson_r'],
            'Delta_SSE': m_eval['Delta_SSE'],
            'Delta_R2': m_eval['Delta_R2']
        })
        
        print(f"  --> {mname} Pooled OOF: SSE={m_eval['SSE']:.4f} | R²={m_eval['R2']:+.6f} | Delta SSE={m_eval['Delta_SSE']:+.4f} | Delta R²={m_eval['Delta_R2']:+.6f}")
        
    df_comp = pd.DataFrame(comparison_records)
    out_csv = "results/stage93/STAGE93_MODEL_COMPARISON.csv"
    df_comp.to_csv(out_csv, index=False)
    
    df_oof_out = pd.DataFrame(oof_predictions)
    df_oof_out.to_csv("results/stage93/STAGE93_OOF_PREDICTIONS.csv", index=False)
    
    print("\n" + "=" * 80)
    print("STAGE 93 MODEL COMPARISON TABLE:")
    print("=" * 80)
    print(df_comp.to_string(index=False))
    print(f"\nSaved model comparison: {out_csv}")
    print(f"Saved OOF predictions: results/stage93/STAGE93_OOF_PREDICTIONS.csv")
    print("=" * 80)

if __name__ == '__main__':
    main()
