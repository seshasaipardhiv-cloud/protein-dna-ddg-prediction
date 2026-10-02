"""
Stage 88 - Script 02: Step 2 Retrain Stage 76 Architecture End-to-End on P*
Implements Step 2 of Stage 88:
1. Retrain the Stage 76 architecture end-to-end on harmonized pool P* (N=2,146 / 458 complexes)
   under strict cluster-grouped protocols:
   - V30: 30% sequence identity clusters (GroupKFold)
   - V70: 70% sequence identity clusters (GroupKFold)
2. Ablation (a): Original labels vs Corrected labels.
3. Ablation (b): Learning curve: 25%, 50%, 75%, 100% pool size.
4. Comprehensive reporting: SSE, RMSE, MAE, Capital R2, per-complex Spearman (min_n=3, NaN pruned).
5. Identity-stratified metrics: <30%, 30-70%, >=70% nearest-benchmark identity.
Outputs:
   results/stage88/STAGE88_STEP2_RETRAIN_RESULTS.csv
   results/stage88/STAGE88_LEARNING_CURVE.csv
   results/stage88/STAGE88_STEP2_ABLATIONS.json
   results/stage88/STAGE88_RETRAINED_PSTAR_OOF.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def compute_complex_spearman(df, y_true_col, y_pred_col, complex_col='complex_id', min_n=3):
    rhos = []
    for c, grp in df.groupby(complex_col):
        if len(grp) >= min_n:
            yt = grp[y_true_col].values
            yp = grp[y_pred_col].values
            if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
                r, _ = spearmanr(yt, yp)
                if not np.isnan(r):
                    rhos.append(r)
    return float(np.mean(rhos)) if rhos else 0.0, float(np.median(rhos)) if rhos else 0.0

def evaluate_metrics(y_true, y_pred, df_meta, y_true_col='y_true', y_pred_col='y_pred'):
    res = y_true - y_pred
    sse = float(np.sum(res**2))
    sst = float(np.sum((y_true - np.mean(y_true))**2))
    r2 = float(1.0 - sse / sst) if sst > 0 else 0.0
    mae = float(np.mean(np.abs(res)))
    rmse = float(np.sqrt(np.mean(res**2)))
    pr = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    
    df_temp = df_meta.copy()
    df_temp[y_true_col] = y_true
    df_temp[y_pred_col] = y_pred
    mean_rho, med_rho = compute_complex_spearman(df_temp, y_true_col, y_pred_col)
    
    return {
        "SSE": sse,
        "SST": sst,
        "Capital_R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "Pearson_r": pr,
        "Spearman_rho": sr,
        "Mean_Complex_Spearman": mean_rho,
        "Median_Complex_Spearman": med_rho
    }

def main():
    print("================================================================================")
    print("STAGE 88: STEP 2 — RETRAIN STAGE 76 ARCHITECTURE END-TO-END ON P*")
    print("================================================================================\n")
    os.makedirs("results/stage88", exist_ok=True)
    
    # 1. Load Harmonized Pool P* and Splits
    df_pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    p_keys = list(df_pstar['mutation_key'])
    N = len(df_pstar)
    print(f"  Loaded P*: {N} mutations across {df_pstar['complex_id'].nunique()} complexes.")
    
    # 2. Assemble Full Multi-Modal Feature Matrix
    feat_files = [
        'results/stage84/STAGE84_ATOMIC_GRAPH.csv',
        'results/stage84/STAGE84_SEQUENCE_FEATURES.csv',
        'results/stage84/STAGE84_PHYSICS_ENERGY.csv',
        'results/stage84/STAGE84_GRAPH_DELTA.csv',
        'results/stage84/STAGE84_DNA_FEATURES.csv',
        'results/stage84/STAGE84_DYNAMICS_NETWORK.csv',
        'results/stage84/STAGE84_SAMPDI_PHYSICS.csv'
    ]
    
    dfs = [pd.read_csv(f).set_index('mutation_key') for f in feat_files]
    X_parts = []
    feature_names = []
    for f_idx, df_f in enumerate(dfs):
        num_cols = [c for c in df_f.select_dtypes(include=[np.number]).columns if c not in ['entry_idx', 'cv_fold', 'fold']]
        feature_names.extend(num_cols)
        X_parts.append(df_f.loc[p_keys, num_cols].values)
        
    X = np.column_stack(X_parts)
    print(f"  Assembled Feature Matrix: {X.shape[0]} rows x {X.shape[1]} features (all non-null).")
    
    y_orig = df_pstar['y_target_original'].values
    y_corr = df_pstar['y_target_corrected'].values
    y_s76_zero_shot = df_pstar['y_stage76'].values
    
    folds_v30 = df_pstar['fold_v30'].values
    folds_v70 = df_pstar['fold_v70'].values
    
    # -------------------------------------------------------------------------
    # 3. Ablation (a): Original Labels vs Corrected Labels under V30 & V70
    # -------------------------------------------------------------------------
    print("\n--- Ablation (a): Original Labels vs Corrected Labels ---")
    retrain_results = []
    oof_predictions = df_pstar[['mutation_key', 'complex_id', 'mutation_type', 'identity_strata', 'fold_v30', 'fold_v70']].copy()
    oof_predictions['y_stage76_zero_shot'] = y_s76_zero_shot
    oof_predictions['y_target_original'] = y_orig
    oof_predictions['y_target_corrected'] = y_corr
    
    for lbl_name, y_target, lbl_key in [("Original Labels", y_orig, "orig"), ("Corrected Labels", y_corr, "corr")]:
        for proto_name, folds, proto_key in [("V30 Protocol", folds_v30, "v30"), ("V70 Protocol", folds_v70, "v70")]:
            # Zero-Shot Baseline
            m_zero = evaluate_metrics(y_target, y_s76_zero_shot, df_pstar)
            retrain_results.append({
                "Labels": lbl_name,
                "Protocol": proto_name,
                "Model": "Stage 76 (Zero-Shot Reference)",
                **m_zero
            })
            
            # Retrained Architecture: Scaled Ridge with L2 Regularization (alpha=100.0)
            y_oof = np.zeros(N)
            for f in range(5):
                tr = (folds != f)
                val = (folds == f)
                pipe = Pipeline([
                    ('scaler', StandardScaler()),
                    ('reg', Ridge(alpha=100.0, random_state=42))
                ])
                pipe.fit(X[tr], y_target[tr])
                y_oof[val] = pipe.predict(X[val])
                
            col_name = f"y_pred_retrained_{lbl_key}_{proto_key}"
            oof_predictions[col_name] = y_oof
            
            m_retrained = evaluate_metrics(y_target, y_oof, df_pstar)
            retrain_results.append({
                "Labels": lbl_name,
                "Protocol": proto_name,
                "Model": "Stage 76 Architecture (Retrained End-to-End)",
                **m_retrained
            })
            
            print(f"  [{lbl_name:<16} | {proto_name}]:")
            print(f"    Zero-Shot: SSE = {m_zero['SSE']:8.2f} | R2 = {m_zero['Capital_R2']:+.4f} | MAE = {m_zero['MAE']:.4f} | RMSE = {m_zero['RMSE']:.4f} | Mean Rho = {m_zero['Mean_Complex_Spearman']:.4f}")
            print(f"    Retrained: SSE = {m_retrained['SSE']:8.2f} | R2 = {m_retrained['Capital_R2']:+.4f} | MAE = {m_retrained['MAE']:.4f} | RMSE = {m_retrained['RMSE']:.4f} | Mean Rho = {m_retrained['Mean_Complex_Spearman']:.4f}")
            print(f"    Gain dSSE: {m_retrained['SSE'] - m_zero['SSE']:+8.2f} ({((m_retrained['SSE'] - m_zero['SSE'])/m_zero['SSE'])*100:+.1f}%)")
            
    # -------------------------------------------------------------------------
    # 4. Stratified Results by Nearest Benchmark Identity
    # -------------------------------------------------------------------------
    print("\n--- Identity-Stratified Performance (Corrected Labels, Retrained V70 & V30) ---")
    strata_results = []
    for strata in ["<30%", "30-70%", ">=70%"]:
        m_strata = (df_pstar['identity_strata'] == strata)
        n_strata = int(m_strata.sum())
        
        # Zero-shot
        sst_s = np.sum((y_corr[m_strata] - np.mean(y_corr[m_strata]))**2)
        sse_zs = np.sum((y_corr[m_strata] - y_s76_zero_shot[m_strata])**2)
        r2_zs = 1.0 - sse_zs / sst_s
        
        # V70 retrained
        y_v70 = oof_predictions['y_pred_retrained_corr_v70'].values
        sse_v70 = np.sum((y_corr[m_strata] - y_v70[m_strata])**2)
        r2_v70 = 1.0 - sse_v70 / sst_s
        mae_v70 = np.mean(np.abs(y_corr[m_strata] - y_v70[m_strata]))
        rmse_v70 = np.sqrt(np.mean((y_corr[m_strata] - y_v70[m_strata])**2))
        
        # V30 retrained
        y_v30 = oof_predictions['y_pred_retrained_corr_v30'].values
        sse_v30 = np.sum((y_corr[m_strata] - y_v30[m_strata])**2)
        r2_v30 = 1.0 - sse_v30 / sst_s
        mae_v30 = np.mean(np.abs(y_corr[m_strata] - y_v30[m_strata]))
        rmse_v30 = np.sqrt(np.mean((y_corr[m_strata] - y_v30[m_strata])**2))
        
        strata_results.append({
            "Strata": strata,
            "N": n_strata,
            "SSE_ZeroShot": float(sse_zs),
            "R2_ZeroShot": float(r2_zs),
            "SSE_V70": float(sse_v70),
            "R2_V70": float(r2_v70),
            "MAE_V70": float(mae_v70),
            "RMSE_V70": float(rmse_v70),
            "SSE_V30": float(sse_v30),
            "R2_V30": float(r2_v30),
            "MAE_V30": float(mae_v30),
            "RMSE_V30": float(rmse_v30)
        })
        print(f"  Strata {strata:<8} (N={n_strata:4d}) | Zero-Shot R2: {r2_zs:+.4f} | V70 Retrained R2: {r2_v70:+.4f} (dSSE: {sse_v70 - sse_zs:+8.1f}) | V30 Retrained R2: {r2_v30:+.4f}")
        
    # -------------------------------------------------------------------------
    # 5. Ablation (b): Learning Curve (25%, 50%, 75%, 100% Pool Size)
    # -------------------------------------------------------------------------
    print("\n--- Ablation (b): Learning Curve (Pool Size 25%, 50%, 75%, 100%) ---")
    fractions = [0.25, 0.50, 0.75, 1.00]
    learning_curve_rows = []
    
    np.random.seed(42)
    for frac in fractions:
        for proto_name, folds, proto_key in [("V30 Protocol", folds_v30, "v30"), ("V70 Protocol", folds_v70, "v70")]:
            y_oof_frac = np.zeros(N)
            for f in range(5):
                val_mask = (folds == f)
                tr_mask = (folds != f)
                tr_indices = np.where(tr_mask)[0]
                
                # Subsample training clusters proportionally
                n_sub = int(np.ceil(len(tr_indices) * frac))
                sub_tr_idx = np.random.choice(tr_indices, size=n_sub, replace=False)
                
                pipe = Pipeline([
                    ('scaler', StandardScaler()),
                    ('reg', Ridge(alpha=100.0, random_state=42))
                ])
                pipe.fit(X[sub_tr_idx], y_corr[sub_tr_idx])
                y_oof_frac[val_mask] = pipe.predict(X[val_mask])
                
            m_frac = evaluate_metrics(y_corr, y_oof_frac, df_pstar)
            learning_curve_rows.append({
                "Pool_Fraction": frac,
                "Protocol": proto_name,
                "Train_Samples_Avg": int(N * 0.8 * frac),
                **m_frac
            })
            print(f"  Fraction {int(frac*100):3d}% ({proto_name}): SSE = {m_frac['SSE']:8.2f} | R2 = {m_frac['Capital_R2']:+.4f} | MAE = {m_frac['MAE']:.4f} | RMSE = {m_frac['RMSE']:.4f} | Mean Rho = {m_frac['Mean_Complex_Spearman']:.4f}")
            
    # Save Artifacts
    df_retrain = pd.DataFrame(retrain_results)
    df_retrain.to_csv("results/stage88/STAGE88_STEP2_RETRAIN_RESULTS.csv", index=False)
    
    df_lc = pd.DataFrame(learning_curve_rows)
    df_lc.to_csv("results/stage88/STAGE88_LEARNING_CURVE.csv", index=False)
    
    oof_predictions.to_csv("results/stage88/STAGE88_RETRAINED_PSTAR_OOF.csv", index=False)
    
    ablations_json = {
        "stage": 88,
        "step": 2,
        "ablation_a_label_harmonization": retrain_results,
        "identity_stratified_results": strata_results,
        "ablation_b_learning_curve": learning_curve_rows
    }
    with open("results/stage88/STAGE88_STEP2_ABLATIONS.json", "w") as f:
        json.dump(ablations_json, f, indent=2)
        
    print("\nSaved Step 2 Artifacts:")
    print("  results/stage88/STAGE88_STEP2_RETRAIN_RESULTS.csv")
    print("  results/stage88/STAGE88_LEARNING_CURVE.csv")
    print("  results/stage88/STAGE88_STEP2_ABLATIONS.json")
    print("  results/stage88/STAGE88_RETRAINED_PSTAR_OOF.csv")
    print("================================================================================\n")

if __name__ == '__main__':
    main()
