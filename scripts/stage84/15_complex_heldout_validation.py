"""
Stage 84 - Script 15: Cross-Complex Model Family Validation & OOF Prediction Generation
Evaluates the 7 literature-native model families specified in Section 11:
- Model A: Gradient Boosting (XGBoost / GBR) with physical features
- Model B: ExtraTrees / Random Forest
- Model C: Regularized Linear Physical Model (RidgeCV)
- Model D: Graph Model (mCSM + DeepPNI Relational Graph)
- Model E: Graph + Sequence Representation
- Model F: Class-Specific PDA-MutPred Models (separate regressors per biophysical mechanism)
- Model G: Physics + Graph + Sequence + Class (Full Literature Synthesis)
Strict GroupKFold grouped by complex_id. All scaling, training, and class-specific fitting strictly inside training folds.
Outputs:
  results/stage84/STAGE84_COMPLEX_HELDOUT.csv
  results/stage84/STAGE84_OOF_PREDICTIONS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 84 - Step 15: Cross-Complex Model Family Validation ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Master Tables
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    y_true_dev = df_dev['y_target'].values
    groups_dev = df_dev['complex_id'].values
    sst_dev = float(np.sum((y_true_dev - np.mean(y_true_dev))**2))
    
    # 2. Assemble Master Feature Matrices
    df_struct = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE.csv")
    df_graph = pd.read_csv("results/stage84/STAGE84_ATOMIC_GRAPH.csv")
    df_gdelta = pd.read_csv("results/stage84/STAGE84_GRAPH_DELTA.csv")
    df_phys = pd.read_csv("results/stage84/STAGE84_PHYSICS_ENERGY.csv")
    df_dyn = pd.read_csv("results/stage84/STAGE84_DYNAMICS_NETWORK.csv")
    df_seq = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    df_pda = pd.read_csv("results/stage84/STAGE84_CLASS_ASSIGNMENTS.csv")
    df_dp = pd.read_csv("results/stage84/STAGE84_DEEPPNI_GRAPH.csv")
    
    dev_mask = (df_struct['split'] == 'dev').values
    bench_mask = (df_struct['split'] == 'benchmark').values
    
    # Feature subsets
    feats_struct = [c for c in df_struct.columns if c.startswith('struct_')]
    feats_graph = [c for c in df_graph.columns if c.startswith('mcsm_')] + [c for c in df_gdelta.columns if c.startswith('graph_')]
    feats_phys = [c for c in df_phys.columns if c.startswith('dE_')]
    feats_dyn = [c for c in df_dyn.columns if c.startswith('dyn_') or c.startswith('net_')]
    feats_seq = [c for c in df_seq.columns if c.startswith('seq_')]
    feats_pda = [c for c in df_pda.columns if c.startswith('is_')]
    feats_dp = [c for c in df_dp.columns if c.startswith('deeppni_')]
    
    # Concatenate all feature tables into single dataframe
    df_all_feats = pd.concat([
        df_struct[feats_struct],
        df_graph[[c for c in df_graph.columns if c.startswith('mcsm_')]],
        df_gdelta[[c for c in df_gdelta.columns if c.startswith('graph_')]],
        df_phys[feats_phys],
        df_dyn[feats_dyn],
        df_seq[feats_seq],
        df_pda[feats_pda],
        df_dp[feats_dp]
    ], axis=1)
    
    all_feature_cols = df_all_feats.columns.tolist()
    print(f"  Assembled total feature space: {len(all_feature_cols)} literature features across {len(df_all_feats)} mutations.")
    
    X_dev_all = df_all_feats[dev_mask].values
    X_bench_all = df_all_feats[bench_mask].values
    
    # Specific feature slices for model families
    cols_phys = feats_struct + feats_phys
    cols_graph = feats_graph + feats_dp
    cols_seq = feats_seq
    cols_pda_classes = feats_pda
    
    idx_phys = [all_feature_cols.index(c) for c in cols_phys]
    idx_graph = [all_feature_cols.index(c) for c in cols_graph]
    idx_seq = [all_feature_cols.index(c) for c in cols_seq]
    idx_graph_seq = idx_graph + idx_seq
    idx_syn = idx_phys + idx_graph + idx_seq
    
    # 3. Cross-Validation Evaluation Setup
    gkf = GroupKFold(n_splits=5)
    
    model_defs = [
        ("Model A: Gradient Boosting (Physical)", "gbr", idx_phys),
        ("Model B: ExtraTrees Regressor (Physical)", "et", idx_phys),
        ("Model C: Regularized Linear Physical Model", "ridge", idx_phys),
        ("Model D: Graph Model (mCSM + DeepPNI)", "ridge", idx_graph),
        ("Model E: Graph + Sequence Model", "ridge", idx_graph_seq),
        ("Model F: Class-Specific PDA-MutPred Models", "class_ridge", idx_syn),
        ("Model G: Full Literature Synthesis (Physics+Graph+Seq)", "ridge", list(range(len(all_feature_cols))))
    ]
    
    model_records = []
    oof_predictions_dict = {}
    bench_predictions_dict = {}
    
    print("\n" + "="*85)
    print("  STAGE 84 MODEL FAMILY COMPARISON (5-FOLD COMPLEX-HELD-OUT OOF, N=2,146)")
    print("="*85)
    print(f"  {'Model Family':55s} | {'SSE':10s} | {'R2':8s} | {'MAE':8s} | {'RMSE':8s}")
    print("-" * 85)
    
    for mname, mtype, f_indices in model_defs:
        X_sub_dev = X_dev_all[:, f_indices]
        X_sub_bench = X_bench_all[:, f_indices]
        oof_p = np.zeros(len(y_true_dev))
        bench_folds = np.zeros((5, len(X_sub_bench)))
        
        fold_idx = 0
        for tr_idx, val_idx in gkf.split(X_sub_dev, y_true_dev, groups=groups_dev):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_sub_dev[tr_idx])
            X_val = scaler.transform(X_sub_dev[val_idx])
            X_b_scaled = scaler.transform(X_sub_bench)
            y_tr = y_true_dev[tr_idx]
            
            if mtype == "gbr":
                reg = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
                reg.fit(X_tr, y_tr)
                oof_p[val_idx] = reg.predict(X_val)
                bench_folds[fold_idx] = reg.predict(X_b_scaled)
            elif mtype == "et":
                reg = ExtraTreesRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
                reg.fit(X_tr, y_tr)
                oof_p[val_idx] = reg.predict(X_val)
                bench_folds[fold_idx] = reg.predict(X_b_scaled)
            elif mtype == "ridge":
                reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
                reg.fit(X_tr, y_tr)
                oof_p[val_idx] = reg.predict(X_val)
                bench_folds[fold_idx] = reg.predict(X_b_scaled)
            elif mtype == "class_ridge":
                # PDA-MutPred class-specific modeling: train separate regressor for each class
                pda_classes_tr = df_pda[dev_mask].iloc[tr_idx]['pda_class_id'].values
                pda_classes_val = df_pda[dev_mask].iloc[val_idx]['pda_class_id'].values
                pda_classes_b = df_pda[bench_mask]['pda_class_id'].values
                
                pred_val_class = np.zeros(len(val_idx))
                pred_b_class = np.zeros(len(X_sub_bench))
                
                # Global fallback regressor
                global_reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
                global_reg.fit(X_tr, y_tr)
                pred_val_class = global_reg.predict(X_val)
                pred_b_class = global_reg.predict(X_b_scaled)
                
                for cid in range(1, 7):
                    mask_c_tr = (pda_classes_tr == cid)
                    if np.sum(mask_c_tr) >= 20: # minimum samples to train class regressor
                        c_reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
                        c_reg.fit(X_tr[mask_c_tr], y_tr[mask_c_tr])
                        
                        mask_c_val = (pda_classes_val == cid)
                        if np.sum(mask_c_val) > 0:
                            pred_val_class[mask_c_val] = c_reg.predict(X_val[mask_c_val])
                            
                        mask_c_b = (pda_classes_b == cid)
                        if np.sum(mask_c_b) > 0:
                            pred_b_class[mask_c_b] = c_reg.predict(X_b_scaled[mask_c_b])
                            
                oof_p[val_idx] = pred_val_class
                bench_folds[fold_idx] = pred_b_class
                
            fold_idx += 1
            
        bench_p = np.mean(bench_folds, axis=0)
        
        sse = float(np.sum((y_true_dev - oof_p)**2))
        r2 = float(1.0 - sse / sst_dev)
        mae = float(np.mean(np.abs(y_true_dev - oof_p)))
        rmse = float(np.sqrt(np.mean((y_true_dev - oof_p)**2)))
        
        model_records.append({
            "Model Family": mname,
            "Complex OOF SSE": sse,
            "Capital R2": r2,
            "MAE": mae,
            "RMSE": rmse
        })
        oof_predictions_dict[mname] = oof_p
        bench_predictions_dict[mname] = bench_p
        
        print(f"  {mname:55s} | {sse:10.2f} | {r2:8.4f} | {mae:8.4f} | {rmse:8.4f}")
        
    print("="*85)
    df_heldout = pd.DataFrame(model_records)
    heldout_csv = "results/stage84/STAGE84_COMPLEX_HELDOUT.csv"
    df_heldout.to_csv(heldout_csv, index=False)
    print(f"  Saved {heldout_csv}")
    
    # 4. Assemble Final OOF and Benchmark Prediction Table
    # Best model selection by cross-complex OOF SSE:
    best_row = df_heldout.sort_values(by="Complex OOF SSE").iloc[0]
    best_name = best_row['Model Family']
    print(f"\n  Champion Literature-Native Model Selected by OOF SSE: '{best_name}' (SSE = {best_row['Complex OOF SSE']:.2f})")
    
    oof_best_dev = oof_predictions_dict[best_name]
    bench_best_pred = bench_predictions_dict[best_name]
    
    # Save STAGE84_OOF_PREDICTIONS.csv
    # Contains both development (2,146 rows) and benchmark (976 rows)
    records_oof = []
    
    # Dev rows
    for i in range(len(df_dev)):
        row = df_dev.iloc[i]
        records_oof.append({
            "mutation_key": row['mutation_key'],
            "complex_id": row['complex_id'],
            "split": "dev",
            "y_stage76": float(row['y_stage76']),
            "y_stage84_prediction": float(oof_best_dev[i])
        })
        
    # Benchmark rows
    df_bench_meta = df_struct[bench_mask].reset_index(drop=True)
    df_s76_bench = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    for i in range(len(df_bench_meta)):
        row = df_bench_meta.iloc[i]
        s76_val = float(df_s76_bench.iloc[i]['y_stage76'])
        records_oof.append({
            "mutation_key": row['mutation_key'],
            "complex_id": row['complex_id'],
            "split": "benchmark",
            "y_stage76": s76_val,
            "y_stage84_prediction": float(bench_best_pred[i])
        })
        
    df_final_oof = pd.DataFrame(records_oof)
    oof_csv = "results/stage84/STAGE84_OOF_PREDICTIONS.csv"
    df_final_oof.to_csv(oof_csv, index=False)
    print(f"  Saved {oof_csv} ({len(df_final_oof)} rows: {np.sum(df_final_oof['split']=='dev')} dev, {np.sum(df_final_oof['split']=='benchmark')} benchmark)")

if __name__ == '__main__':
    main()
