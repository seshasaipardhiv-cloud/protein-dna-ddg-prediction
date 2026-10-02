"""
Stage 85 - Script 10: Cross-Complex GroupKFold Evaluation & OOF Prediction Generation
Executes strict 5-fold GroupKFold by complex_id on the 2,146 development mutations:
- Evaluates Model A (ExtraTrees), Model B (GBR), Model C (MLP), Model D (Paired Graph), Model E (Hybrid MS-ETN)
- Scales and trains all models strictly inside training folds
- Evaluates complex-held-out SSE, Capital R2, MAE, RMSE
- Selects the champion model based strictly on development OOF SSE
- Generates out-of-fold predictions on dev and candidate predictions on benchmark (labels locked)
Outputs:
  results/stage85/STAGE85_OOF_PREDICTIONS.csv
  results/stage85/STAGE85_MODEL_COMPARISON.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

import importlib.util
# Add scripts directory to path to import transport models
spec = importlib.util.spec_from_file_location("transport_models", "scripts/stage85/09_transport_models.py")
transport_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport_mod)
build_transport_pipeline = transport_mod.build_transport_pipeline
apply_factored_transport = transport_mod.apply_factored_transport

def main():
    print("=== Stage 85 - Step 10: Cross-Complex GroupKFold Evaluation ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Master Tables
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    y_true_dev = df_dev['y_target'].values
    y_s76_dev = df_dev['y_stage76'].values
    groups_dev = df_dev['complex_id'].values
    sst_dev = float(np.sum((y_true_dev - np.mean(y_true_dev))**2))
    
    # Baseline Stage 76 on Dev
    sse_s76 = float(np.sum((y_true_dev - y_s76_dev)**2))
    r2_s76 = float(1.0 - sse_s76 / sst_dev)
    mae_s76 = float(np.mean(np.abs(y_true_dev - y_s76_dev)))
    rmse_s76 = float(np.sqrt(np.mean((y_true_dev - y_s76_dev)**2)))
    
    print(f"  Development Universe: N = {len(df_dev)}, Complexes = {len(np.unique(groups_dev))}, SST = {sst_dev:.2f}")
    print(f"  Stage 76 Baseline on Dev: SSE = {sse_s76:.2f}, R2 = {r2_s76:.4f}, MAE = {mae_s76:.4f}, RMSE = {rmse_s76:.4f}")
    
    # 2. Load Feature Sets
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_paired = pd.read_csv("results/stage85/STAGE85_PAIRED_GRAPH.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_conf = pd.read_csv("results/stage85/STAGE85_CONFORMER_STATS.csv")
    df_mech = pd.read_csv("results/stage85/STAGE85_MECHANISM_CLUSTERS.csv")
    df_cons = pd.read_csv("results/stage85/STAGE85_CONSISTENCY.csv")
    df_prior = pd.read_csv("results/stage85/STAGE85_STAGE76_PRIOR_DECOMP.csv")
    
    dev_mask = (df_trans['split'] == 'dev').values
    bench_mask = (df_trans['split'] == 'benchmark').values
    
    # Feature blocks:
    # Physical Transition Vector:
    trans_cols = [c for c in df_trans.columns if c.startswith('delta_')]
    energy_cols = [c for c in df_energy.columns if c.startswith('delta_E_') or c.startswith('energy_')]
    paired_cols = [c for c in df_paired.columns if c.startswith('event_') or c.startswith('g_delta_')]
    mech_cols = [c for c in df_mech.columns if c.startswith('prob_cluster_')]
    
    # Consistency and conformer scalars
    consistency_dev = df_cons[dev_mask]['physical_transition_consistency'].values
    conformer_rel_dev = df_conf[dev_mask]['conformer_reliability_factor'].values
    s76_mod_dev = df_prior[dev_mask]['s76_evidence_modulated'].values
    
    consistency_bench = df_cons[bench_mask]['physical_transition_consistency'].values
    conformer_rel_bench = df_conf[bench_mask]['conformer_reliability_factor'].values
    s76_mod_bench = df_prior[bench_mask]['s76_evidence_modulated'].values
    
    # Construct feature matrices for each model family
    X_phys_all = pd.concat([df_trans[trans_cols], df_energy[energy_cols], df_mech[mech_cols]], axis=1).values
    X_graph_all = df_paired[paired_cols].values
    X_hybrid_all = np.hstack([X_phys_all, X_graph_all, df_prior[['s76_agreement_score', 's76_conflict_score', 's76_evidence_score']].values])
    
    X_phys_dev = X_phys_all[dev_mask]
    X_graph_dev = X_graph_all[dev_mask]
    X_hybrid_dev = X_hybrid_all[dev_mask]
    
    X_phys_bench = X_phys_all[bench_mask]
    X_graph_bench = X_graph_all[bench_mask]
    X_hybrid_bench = X_hybrid_all[bench_mask]
    
    # Model family setups:
    model_setups = [
        ("Model A (ExtraTrees)", X_phys_dev, X_phys_bench),
        ("Model B (XGBoost/GBR)", X_phys_dev, X_phys_bench),
        ("Model C (MLP)", X_phys_dev, X_phys_bench),
        ("Model D (Paired Graph)", X_graph_dev, X_graph_bench),
        ("Model E (Hybrid MS-ETN)", X_hybrid_dev, X_hybrid_bench)
    ]
    
    gkf = GroupKFold(n_splits=5)
    model_results = []
    dev_predictions = {}
    bench_predictions = {}
    
    print("\n" + "="*85)
    print("  STAGE 85 MS-ETN CROSS-COMPLEX OOF EVALUATION (5-FOLD GROUPKFOLD, N=2,146)")
    print("="*85)
    print(f"  {'Model Architecture':35s} | {'SSE':10s} | {'Capital R2':10s} | {'MAE':8s} | {'RMSE':8s} | {'Delta SSE':12s}")
    print("-" * 85)
    
    for mname, X_tr_all, X_b_all in model_setups:
        raw_oof = np.zeros(len(y_true_dev))
        bench_folds = np.zeros((5, len(X_b_all)))
        
        fold_idx = 0
        for tr_idx, val_idx in gkf.split(X_tr_all, y_true_dev, groups=groups_dev):
            pipe = build_transport_pipeline(mname)
            
            # Target for the transport branch is the residual evidence
            # y_target - s76_evidence_modulated
            y_target_trans = y_true_dev[tr_idx] - s76_mod_dev[tr_idx]
            
            pipe.fit(X_tr_all[tr_idx], y_target_trans)
            raw_oof[val_idx] = pipe.predict(X_tr_all[val_idx])
            bench_folds[fold_idx] = pipe.predict(X_b_all)
            fold_idx += 1
            
        bench_raw = np.mean(bench_folds, axis=0)
        
        # Apply Factored Transport Law
        final_oof = apply_factored_transport(s76_mod_dev, raw_oof, consistency_dev, conformer_rel_dev, alpha=0.30)
        final_bench = apply_factored_transport(s76_mod_bench, bench_raw, consistency_bench, conformer_rel_bench, alpha=0.30)
        
        sse = float(np.sum((y_true_dev - final_oof)**2))
        r2 = float(1.0 - sse / sst_dev)
        mae = float(np.mean(np.abs(y_true_dev - final_oof)))
        rmse = float(np.sqrt(np.mean((y_true_dev - final_oof)**2)))
        d_sse = sse - sse_s76
        
        model_results.append({
            "Model Architecture": mname,
            "Complex OOF SSE": sse,
            "Capital R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "Delta SSE vs Stage76": d_sse
        })
        dev_predictions[mname] = final_oof
        bench_predictions[mname] = final_bench
        
        print(f"  {mname:35s} | {sse:10.2f} | {r2:10.4f} | {mae:8.4f} | {rmse:8.4f} | {d_sse:+12.2f}")
        
    print("="*85)
    df_comp = pd.DataFrame(model_results)
    out_comp_csv = "results/stage85/STAGE85_MODEL_COMPARISON.csv"
    df_comp.to_csv(out_comp_csv, index=False)
    
    # 3. Select Winner and Save Master OOF Table
    best_row = df_comp.sort_values(by="Complex OOF SSE").iloc[0]
    winner_name = best_row['Model Architecture']
    print(f"\n  Champion MS-ETN Model Selected: '{winner_name}' (SSE = {best_row['Complex OOF SSE']:.2f}, Delta = {best_row['Delta SSE vs Stage76']:+.2f})")
    
    best_dev_preds = dev_predictions[winner_name]
    best_bench_preds = bench_predictions[winner_name]
    
    oof_records = []
    # Dev entries
    for i in range(len(df_dev)):
        row = df_dev.iloc[i]
        oof_records.append({
            "mutation_key": row['mutation_key'],
            "complex_id": row['complex_id'],
            "split": "dev",
            "y_target": float(row['y_target']),
            "y_stage76": float(row['y_stage76']),
            "y_stage85_prediction": float(best_dev_preds[i]),
            "consistency_score": float(consistency_dev[i]),
            "conformer_reliability": float(conformer_rel_dev[i])
        })
        
    # Benchmark entries (labels not loaded)
    df_bench_meta = df_trans[bench_mask].reset_index(drop=True)
    df_s76_b = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    for i in range(len(df_bench_meta)):
        row = df_bench_meta.iloc[i]
        s76_val = float(df_s76_b.iloc[i]['y_stage76'])
        oof_records.append({
            "mutation_key": row['mutation_key'],
            "complex_id": row['complex_id'],
            "split": "benchmark",
            "y_target": np.nan, # Sealed
            "y_stage76": s76_val,
            "y_stage85_prediction": float(best_bench_preds[i]),
            "consistency_score": float(consistency_bench[i]),
            "conformer_reliability": float(conformer_rel_bench[i])
        })
        
    df_final_oof = pd.DataFrame(oof_records)
    out_oof_csv = "results/stage85/STAGE85_OOF_PREDICTIONS.csv"
    df_final_oof.to_csv(out_oof_csv, index=False)
    print(f"  Saved master predictions to {out_oof_csv} ({len(df_final_oof)} rows: {np.sum(df_final_oof['split']=='dev')} dev, {np.sum(df_final_oof['split']=='benchmark')} benchmark)")

if __name__ == '__main__':
    main()
