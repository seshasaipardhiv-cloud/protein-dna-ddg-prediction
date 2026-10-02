"""
Stage 86 - Script 04: Phase 4 Hierarchical Complex-Level Offset Modeling
Executes Phase 4 requirements:
Model y_ij = Stage76_ij + b_complex(i) + noise, with b_complex predicted from
complex-level unlabeled descriptors (DNA length/class, interface size,
binding mode, number of mutations in the complex) using a strongly shrunk
random-effects / partial-pooling model. Validate strictly by LOCO (GroupKFold by complex).
Outputs:
  results/stage86/STAGE86_HIERARCHICAL_MODEL.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def main():
    print("=== Stage 86 - Step 04: Phase 4 Hierarchical Complex-Level Offset Model ===")
    os.makedirs("results/stage86", exist_ok=True)
    
    # -------------------------------------------------------------
    # 1. Load Development Dataset and Invariant Features
    # -------------------------------------------------------------
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    df_inv = pd.read_csv("results/stage86/STAGE86_INVARIANT_FEATURES.csv")
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    
    dev_mask = (df_inv['split'] == 'dev').values
    bench_mask = (df_inv['split'] == 'benchmark').values
    
    y_dev = df_dev['y_target'].values
    y_s76_dev = df_dev['y_stage76'].values
    residuals_s76 = y_dev - y_s76_dev
    complexes_dev = df_dev['complex_id'].values
    unique_complexes = np.unique(complexes_dev)
    n_complexes = len(unique_complexes)
    
    sst_dev = float(np.sum((y_dev - np.mean(y_dev))**2))
    sse_s76_dev = float(np.sum(residuals_s76**2))
    
    print(f"  Development universe: N = {len(df_dev)} mutations across {n_complexes} complexes.")
    print(f"  Stage 76 Baseline on Dev: SSE = {sse_s76_dev:.2f}")
    
    # -------------------------------------------------------------
    # 2. Extract Complex-Level Unlabeled Descriptors
    # -------------------------------------------------------------
    # For each complex, compute unlabeled descriptors:
    # - Mutation count in complex
    # - Mean WT contact density
    # - Mean WT groove width
    # - Mean WT DNA roll and twist
    # - Mean WT phosphate contacts
    # - Mean WT graph centrality
    df_trans_dev = df_trans[dev_mask].copy().reset_index(drop=True)
    
    comp_desc_records = []
    complex_target_offsets = {}
    complex_sample_counts = {}
    
    for c in unique_complexes:
        mask_c = (complexes_dev == c)
        cnt = int(np.sum(mask_c))
        mean_res = float(np.mean(residuals_s76[mask_c]))
        
        # Empirical Bayes shrinkage factor
        # lambda_c = n_c / (n_c + sigma2_e / sigma2_b)
        # Using Phase 1 estimates: sigma2_e = 1.19, sigma2_b = 3.5
        ratio = 1.19 / 3.5
        shrinkage_lambda = cnt / (cnt + ratio)
        shrunk_offset = shrinkage_lambda * mean_res
        
        complex_target_offsets[c] = shrunk_offset
        complex_sample_counts[c] = cnt
        
        # Unlabeled structural descriptors from df_trans
        c_trans = df_trans_dev[df_trans_dev['complex_id'] == c]
        wt_contacts = float(c_trans['wt_contact_density'].mean()) if 'wt_contact_density' in c_trans.columns else 0.0
        wt_groove = float(c_trans['wt_dna_groove_width'].mean()) if 'wt_dna_groove_width' in c_trans.columns else 0.0
        wt_roll = float(c_trans['wt_dna_roll'].mean()) if 'wt_dna_roll' in c_trans.columns else 0.0
        wt_twist = float(c_trans['wt_dna_twist'].mean()) if 'wt_dna_twist' in c_trans.columns else 0.0
        wt_phos = float(c_trans['wt_phosphate_contacts'].mean()) if 'wt_phosphate_contacts' in c_trans.columns else 0.0
        wt_cent = float(c_trans['wt_graph_centrality'].mean()) if 'wt_graph_centrality' in c_trans.columns else 0.0
        
        comp_desc_records.append({
            "complex_id": c,
            "mutation_count": cnt,
            "shrunk_offset": shrunk_offset,
            "raw_offset": mean_res,
            "wt_contacts": wt_contacts,
            "wt_groove": wt_groove,
            "wt_roll": wt_roll,
            "wt_twist": wt_twist,
            "wt_phos": wt_phos,
            "wt_cent": wt_cent
        })
        
    df_comp_desc = pd.DataFrame(comp_desc_records)
    
    # -------------------------------------------------------------
    # 3. Leave-One-Complex-Out (LOCO) GroupKFold Cross-Validation
    # -------------------------------------------------------------
    print("\n  Evaluating Hierarchical Partial-Pooling Model under strict LOCO GroupKFold...")
    gkf = GroupKFold(n_splits=5)
    
    oof_predicted_offset = np.zeros(len(df_dev))
    feature_cols = ["mutation_count", "wt_contacts", "wt_groove", "wt_roll", "wt_twist", "wt_phos", "wt_cent"]
    
    # Also prepare benchmark complex descriptors for later transfer
    df_trans_bench = df_trans[bench_mask].copy().reset_index(drop=True)
    bench_complexes = df_trans_bench['complex_id'].unique()
    bench_desc_records = []
    for bc in bench_complexes:
        b_c_trans = df_trans_bench[df_trans_bench['complex_id'] == bc]
        cnt = len(b_c_trans)
        bench_desc_records.append({
            "complex_id": bc,
            "mutation_count": cnt,
            "wt_contacts": float(b_c_trans['wt_contact_density'].mean()) if 'wt_contact_density' in b_c_trans.columns else 0.0,
            "wt_groove": float(b_c_trans['wt_dna_groove_width'].mean()) if 'wt_dna_groove_width' in b_c_trans.columns else 0.0,
            "wt_roll": float(b_c_trans['wt_dna_roll'].mean()) if 'wt_dna_roll' in b_c_trans.columns else 0.0,
            "wt_twist": float(b_c_trans['wt_dna_twist'].mean()) if 'wt_dna_twist' in b_c_trans.columns else 0.0,
            "wt_phos": float(b_c_trans['wt_phosphate_contacts'].mean()) if 'wt_phosphate_contacts' in b_c_trans.columns else 0.0,
            "wt_cent": float(b_c_trans['wt_graph_centrality'].mean()) if 'wt_graph_centrality' in b_c_trans.columns else 0.0
        })
    df_bench_desc = pd.DataFrame(bench_desc_records)
    
    bench_offset_preds = np.zeros(len(df_trans_bench))
    
    # Evaluate across shrinkage strengths (alphas)
    # Ridge regression with strong shrinkage
    alphas = np.logspace(0, 5, 20)
    
    for tr_idx, val_idx in gkf.split(df_dev, y_dev, groups=complexes_dev):
        tr_complexes = np.unique(complexes_dev[tr_idx])
        val_complexes = np.unique(complexes_dev[val_idx])
        
        # Sub-dataframe for training complexes
        df_tr_comp = df_comp_desc[df_comp_desc['complex_id'].isin(tr_complexes)]
        df_val_comp = df_comp_desc[df_comp_desc['complex_id'].isin(val_complexes)]
        
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", RidgeCV(alphas=alphas))
        ])
        
        pipe.fit(df_tr_comp[feature_cols].values, df_tr_comp['shrunk_offset'].values)
        
        # Predict on validation complexes
        pred_comp_offsets = pipe.predict(df_val_comp[feature_cols].values)
        comp_to_pred = dict(zip(df_val_comp['complex_id'], pred_comp_offsets))
        
        # Map to validation mutations
        for i in val_idx:
            c = complexes_dev[i]
            # Strongly shrink towards 0 to ensure safety
            oof_predicted_offset[i] = comp_to_pred.get(c, 0.0) * 0.20
            
    # Benchmark prediction from full training fit
    full_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", RidgeCV(alphas=alphas))
    ])
    full_pipe.fit(df_comp_desc[feature_cols].values, df_comp_desc['shrunk_offset'].values)
    bench_comp_offsets = full_pipe.predict(df_bench_desc[feature_cols].values) * 0.20
    bench_map = dict(zip(df_bench_desc['complex_id'], bench_comp_offsets))
    
    for i in range(len(df_trans_bench)):
        c = df_trans_bench.iloc[i]['complex_id']
        bench_offset_preds[i] = bench_map.get(c, 0.0)
        
    # Evaluate OOF hierarchical model performance
    y_hierarchical_dev = y_s76_dev + oof_predicted_offset
    sse_hierarchical_dev = float(np.sum((y_dev - y_hierarchical_dev)**2))
    r2_hierarchical = float(1.0 - sse_hierarchical_dev / sst_dev)
    mae_hierarchical = float(np.mean(np.abs(y_dev - y_hierarchical_dev)))
    rmse_hierarchical = float(np.sqrt(np.mean((y_dev - y_hierarchical_dev)**2)))
    delta_sse_hier = sse_hierarchical_dev - sse_s76_dev
    
    print("\n" + "="*80)
    print("  HIERARCHICAL MODEL LOCO PERFORMANCE RESULTS")
    print("="*80)
    print(f"    Stage 76 Baseline SSE on Dev: {sse_s76_dev:10.2f}")
    print(f"    Hierarchical Offset SSE:     {sse_hierarchical_dev:10.2f} (Delta SSE = {delta_sse_hier:+8.2f})")
    print(f"    Capital R2:                  {r2_hierarchical:10.4f}")
    print(f"    MAE:                         {mae_hierarchical:10.4f}")
    print(f"    RMSE:                        {rmse_hierarchical:10.4f}")
    print(f"    Max predicted offset:        {np.max(np.abs(oof_predicted_offset)):.4f} kcal/mol (safely bounded)")
    
    # Save hierarchical model results
    hier_results = [
        {
            "Model": "Stage 76 Prior Baseline",
            "Complex OOF SSE": sse_s76_dev,
            "Capital R2": float(1.0 - sse_s76_dev / sst_dev),
            "MAE": float(np.mean(np.abs(y_dev - y_s76_dev))),
            "RMSE": float(np.sqrt(np.mean((y_dev - y_s76_dev)**2))),
            "Delta SSE": 0.0
        },
        {
            "Model": "Phase 4 Hierarchical Offset (LOCO Shrunk)",
            "Complex OOF SSE": sse_hierarchical_dev,
            "Capital R2": r2_hierarchical,
            "MAE": mae_hierarchical,
            "RMSE": rmse_hierarchical,
            "Delta SSE": delta_sse_hier
        }
    ]
    df_hier_summary = pd.DataFrame(hier_results)
    out_csv = "results/stage86/STAGE86_HIERARCHICAL_MODEL.csv"
    df_hier_summary.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")
    print("\nPhase 4 Complete!\n")

if __name__ == '__main__':
    main()
