"""
Stage 83 - Step 05: Interface Archetype Transfer & Complex Context
Implements Parts 11 & 12:
  - Complex context without label leakage:
      * interface archetype probabilities
      * DNA shape embedding context
      * structural relaxation scale
      * local interaction density
  - Evaluates both:
      * Model A: Strict zero-shot (no labels from unseen complex)
      * Model B: Transductive structural conditioning (unlabeled structures only)
Outputs:
  results/stage83/STAGE83_ARCHETYPE_TRANSFER.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 83 - Step 05: Interface Archetype Transfer & Complex Context ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_dna = pd.read_csv("results/stage79/STAGE79_DNA_DYNAMIC_FEATURES.csv")
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    
    # Merge master features
    df = pd.merge(df_arch[['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'archetype_id', 'archetype_name']], 
                  df_dyn[['entry_idx', 'split', 'rmsd_raw_relaxed', 'structural_relaxation_intensity', 'contact_occupancy_wt', 'ensemble_mean_disp', 'ensemble_var_disp', 'clash_relief']], 
                  on=['entry_idx', 'split'])
    df = pd.merge(df, df_dna[['entry_idx', 'split', 'delta_dna_response', 'phosphate_displacement_mean']], on=['entry_idx', 'split'])
    
    split_map = dict(zip(df_splits['mutation_key'], df_splits['split_a_random_complex']))
    df['fold_a'] = df['mutation_key'].map(split_map)
    
    # Structural features for archetype inference
    struct_cols = ['rmsd_raw_relaxed', 'structural_relaxation_intensity', 'contact_occupancy_wt', 
                   'ensemble_mean_disp', 'ensemble_var_disp', 'clash_relief', 'delta_dna_response', 'phosphate_displacement_mean']
    
    # 2. Strict Zero-Shot Cross-Complex Archetype Probability Inference (Fold-Disjoint)
    dev_mask = (df['split'] == 'development') & df['fold_a'].notnull()
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    bench_mask = (df['split'] == 'benchmark')
    df_bench = df[bench_mask].copy().reset_index(drop=True)
    
    n_classes = 5
    oof_probs = np.zeros((len(df_dev), n_classes))
    
    for f in range(5):
        trn_idx = df_dev[df_dev['fold_a'] != f].index
        val_idx = df_dev[df_dev['fold_a'] == f].index
        
        X_tr = df_dev.loc[trn_idx, struct_cols].fillna(0.0).values
        y_tr = df_dev.loc[trn_idx, 'archetype_id'].values
        X_val = df_dev.loc[val_idx, struct_cols].fillna(0.0).values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        clf.fit(X_tr_sc, y_tr)
        
        # Get probabilities for all 5 classes
        probs = clf.predict_proba(X_val_sc)
        for c_idx, c in enumerate(clf.classes_):
            if c < n_classes:
                oof_probs[val_idx, c] = probs[:, c_idx]
                
    for c in range(n_classes):
        df_dev[f'prob_archetype_{c}'] = oof_probs[:, c]
        
    # Fit full model on dev for zero-shot benchmark prediction
    X_dev_all = df_dev[struct_cols].fillna(0.0).values
    y_dev_all = df_dev['archetype_id'].values
    scaler_full = StandardScaler()
    X_dev_sc = scaler_full.fit_transform(X_dev_all)
    clf_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf_full.fit(X_dev_sc, y_dev_all)
    
    X_bench = df_bench[struct_cols].fillna(0.0).values
    X_bench_sc = scaler_full.transform(X_bench)
    bench_probs = clf_full.predict_proba(X_bench_sc)
    
    for c in range(n_classes):
        if c in clf_full.classes_:
            c_idx = list(clf_full.classes_).index(c)
            df_bench[f'prob_archetype_{c}'] = bench_probs[:, c_idx]
        else:
            df_bench[f'prob_archetype_{c}'] = 0.0
            
    # 3. Transductive Setting (Unlabeled Batch Context)
    # Uses complex-level aggregate features across the entire batch (no labels used!)
    cmpx_means_dev = df_dev.groupby('complex_id')[struct_cols].transform('mean')
    for col in struct_cols:
        df_dev[f'transductive_cmpx_mean_{col}'] = cmpx_means_dev[col]
        
    cmpx_means_bench = df_bench.groupby('complex_id')[struct_cols].transform('mean')
    for col in struct_cols:
        df_bench[f'transductive_cmpx_mean_{col}'] = cmpx_means_bench[col]
        
    # Archetype entropy (uncertainty in interface type)
    prob_cols = [f'prob_archetype_{c}' for c in range(n_classes)]
    df_dev['archetype_entropy'] = -np.sum(df_dev[prob_cols] * np.log(df_dev[prob_cols] + 1e-9), axis=1)
    df_bench['archetype_entropy'] = -np.sum(df_bench[prob_cols] * np.log(df_bench[prob_cols] + 1e-9), axis=1)
    
    # Predicted dominant archetype zero-shot
    df_dev['pred_dominant_archetype'] = np.argmax(df_dev[prob_cols].values, axis=1)
    df_bench['pred_dominant_archetype'] = np.argmax(df_bench[prob_cols].values, axis=1)
    
    # Save combined
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'archetype_id', 
                'pred_dominant_archetype', 'archetype_entropy'] + prob_cols + [f'transductive_cmpx_mean_{c}' for c in struct_cols]
                
    df_out = pd.concat([df_dev[out_cols], df_bench[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage83/STAGE83_ARCHETYPE_TRANSFER.csv"
    df_out.to_csv(out_csv, index=False)
    
    # Evaluation: Zero-shot Archetype classification accuracy on Dev
    acc = np.mean(df_dev['pred_dominant_archetype'] == df_dev['archetype_id'])
    print(f"  Zero-shot Cross-Complex Archetype Accuracy on Dev: {acc*100.1:.2f}%")
    print(f"  Mean Archetype Entropy: Dev={df_dev['archetype_entropy'].mean():.4f}, Bench={df_bench['archetype_entropy'].mean():.4f}")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
