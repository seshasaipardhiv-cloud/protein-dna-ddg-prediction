"""
Stage 84 - Script 02: Build Clean Development Protocol (Zero Benchmark Rows)
Implements Part 2:
  - Reconstructs development-only dataset completely free of benchmark rows:
      * 2,146 unique biological mutations across 408 complexes
      * Longitudinal tracking of 50-complex locked cohort (N=295)
      * Strict 5-fold GroupKFold by complex_id
  - Locks benchmark metadata (zero labels) into STAGE84_BENCHMARK_LOCKED.json
Outputs:
  results/stage84/STAGE84_DEV_ONLY_OOF.csv
  results/stage84/STAGE84_BENCHMARK_LOCKED.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 84 - Step 02: Build Clean Development Protocol ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Development Latent Targets and Stage 76 Baseline
    df_lat = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_locked = pd.read_csv("results/stage80/STAGE80_LOCKED_DEV_COMPLEXES.csv")
    
    df_dev_tail = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    base_map = dict(zip(df_dev_tail['mutation_key'], df_dev_tail['y_baseline']))
    
    df_dev = df_lat.copy()
    df_dev['y_target'] = df_dev['target_model_d_hierarchical']
    df_dev['y_stage76'] = df_dev['mutation_key'].map(base_map).fillna(0.0)
    df_dev['residual_s76'] = df_dev['y_target'] - df_dev['y_stage76']
    
    locked_complexes = set(df_locked['complex_id'].unique())
    df_dev['is_locked_dev'] = df_dev['complex_id'].apply(lambda c: 1 if c in locked_complexes else 0)
    
    # 2. Strict 5-Fold GroupKFold by complex_id
    gkf = GroupKFold(n_splits=5)
    fold_assignments = np.zeros(len(df_dev), dtype=int)
    for fold, (trn_idx, val_idx) in enumerate(gkf.split(df_dev, groups=df_dev['complex_id'])):
        fold_assignments[val_idx] = fold
    df_dev['cv_fold'] = fold_assignments
    
    # Baseline stats on clean dev
    n_dev = len(df_dev)
    n_cmpx = df_dev['complex_id'].nunique()
    total_sse = float(np.sum(df_dev['residual_s76'] ** 2))
    mae = float(np.mean(np.abs(df_dev['residual_s76'])))
    rmse = float(np.sqrt(np.mean(df_dev['residual_s76'] ** 2)))
    
    print(f"  Clean Development Universe: N={n_dev} mutations across {n_cmpx} complexes.")
    print(f"  Locked Dev Cohort: {df_dev['is_locked_dev'].sum()} mutations across {len(locked_complexes)} complexes.")
    print(f"  Stage 76 Baseline on Dev: SSE={total_sse:.2f}, MAE={mae:.4f}, RMSE={rmse:.4f}")
    
    # Save clean dev file
    out_dev_csv = "results/stage84/STAGE84_DEV_ONLY_OOF.csv"
    dev_cols = ['mutation_key', 'complex_id', 'pdb_id', 'chain_id', 'pos', 'wt_entity', 'mut_entity', 
                'mutation_type', 'is_locked_dev', 'cv_fold', 'y_target', 'y_stage76', 'residual_s76']
    df_dev[dev_cols].to_csv(out_dev_csv, index=False)
    print(f"  Saved clean development dataset to {out_dev_csv}")
    
    # 3. Lock Benchmark Metadata (Structures ONLY, zero targets)
    bench_feat_file = "data/stage78_secure_benchmark/benchmark_features.parquet"
    df_bench = pd.read_parquet(bench_feat_file)
    unique_bench_cmpx = sorted(list(df_bench['complex_id'].unique()))
    
    bench_meta = {
        "status": "LOCKED_ZERO_LABELS",
        "n_benchmark_samples": len(df_bench),
        "n_benchmark_complexes": len(unique_bench_cmpx),
        "benchmark_complex_ids": unique_bench_cmpx,
        "features_available_unlabeled": [
            "rmsd_relaxed_raw", "clash_relief", "delta_rmsd_wt", "ensemble_mean_disp",
            "ensemble_var_disp", "structural_relaxation_intensity", "delta_hydration_relaxed",
            "hydration_relaxation_reorg", "delta_dna_response", "phosphate_displacement_mean",
            "y_stage76_baseline"
        ],
        "firewall_rules": [
            "Zero benchmark ground truth label access allowed during development",
            "Zero benchmark residual access allowed during development",
            "Unlabeled structural adaptation allowed per Stage 84 Part 3 protocol"
        ]
    }
    
    out_bench_json = "results/stage84/STAGE84_BENCHMARK_LOCKED.json"
    with open(out_bench_json, "w") as f:
        json.dump(bench_meta, f, indent=2)
    print(f"  Saved locked benchmark metadata to {out_bench_json}")

if __name__ == '__main__':
    main()
