#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 05: REVERSE-MUTATION AUGMENTATION & HARMONIZED MASTER TABLE
Author: Antigravity AI
Date: October 2026

Mission:
Harmonize signed state graphs, water graphs, DNA flexibility, and conformer transitions
into a single unified master feature table:
  1. Merges signed state, water, DNA flexibility, and conformer tables for all 2,156 mutations.
  2. Constructs the exact mathematical counterfactual reverse-state dataset:
     For every development mutation (WT -> MUT), generates (MUT -> WT) with:
       - y_true_rev = -y_true
       - y_stage76_rev = -y_stage76
       - residual_s76_rev = -residual_s76
       - trans_feat_rev = -trans_feat (exact antisymmetry)
       - ctx_feat_rev = ctx_feat (exact symmetry)
  3. Outputs:
     - results/stage97/stage97_master_features.parquet (N = 2,156 mutations)
     - results/stage97/stage97_augmented_train.parquet (N = 2,360 development pairs: 1,180 fwd + 1,180 rev)
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 05: REVERSE-MUTATION AUGMENTATION & MASTER FEATURE TABLE")
    print("=" * 80)
    
    # 1. Load component tables
    p_state = "results/stage97/STAGE97_SIGNED_STATE_GRAPH.parquet"
    p_water = "results/stage97/STAGE97_WATER_GRAPH.parquet"
    p_dna = "results/stage97/STAGE97_DNA_FLEXIBILITY.parquet"
    p_conf = "results/stage97/STAGE97_CONFORMER_TRANSITIONS.parquet"
    
    assert os.path.exists(p_state), f"Missing {p_state}"
    assert os.path.exists(p_water), f"Missing {p_water}"
    assert os.path.exists(p_dna), f"Missing {p_dna}"
    assert os.path.exists(p_conf), f"Missing {p_conf}"
    
    df_state = pd.read_parquet(p_state)
    df_water = pd.read_parquet(p_water)
    df_dna = pd.read_parquet(p_dna)
    df_conf = pd.read_parquet(p_conf)
    
    # Drop duplicate identifier columns before joining
    drop_cols = ["mutation_identifier", "cohort", "complex_id"]
    df_water_sub = df_water.drop(columns=drop_cols)
    df_dna_sub = df_dna.drop(columns=drop_cols)
    df_conf_sub = df_conf.drop(columns=drop_cols)
    
    df_master = pd.concat([df_state, df_water_sub, df_dna_sub, df_conf_sub], axis=1)
    
    # Load Stage 94 Development ground truth targets
    df_dev_gt = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    df_master["y_true"] = np.nan
    df_master["y_stage76"] = np.nan
    df_master["residual_s76"] = np.nan
    
    m_dev = (df_master["cohort"] == "DEVELOPMENT").values
    df_master.loc[m_dev, "y_true"] = df_dev_gt["y_true"].values
    df_master.loc[m_dev, "y_stage76"] = df_dev_gt["y_stage76"].values
    df_master.loc[m_dev, "residual_s76"] = df_dev_gt["residual_s76"].values
    
    # Load Stage 76 benchmark prior for benchmark mutations (no true targets)
    df_s76_bm = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    m_bm = (df_master["cohort"] == "BENCHMARK").values
    df_master.loc[m_bm, "y_stage76"] = df_s76_bm["y_stage76"].values
    
    trans_cols = [c for c in df_master.columns if c.startswith("trans_")]
    ctx_cols = [c for c in df_master.columns if c.startswith("ctx_")]
    
    print(f"Master feature table assembled: {len(df_master)} mutations.")
    print(f"  Signed Transition Features (Antisymmetric): {len(trans_cols)}")
    print(f"  Symmetric Context Features (Invariant):      {len(ctx_cols)}")
    
    # Save master features
    master_path = "results/stage97/stage97_master_features.parquet"
    df_master.to_parquet(master_path, index=False)
    print(f"Saved master features -> {master_path}")
    
    # 2. Build Reverse-Mutation Augmented Dataset for Development Cohort
    df_dev_fwd = df_master.loc[m_dev].copy().reset_index(drop=True)
    df_dev_rev = df_dev_fwd.copy()
    
    # Invert targets
    df_dev_rev["y_true"] = -df_dev_fwd["y_true"].values
    df_dev_rev["y_stage76"] = -df_dev_fwd["y_stage76"].values
    df_dev_rev["residual_s76"] = -df_dev_fwd["residual_s76"].values
    
    # Swap WT and MUT identities
    df_dev_rev["wild_type"] = df_dev_fwd["mutant"].values
    df_dev_rev["mutant"] = df_dev_fwd["wild_type"].values
    df_dev_rev["mutation_identifier"] = [f"{m}_rev" for m in df_dev_fwd["mutation_identifier"]]
    
    # Negate all signed transition features
    for tc in trans_cols:
        df_dev_rev[tc] = -df_dev_fwd[tc].values
        
    # Context features remain identical (strictly symmetric)
    for cc in ctx_cols:
        df_dev_rev[cc] = df_dev_fwd[cc].values
        
    # Stack forward and reverse
    df_augmented = pd.concat([df_dev_fwd, df_dev_rev], ignore_index=True)
    aug_path = "results/stage97/stage97_augmented_train.parquet"
    df_augmented.to_parquet(aug_path, index=False)
    print(f"Augmented development training set: {len(df_augmented)} rows (1,180 fwd + 1,180 rev).")
    print(f"Saved augmented training set -> {aug_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
