"""
Stage 96 - Script 09: Mechanism Auxiliary Multi-Task Learning
Author: Antigravity AI
Date: October 2026

Mission:
Supervise representation learning with auxiliary biological mechanism prediction:
1. Jointly predict the 6 core mechanisms from aligned invariant structural representation:
   - Base Readout
   - Phosphate Interaction
   - Packing / Cavity Creation
   - Electrostatic Field Alteration
   - Structural Coupling
   - Steric Disruption
2. Extract multi-task mechanism projection embeddings (Z_mechanism).
3. Export results/stage96/stage96_multitask_features.parquet.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score

MECHANISMS = [
    'base_readout',
    'phosphate_contact',
    'packing_cavity',
    'electrostatic',
    'structural_coupling',
    'steric_disruption'
]

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 09: MECHANISM AUXILIARY MULTI-TASK LEARNING")
    print("=" * 80)
    
    aligned_path = "results/stage96/stage96_aligned_rep.parquet"
    dev_feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    bm_feat_path = "data/stage94_benchmark_features.parquet"
    
    assert os.path.exists(aligned_path) and os.path.exists(dev_feat_path) and os.path.exists(bm_feat_path)
    
    df_aligned = pd.read_parquet(aligned_path)
    df_dev = pd.read_parquet(dev_feat_path)
    df_bm = pd.read_parquet(bm_feat_path)
    
    coral_cols = [f"z_coral_{i}" for i in range(20)]
    X_all = df_aligned[coral_cols].values
    
    m_dev = (df_aligned["cohort"] == "DEVELOPMENT").values
    m_bm = (df_aligned["cohort"] == "BENCHMARK").values
    
    # Mechanism targets on development cohort
    mech_targets = {
        "base_readout": df_dev["mech_base_readout"].values,
        "phosphate_contact": df_dev["mech_phosphate_contact"].values,
        "packing_cavity": df_dev["mech_packing_cavity"].values,
        "electrostatic": df_dev["mech_electrostatic"].values,
        "structural_coupling": df_dev["mech_structural_coupling"].values,
        "steric_disruption": df_dev["mech_steric_disruption"].values
    }
    
    print("\nTraining Auxiliary Mechanism Heads on Aligned Features (Dev)...")
    mech_preds_all = {}
    
    for m in MECHANISMS:
        y_m = mech_targets[m]
        clf = RidgeClassifier(alpha=10.0, random_state=42)
        clf.fit(X_all[m_dev], y_m)
        
        # Decision function score as continuous mechanism strength
        d_scores = clf.decision_function(X_all)
        mech_preds_all[f"aux_mech_{m}"] = d_scores
        
        auc = roc_auc_score(y_m, d_scores[m_dev])
        print(f"  Auxiliary Task {m:22s}: Dev ROC-AUC = {auc:.4f}")
        
    df_aux = df_aligned.copy()
    for k, v in mech_preds_all.items():
        df_aux[k] = v
        
    out_parquet = "results/stage96/stage96_multitask_features.parquet"
    df_aux.to_parquet(out_parquet, index=False)
    print(f"\nSaved multi-task representation table -> {out_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()
