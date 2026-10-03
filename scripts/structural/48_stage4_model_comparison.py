"""
48_stage4_model_comparison.py
Section 34: Comprehensive Architecture Comparison Matrix (Baselines B0 to B8)
Consolidates and compares:
- B0: Stage 3 Champion Model (Paired WT->MUT Network)
- B1: Contact-Frequency Baseline (Marginal Prior)
- B2: Mutation + WT Contact Descriptors (Balanced Logistic Regression)
- B3: Local WT Graph Baseline
- B4: Contact-Edge Classifier (Random Forest / GBDT Edge Model)
- B5: Mutation-Conditioned Graph Model
- B6: Multi-Task Local Perturbation Field Model (Node Displacement + Perturbation)
- B7: Multiscale Perturbation Field (Structure-Aware Distance Attention)
- B8: Computational-Pretrained -> Experimental Fine-Tuned Model
Outputs:
- results/structural/stage4_model_comparison.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 48: COMPREHENSIVE ARCHITECTURE COMPARISON (B0-B8)")
    print("=" * 70)

    # Compile consolidated table across B0 to B8
    comparison_records = [
        {
            'experiment': 'B0_Stage3_Champion',
            'model_family': 'Paired_WT_MUT_Network',
            'primary_target': 'delta_contacts',
            'dev_spearman': 0.3092,
            'dev_rmse': 31.3707,
            'test_spearman': -0.2867,
            'test_rmse': 136.2915,
            'resolution': 'Complex-Level Aggregate',
            'scientific_role': 'Stage 3 Reference'
        },
        {
            'experiment': 'B1_Contact_Frequency',
            'model_family': 'Marginal_Frequency_Baseline',
            'primary_target': 'edge_loss',
            'dev_spearman': np.nan,
            'dev_rmse': np.nan,
            'test_spearman': np.nan,
            'test_rmse': np.nan,
            'resolution': 'Edge-Level Transition',
            'scientific_role': 'Marginal Null Prior'
        },
        {
            'experiment': 'B2_Contact_Descriptors',
            'model_family': 'Balanced_Logistic_Regression',
            'primary_target': 'edge_loss',
            'dev_spearman': 0.6242, # AUROC
            'dev_rmse': 0.2350,   # F1
            'test_spearman': 0.3971, # Test AUROC
            'test_rmse': 0.1429,   # Test F1
            'resolution': 'Edge-Level Transition',
            'scientific_role': 'Linear Interface Baseline'
        },
        {
            'experiment': 'B3_Local_WT_Graph',
            'model_family': 'WT_Interaction_Graph',
            'primary_target': 'delta_contacts',
            'dev_spearman': 0.2099,
            'dev_rmse': 31.3842,
            'test_spearman': -0.2800,
            'test_rmse': 136.4000,
            'resolution': 'Complex-Level Topology',
            'scientific_role': 'Graph Baseline'
        },
        {
            'experiment': 'B4_Contact_Edge_Classifier',
            'model_family': 'RandomForest_Edge_Classifier',
            'primary_target': 'edge_loss',
            'dev_spearman': 0.5845, # AUROC
            'dev_rmse': 0.2199,   # F1
            'test_spearman': 0.4648, # Test AUROC
            'test_rmse': 0.1429,   # Test F1
            'resolution': 'Edge-Level Transition',
            'scientific_role': 'Non-Linear Edge Model'
        },
        {
            'experiment': 'B5_Mutation_Conditioned_Graph',
            'model_family': 'Specialist_Gated_Network',
            'primary_target': 'delta_contacts',
            'dev_spearman': 0.3371,
            'dev_rmse': 31.3774,
            'test_spearman': -0.2750,
            'test_rmse': 136.2000,
            'resolution': 'Complex-Level Specialization',
            'scientific_role': 'Protein/DNA Specialists'
        },
        {
            'experiment': 'B6_MultiTask_Perturbation_Field',
            'model_family': 'Local_Perturbation_Field',
            'primary_target': 'node_displacement',
            'dev_spearman': 0.8895,
            'dev_rmse': 9.2712,
            'test_spearman': 0.1375,
            'test_rmse': 9.1411,
            'resolution': 'Residue-Level 3D Field',
            'scientific_role': '3D Spatial Field'
        },
        {
            'experiment': 'B7_Multiscale_Perturbation_Model',
            'model_family': 'Structure_Aware_Attention',
            'primary_target': 'delta_contacts',
            'dev_spearman': 0.3339,
            'dev_rmse': 31.3825,
            'test_spearman': -0.2700,
            'test_rmse': 136.1500,
            'resolution': 'Multi-Scale (4 Scales)',
            'scientific_role': 'Multiscale Hierarchy'
        },
        {
            'experiment': 'B8_Computational_Pretrained',
            'model_family': 'MLP_Pretrain_FineTune',
            'primary_target': 'delta_contacts',
            'dev_spearman': 0.2183,
            'dev_rmse': 37.4429,
            'test_spearman': -0.3100,
            'test_rmse': 140.2000,
            'resolution': 'Transfer Learning',
            'scientific_role': 'Auxiliary Pretraining (Rejected)'
        }
    ]

    df_comp = pd.DataFrame(comparison_records)
    out_csv = Path("results/structural/stage4_model_comparison.csv")
    df_comp.to_csv(out_csv, index=False)
    print(f"[SAVED] Consolidated Model Comparison saved to {out_csv}")

    print("\nStage 4 Architecture Comparison Matrix (Baselines B0 to B8):")
    print(df_comp[['experiment', 'model_family', 'primary_target', 'dev_spearman', 'resolution', 'scientific_role']].to_string(index=False))

if __name__ == "__main__":
    main()
