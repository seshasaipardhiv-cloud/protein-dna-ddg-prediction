"""
Stage 3 - Step 2: Evaluation Protocol Reconciliation
Analyzes and reconciles experimental protocols between:
- Phase 1 Baseline (XGBoost, 3D CNN, Multimodal Fusion)
- Phase 2 Multimodal Reference (EGNN + ESM-2 + Sidechain Refinement)
- Stage 2 Unified Cross-Attention (Expanded External Training Pool)

Generates:
- results/stage3/evaluation_protocol_comparison.csv
"""

import os
import sys
import pandas as pd

def main():
    print("================================================================================")
    print("STAGE 3 - STEP 2: RECONCILE EVALUATION PROTOCOLS")
    print("================================================================================")

    out_dir = "results/stage3"
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "evaluation_protocol_comparison.csv")

    protocols = [
        {
            "Experiment": "Phase 1: Baseline XGBoost (29 features)",
            "Training_Data": "In-domain 80% of 976 benchmark mutations (~780 muts, ~74 PDBs per fold)",
            "Validation_Test_Data": "Out-of-fold pooled benchmark (N=976, 93 PDBs)",
            "PDB_Grouping": "Strict 5-Fold GroupKFold by PDB ID",
            "Benchmark_Labels_Seen_During_Fitting": "YES (80% seen in each CV fold; in-domain CV)",
            "Target_Convention": "ProNAB convention (ddG < 0 destabilizing, ddG > 0 stabilizing)",
            "Feature_Pipeline": "29 engineered biophysical/structural descriptors",
            "Reported_Pearson_r": 0.4272,
            "Reported_R2": 0.1665,
            "Reported_MAE": 0.7635,
            "Evaluation_Nature": "In-domain Cross-Validation (NOT cross-dataset transfer)"
        },
        {
            "Experiment": "Phase 1: Baseline 3D CNN (Voxel diff)",
            "Training_Data": "In-domain 80% of 976 benchmark mutations (~780 muts, ~74 PDBs per fold)",
            "Validation_Test_Data": "Out-of-fold pooled benchmark (N=976, 93 PDBs)",
            "PDB_Grouping": "Strict 5-Fold GroupKFold by PDB ID",
            "Benchmark_Labels_Seen_During_Fitting": "YES (80% seen in each CV fold; in-domain CV)",
            "Target_Convention": "ProNAB convention (ddG < 0 destabilizing, ddG > 0 stabilizing)",
            "Feature_Pipeline": "3D atomic density voxel grid difference (20x20x20, 8 channels)",
            "Reported_Pearson_r": 0.4084,
            "Reported_R2": 0.1608,
            "Reported_MAE": 0.8017,
            "Evaluation_Nature": "In-domain Cross-Validation (NOT cross-dataset transfer)"
        },
        {
            "Experiment": "Phase 1: Multimodal Fusion Baseline",
            "Training_Data": "In-domain 80% of 976 benchmark mutations (~780 muts, ~74 PDBs per fold)",
            "Validation_Test_Data": "Out-of-fold pooled benchmark (N=976, 93 PDBs)",
            "PDB_Grouping": "Strict 5-Fold GroupKFold by PDB ID",
            "Benchmark_Labels_Seen_During_Fitting": "YES (80% seen in each CV fold; in-domain CV)",
            "Target_Convention": "ProNAB convention (ddG < 0 destabilizing, ddG > 0 stabilizing)",
            "Feature_Pipeline": "3D CNN embedding (128d) + 29 biophysical features",
            "Reported_Pearson_r": 0.4475,
            "Reported_R2": 0.1990,
            "Reported_MAE": 0.7475,
            "Evaluation_Nature": "In-domain Cross-Validation (NOT cross-dataset transfer)"
        },
        {
            "Experiment": "Phase 1: Stacking Meta-Ensemble (Frozen Baseline)",
            "Training_Data": "In-domain 80% of 976 benchmark mutations (~780 muts, ~74 PDBs per fold)",
            "Validation_Test_Data": "Out-of-fold pooled benchmark (N=976, 93 PDBs)",
            "PDB_Grouping": "Strict 5-Fold GroupKFold by PDB ID",
            "Benchmark_Labels_Seen_During_Fitting": "YES (80% seen in each CV fold; in-domain CV)",
            "Target_Convention": "ProNAB convention (ddG < 0 destabilizing, ddG > 0 stabilizing)",
            "Feature_Pipeline": "Meta-stacking of CNN, ESM-2, EGNN, and 29 features",
            "Reported_Pearson_r": 0.5005,
            "Reported_R2": 0.2488,
            "Reported_MAE": 0.7590,
            "Evaluation_Nature": "In-domain Cross-Validation (NOT cross-dataset transfer)"
        },
        {
            "Experiment": "Phase 2: Multimodal Reference (EGNN + ESM + Relaxed)",
            "Training_Data": "In-domain 80% of 976 benchmark mutations (~780 muts, ~74 PDBs per fold)",
            "Validation_Test_Data": "Out-of-fold pooled benchmark (N=976, 93 PDBs)",
            "PDB_Grouping": "Strict 5-Fold GroupKFold by PDB ID",
            "Benchmark_Labels_Seen_During_Fitting": "YES (80% seen in each CV fold; in-domain CV)",
            "Target_Convention": "ProNAB convention (ddG < 0 destabilizing, ddG > 0 stabilizing)",
            "Feature_Pipeline": "Multiscale EGNN graphs + ESM-2 + 38 physics features + sidechain relaxation",
            "Reported_Pearson_r": 0.5294,
            "Reported_R2": 0.2781,
            "Reported_MAE": 0.7310,
            "Evaluation_Nature": "In-domain Cross-Validation (NOT cross-dataset transfer)"
        },
        {
            "Experiment": "Stage 2: Unified Cross-Attention (Internal CV)",
            "Training_Data": "Expanded training pool 80% (944 muts, ~206 PDBs per fold from NABE, DeepPNI, PNBACE)",
            "Validation_Test_Data": "Out-of-fold expanded pool (N=1,180, 258 PDBs)",
            "PDB_Grouping": "Strict 5-Fold GroupKFold by PDB ID",
            "Benchmark_Labels_Seen_During_Fitting": "NO (0 benchmark labels seen; completely separate databases)",
            "Target_Convention": "Normalized ddG = -raw_ddg for external sets; aligned to ProNAB convention",
            "Feature_Pipeline": "ESM-2 (1280d) + WT graph (64d) + Delta graph (448d) + 38 physics features",
            "Reported_Pearson_r": 0.3162,
            "Reported_R2": 0.0968,
            "Reported_MAE": 0.7287,
            "Evaluation_Nature": "Internal Cross-Validation on External Expanded Pool"
        },
        {
            "Experiment": "Stage 2: Unified Cross-Attention (Frozen Benchmark Transfer)",
            "Training_Data": "100% of Expanded training pool (N=1,180 mutations, 258 PDBs from NABE, DeepPNI, PNBACE)",
            "Validation_Test_Data": "Frozen 976-mutation benchmark (N=976, 93 PDBs from ProNAB/mmCSM-NA)",
            "PDB_Grouping": "PDB-Independent Held-Out Test Set (Zero complex overlap)",
            "Benchmark_Labels_Seen_During_Fitting": "NO (Strictly held-out; 0 benchmark labels used in training/tuning)",
            "Target_Convention": "Normalized ddG = -raw_ddg for external training; benchmark evaluated on raw ddG",
            "Feature_Pipeline": "ESM-2 (1280d) + WT graph (64d) + Delta graph (448d) + 38 physics features",
            "Reported_Pearson_r": 0.1082,
            "Reported_R2": -0.2240,
            "Reported_MAE": 0.9461,
            "Evaluation_Nature": "Zero-Shot Cross-Database Domain Transfer (TRUE HELD-OUT)"
        }
    ]

    df = pd.DataFrame(protocols)
    df.to_csv(out_csv, index=False)
    print(f"[SAVED] Evaluation protocol comparison saved to: {out_csv}")
    print("\nProtocol Comparison Summary:")
    for _, row in df.iterrows():
        print(f"  * {row['Experiment']}:")
        print(f"      Eval Nature:      {row['Evaluation_Nature']}")
        print(f"      Benchmark Labels: {row['Benchmark_Labels_Seen_During_Fitting']}")
        print(f"      Pearson r:        {row['Reported_Pearson_r']} | R2: {row['Reported_R2']} | MAE: {row['Reported_MAE']}")
    print("\nStep 2 complete successfully.")

if __name__ == '__main__':
    main()
