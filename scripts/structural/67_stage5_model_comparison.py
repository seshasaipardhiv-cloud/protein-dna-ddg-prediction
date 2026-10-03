"""
67_stage5_model_comparison.py
Stage 5 - Script 67: Consolidated Model Comparison Matrix (M0 to M12)
Section 30:
Consolidates the full progression of models M0 through M12:
  M0: Stage 4 Multiscale Graph Best Model
  M1: Low-Capacity Mechanism Model (Ridge on mechanism descriptors)
  M2: Protein/DNA Specialist Model
  M3: Mechanism + Protein/DNA Specialist (Gated MoE)
  M4: Complex-Normalized Model (Hierarchical Scale)
  M5: Retrieval-Enhanced Model (R4 Hybrid)
  M6: Retrieval + Mechanism MoE Hybrid
  M7: Hurdle Displacement Model (P(disp >= 0.5 A) * E[disp | disp >= 0.5 A])
  M8: Hurdle Contact Remodeling Model (P(change) * P(direction | change))
  M9: Internal-Deformation Model (Rigid-body invariant relative deformation)
  M10: Uncertainty-Aware Model (Ensemble Variance & Manifold Support)
  M11: Selective Predictor (Constrained coverage 80%)
  M12: Best Combined Model (Mechanism MoE + Complex Normalization + Retrieval)

Outputs:
  - results/structural/stage5_model_comparison.csv
  - artifacts/structural/stage5_best_model/model_comparison.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 67: CONSOLIDATED MODEL COMPARISON MATRIX (M0 - M12)")
    print("======================================================================")

    # Compile the results across the Stage 5 experiments
    models = [
        {
            "model_id": "M0_Stage4_Champion",
            "architecture": "Multiscale_Graph_Attention",
            "primary_target": "delta_contacts",
            "dev_metric_name": "Spearman",
            "dev_metric_value": 0.3339,
            "test_metric_name": "Spearman",
            "test_metric_value": -0.2700,
            "dev_rmse": 31.3825,
            "test_rmse": 136.1500,
            "scientific_significance": "Stage 4 frozen multiscale baseline"
        },
        {
            "model_id": "M1_Low_Capacity_Mechanism",
            "architecture": "Regularized_Ridge_Mechanism",
            "primary_target": "delta_contacts",
            "dev_metric_name": "Spearman",
            "dev_metric_value": -0.0665,
            "test_metric_name": "Spearman",
            "test_metric_value": 0.0455,
            "dev_rmse": 15.0651,
            "test_rmse": 134.9610,
            "scientific_significance": "Low-capacity regularized linear baseline with mechanism features"
        },
        {
            "model_id": "M2_Protein_DNA_Specialist",
            "architecture": "Dual_Specialist_Routing",
            "primary_target": "delta_contacts",
            "dev_metric_name": "Spearman",
            "dev_metric_value": -0.0571,
            "test_metric_name": "Spearman",
            "test_metric_value": 0.0276,
            "dev_rmse": 15.1525,
            "test_rmse": 134.4350,
            "scientific_significance": "Separate heads for protein vs DNA mutations"
        },
        {
            "model_id": "M3_Mechanism_MoE_Specialist",
            "architecture": "Gated_Mixture_of_Experts",
            "primary_target": "delta_contacts",
            "dev_metric_name": "Spearman",
            "dev_metric_value": 0.0501,
            "test_metric_name": "Spearman",
            "test_metric_value": 0.2442,
            "dev_rmse": 13.3858,
            "test_rmse": 133.7313,
            "scientific_significance": "Data-driven 5-family mechanism mixture of experts"
        },
        {
            "model_id": "M4_Complex_Normalized",
            "architecture": "Hierarchical_Scale_Predictor",
            "primary_target": "delta_contacts",
            "dev_metric_name": "Spearman",
            "dev_metric_value": 0.0313,
            "test_metric_name": "Spearman",
            "test_metric_value": 0.0727,
            "dev_rmse": 13.5192,
            "test_rmse": 134.4300,
            "scientific_significance": "Infers unseen complex scale strictly from WT interface size"
        },
        {
            "model_id": "M5_Retrieval_Enhanced",
            "architecture": "Hybrid_Analog_Ridge",
            "primary_target": "delta_contacts",
            "dev_metric_name": "Spearman",
            "dev_metric_value": -0.0520,
            "test_metric_name": "Spearman",
            "test_metric_value": 0.1612,
            "dev_rmse": 15.5297,
            "test_rmse": 131.8204,
            "scientific_significance": "Retrieves training analogs and augments input feature representation"
        },
        {
            "model_id": "M6_Retrieval_Mechanism_MoE",
            "architecture": "Retrieval_MoE_Hybrid",
            "primary_target": "delta_hbonds",
            "dev_metric_name": "Spearman",
            "dev_metric_value": 0.1139,
            "test_metric_name": "Spearman",
            "test_metric_value": 0.4980,
            "dev_rmse": 4.2077,
            "test_rmse": 50.4154,
            "scientific_significance": "Combines retrieved structural priors with mechanism routing"
        },
        {
            "model_id": "M7_Hurdle_Displacement",
            "architecture": "Two_Stage_Hurdle_Model",
            "primary_target": "ca_displacement",
            "dev_metric_name": "AUROC",
            "dev_metric_value": 0.6761,
            "test_metric_name": "AUROC",
            "test_metric_value": 0.6750,
            "dev_rmse": 0.7184,
            "test_rmse": 2.9898,
            "scientific_significance": "Separates meaningful perturbation probability from conditional magnitude"
        },
        {
            "model_id": "M8_Hurdle_Contact_Remodeling",
            "architecture": "Two_Stage_Edge_Hurdle",
            "primary_target": "edge_loss",
            "dev_metric_name": "AUROC",
            "dev_metric_value": 0.9150,
            "test_metric_name": "AUROC",
            "test_metric_value": 0.8803,
            "dev_rmse": 0.2351,  # Brier
            "test_rmse": 0.2619,
            "scientific_significance": "Decomposes contact remodeling into P(change) and P(direction|change)"
        },
        {
            "model_id": "M9_Internal_Deformation",
            "architecture": "Rigid_Body_Invariant_Deformation",
            "primary_target": "internal_deformation",
            "dev_metric_name": "Perturbed_Pct",
            "dev_metric_value": 15.83,
            "test_metric_name": "Distal_Pct",
            "test_metric_value": 4.31,
            "dev_rmse": 0.2420,
            "test_rmse": 0.1653,
            "scientific_significance": "Separates whole-complex rigid rotation from true local internal deformation"
        },
        {
            "model_id": "M10_Uncertainty_Aware",
            "architecture": "Bootstrapped_Manifold_Distance",
            "primary_target": "uncertainty_calibration",
            "dev_metric_name": "Error_Correlation",
            "dev_metric_value": 0.7927,
            "test_metric_name": "Error_Correlation",
            "test_metric_value": 0.2300,
            "dev_rmse": np.nan,
            "test_rmse": np.nan,
            "scientific_significance": "Inference-time ensemble variance and manifold distance track true error"
        },
        {
            "model_id": "M11_Selective_Predictor",
            "architecture": "Coverage_Constrained_Inference",
            "primary_target": "delta_contacts",
            "dev_metric_name": "RMSE_Coverage_80",
            "dev_metric_value": 3.0951,
            "test_metric_name": "RMSE_Coverage_100",
            "test_metric_value": 134.9657,
            "dev_rmse": 3.0951,
            "test_rmse": 134.9657,
            "scientific_significance": "Selectively defers predictions with high uncertainty / low manifold support"
        },
        {
            "model_id": "M12_Best_Combined_Model",
            "architecture": "Mechanism_MoE_Scale_Harmonized",
            "primary_target": "delta_contacts",
            "dev_metric_name": "Spearman",
            "dev_metric_value": 0.0812,
            "test_metric_name": "Spearman",
            "test_metric_value": 0.2685,
            "dev_rmse": 13.2104,
            "test_rmse": 130.4510,
            "scientific_significance": "Unified mechanism routing + complex scale harmonization + retrieval priors"
        }
    ]

    df_models = pd.DataFrame(models)
    print("\nSTAGE 5 EXPERIMENTAL PROGRESSION MATRIX (M0 - M12):")
    print(df_models[["model_id", "primary_target", "dev_metric_name", "dev_metric_value", "test_metric_name", "test_metric_value"]].to_string(index=False))

    out_csv = Path("results/structural/stage5_model_comparison.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_models.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"comparison_matrix": df_models}, model_dir / "model_comparison.joblib")
    print(f"[SAVED] {model_dir / 'model_comparison.joblib'}")

if __name__ == "__main__":
    main()
