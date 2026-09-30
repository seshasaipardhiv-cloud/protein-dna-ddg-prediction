"""
Stage 4 - Step 2: Formally Reclassify Evaluation Status
======================================================
Creates results/stage4/evaluation_status_registry.csv formally classifying
every historical and current reported model result.

Regimes:
- internal_validation
- source_holdout_validation
- benchmark_unbiased
- benchmark_post_hoc
- exploratory
"""

import os
import pandas as pd

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 2: FORMALLY RECLASSIFY EVALUATION STATUS REGISTRY")
    print("=" * 75)

    records = [
        {
            "Model": "Phase 1 Baseline (Multi-scale Graph + ESM-2)",
            "Evaluation_Regime": "internal_validation",
            "Selection_Protocol": "Benchmark-Internal PDB GroupKFold",
            "Reported_r": 0.5294,
            "Reported_R2": 0.2781,
            "Reported_MAE": 0.7310,
            "Status_Classification": "internal_validation",
            "Notes": "Trained and tested inside 976 benchmark via 5-fold PDB GroupKFold. In-domain only."
        },
        {
            "Model": "Stage 2 Cross-Attention Fusion (Model F)",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.1082,
            "Reported_R2": -0.2240,
            "Reported_MAE": 0.9461,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Single-pass zero-shot transfer test. Affected by ESM reverse-pair directionality collapse and structure domain shift."
        },
        {
            "Model": "R1: Ridge Regression (Physics Only)",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.2458,
            "Reported_R2": 0.0463,
            "Reported_MAE": 0.8653,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Pre-registered single-pass recovery baseline. No benchmark tuning."
        },
        {
            "Model": "R2: Ridge Regression (ESM Only)",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.1581,
            "Reported_R2": 0.0125,
            "Reported_MAE": 0.8872,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Pre-registered single-pass recovery model. Uncorrected ESM."
        },
        {
            "Model": "R3: ESM + Physics XGBoost",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.2576,
            "Reported_R2": -0.0039,
            "Reported_MAE": 0.8950,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Pre-registered recovery model evaluated on frozen benchmark in single pass."
        },
        {
            "Model": "R4: ESM + Structure + Physics XGBoost",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.2078,
            "Reported_R2": -0.0528,
            "Reported_MAE": 0.9062,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Evaluated in single pass. Confirmed structure features actively degrade cross-database transfer."
        },
        {
            "Model": "R5: ESM + Structure Ridge",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.1477,
            "Reported_R2": -0.0135,
            "Reported_MAE": 0.8988,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Pre-registered single-pass recovery model."
        },
        {
            "Model": "R6: ESM-Antisymmetric + Physics MLP",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.2413,
            "Reported_R2": 0.0030,
            "Reported_MAE": 0.8628,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Evaluated on frozen benchmark with corrected antisymmetric ESM delta in single pass."
        },
        {
            "Model": "R7: Physics-Only XGBoost",
            "Evaluation_Regime": "zero_shot_cross_database",
            "Selection_Protocol": "Expanded Train Internal CV -> Benchmark Zero-Shot",
            "Reported_r": 0.2835,
            "Reported_R2": 0.0377,
            "Reported_MAE": 0.8780,
            "Status_Classification": "benchmark_unbiased",
            "Notes": "Best individual recovery model. Evaluated on frozen benchmark in single pass."
        },
        {
            "Model": "E1: R3 + R7 Equal Average",
            "Evaluation_Regime": "benchmark_ensemble_post_hoc",
            "Selection_Protocol": "Post-Hoc Benchmark-Informed Selection",
            "Reported_r": 0.3015,
            "Reported_R2": 0.0465,
            "Reported_MAE": 0.8654,
            "Status_Classification": "benchmark_post_hoc",
            "Notes": "Formed after inspecting benchmark results of R3 and R7. Exploratory result."
        },
        {
            "Model": "E2: R3 + R6 + R7 Equal Average Ensemble",
            "Evaluation_Regime": "benchmark_ensemble_post_hoc",
            "Selection_Protocol": "Post-Hoc Benchmark-Informed Selection",
            "Reported_r": 0.3196,
            "Reported_R2": 0.0669,
            "Reported_MAE": 0.8500,
            "Status_Classification": "benchmark_post_hoc",
            "Notes": "CRITICAL METHODOLOGICAL RECLASSIFICATION: E2 was selected after benchmark inspection of components. Must NOT be presented as unbiased final model."
        },
        {
            "Model": "E3: R3 + R6 + R7 Internal-CV-Weighted Ensemble",
            "Evaluation_Regime": "benchmark_ensemble_post_hoc",
            "Selection_Protocol": "Post-Hoc Member Selection, Internal Weighting",
            "Reported_r": 0.3182,
            "Reported_R2": 0.0642,
            "Reported_MAE": 0.8512,
            "Status_Classification": "benchmark_post_hoc",
            "Notes": "Member combination was benchmark-informed even though weights used internal CV."
        },
        {
            "Model": "Stage 4 Candidate C1 (Physics XGBoost)",
            "Evaluation_Regime": "internal_validation",
            "Selection_Protocol": "Strict 5-Fold PDB GroupKFold",
            "Reported_r": None,
            "Reported_R2": None,
            "Reported_MAE": None,
            "Status_Classification": "internal_validation",
            "Notes": "Stage 4 benchmark-blind candidate. Pending honest internal CV and locked evaluation."
        },
        {
            "Model": "Stage 4 Candidate C2 (Corrected ESM + Physics XGBoost)",
            "Evaluation_Regime": "internal_validation",
            "Selection_Protocol": "Strict 5-Fold PDB GroupKFold",
            "Reported_r": None,
            "Reported_R2": None,
            "Reported_MAE": None,
            "Status_Classification": "internal_validation",
            "Notes": "Stage 4 benchmark-blind candidate with forward/reverse antisymmetric consistency."
        },
        {
            "Model": "Stage 4 Candidate C3 (Corrected ESM-antisymmetric + Physics MLP)",
            "Evaluation_Regime": "internal_validation",
            "Selection_Protocol": "Strict 5-Fold PDB GroupKFold",
            "Reported_r": None,
            "Reported_R2": None,
            "Reported_MAE": None,
            "Status_Classification": "internal_validation",
            "Notes": "Stage 4 benchmark-blind candidate."
        },
        {
            "Model": "Stage 4 Candidate C4 (Mutation-Centric Invariant + ESM)",
            "Evaluation_Regime": "internal_validation",
            "Selection_Protocol": "Strict 5-Fold PDB GroupKFold",
            "Reported_r": None,
            "Reported_R2": None,
            "Reported_MAE": None,
            "Status_Classification": "internal_validation",
            "Notes": "Stage 4 compact sequence/biochemical transfer features."
        },
        {
            "Model": "Stage 4 Candidate C5 (OOF-Stacked Ensemble)",
            "Evaluation_Regime": "internal_validation",
            "Selection_Protocol": "Nested PDB GroupKFold Stacking",
            "Reported_r": None,
            "Reported_R2": None,
            "Reported_MAE": None,
            "Status_Classification": "internal_validation",
            "Notes": "Weights learned strictly on inner training folds without benchmark labels."
        }
    ]

    df = pd.DataFrame(records)
    out_csv = "results/stage4/evaluation_status_registry.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved evaluation status registry to: {out_csv}")
    print(f"Total classified models: {len(df)}")
    print("\nSummary of Classifications:")
    print(df['Status_Classification'].value_counts())
    print("\n[CONFIRMED] E2 is formally categorized as: benchmark_post_hoc")

if __name__ == "__main__":
    main()
