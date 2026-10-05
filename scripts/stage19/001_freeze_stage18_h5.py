"""
001_freeze_stage18_h5.py
Stage 19 Step 1: Formal Freezing of Stage 18 Canonical H5 Structural Pipeline

Freezes and documents the exact specifications of the Stage 18 H5 consolidated structural model:
- Geometry branch: HistGradientBoostingRegressor on combined WT-only local features
- Edge remodeling branch: HistGradientBoostingClassifiers for contact loss and gain with Platt scaling
- Hurdle aggregation branch: Two-stage hurdle (remodeling occurrence + conditional size-normalized rate)
- Uncertainty procedure: 10-member bagged bootstrap ensemble
- Cryptographic provenance and source dataset hashes

Outputs:
- data/structural/stage19_h5_model_spec.json
- reports/stage19_h5_freeze.md
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np

def compute_sha256(filepath):
    p = Path(filepath)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    print("=" * 80)
    print("STAGE 19 - SCRIPT 001: FREEZE STAGE 18 H5 STRUCTURAL MODEL PIPELINE")
    print("=" * 80)

    # Source data paths
    f15_p = Path("data/structural/stage15_features.parquet")
    f18_p = Path("data/structural/stage18_local_field_features.parquet")
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")
    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")

    # Hashes of source files
    source_hashes = {
        'stage15_features.parquet': compute_sha256(f15_p),
        'stage18_local_field_features.parquet': compute_sha256(f18_p),
        'stage17_edge_dataset.parquet': compute_sha256(edges_p),
        'stage15_splits.parquet': compute_sha256(splits_p),
        'STAGE16_REPAIRED_TARGETS.parquet': compute_sha256(repaired_p)
    }

    df_f15 = pd.read_parquet(f15_p)
    df_f18 = pd.read_parquet(f18_p)
    df_edges = pd.read_parquet(edges_p)
    df_splits = pd.read_parquet(splits_p)

    cols_f15 = [c for c in df_f15.columns if c.startswith("INPUT_")]
    cols_f18 = [c for c in df_f18.columns if c.startswith("INPUT_")]
    combined_features = sorted(list(set(cols_f15).union(set(cols_f18))))
    edge_features = sorted([c for c in df_edges.columns if c.startswith("INPUT_") and c != 'INPUT_wt_is_contact'])

    dev_pairs = df_f18[df_f18['is_dev_pool']]['pair_id'].tolist()
    print(f"Development pool: {len(dev_pairs)} interfaces.")
    print(f"Combined interface features: {len(combined_features)}")
    print(f"Edge features: {len(edge_features)}")

    h5_spec = {
        "model_id": "H5_Consolidated_Hybrid_Structural_Model",
        "frozen_stage": 18,
        "frozen_commit": "d85963fbc",
        "timestamp_iso": "2026-10-05T23:30:00Z",
        "architecture_summary": "Multitask mechanistic hybrid with independent geometry, calibrated edge remodeling, and size-normalized hurdle aggregation branches",
        "inference_boundary": "Strictly Causal: Wild-type complex coordinates + mutation identity -> structural perturbation predictions. Zero mutant coordinates permitted.",
        "input_features": {
            "interface_features_count": len(combined_features),
            "interface_features": combined_features,
            "edge_features_count": len(edge_features),
            "edge_features": edge_features
        },
        "target_definitions": {
            "geometry_target": "TARGET_internal_deformation_8A (8.0 A local C-alpha internal distance deformation)",
            "contact_loss_target": "TARGET_y_loss (1 if WT is contact <=4.5A and MUT is not contact >4.5A)",
            "contact_gain_target": "TARGET_y_gain (1 if WT is not contact >4.5A and MUT is contact <=4.5A)",
            "contact_rate_target": "Delta_C / N_WT_contacts"
        },
        "branch_parameters": {
            "geometry_branch": {
                "algorithm": "HistGradientBoostingRegressor",
                "loss": "squared_error",
                "max_iter": 100,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 10,
                "random_state": 42
            },
            "edge_loss_branch": {
                "algorithm": "HistGradientBoostingClassifier",
                "max_iter": 100,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 20,
                "class_weight": "balanced",
                "random_state": 42,
                "calibration": "Platt Scaling (LogisticRegression on logit(p_raw), C=1.0)"
            },
            "edge_gain_branch": {
                "algorithm": "HistGradientBoostingClassifier",
                "max_iter": 100,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 20,
                "class_weight": "balanced",
                "random_state": 42,
                "calibration": "Platt Scaling (LogisticRegression on logit(p_raw), C=1.0)"
            },
            "hurdle_branch": {
                "stage_A_classifier": {
                    "algorithm": "HistGradientBoostingClassifier",
                    "max_iter": 100,
                    "max_leaf_nodes": 15,
                    "min_samples_leaf": 10,
                    "random_state": 42
                },
                "stage_B_regressor": {
                    "algorithm": "HistGradientBoostingRegressor",
                    "max_iter": 100,
                    "max_leaf_nodes": 15,
                    "min_samples_leaf": 5,
                    "random_state": 42
                }
            },
            "aggregation": {
                "formula": "Delta_C = (0.25 * Rate_calibrated_edge + 0.75 * (P_remodeling * Conditional_rate)) * N_WT_contacts",
                "weight_edge": 0.25,
                "weight_hurdle": 0.75
            }
        },
        "uncertainty_procedure": {
            "method": "10-member bagged bootstrap ensemble",
            "n_estimators": 10,
            "seed_formula": "42 + b * 17",
            "outputs": ["mean_prediction", "epistemic_standard_deviation"]
        },
        "training_data_provenance": {
            "n_development_pairs": len(dev_pairs),
            "source_hashes": source_hashes
        }
    }

    # Save JSON spec
    out_json = Path("data/structural/stage19_h5_model_spec.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(h5_spec, f, indent=2)
    print(f"Saved frozen model specification to {out_json}")

    # Generate Markdown Report
    rep_path = Path("reports/stage19_h5_freeze.md")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("# Stage 19 Frozen Model Specification: Champion H5\n\n")
        f.write("## 1. Freezing Declaration & Governance\n\n")
        f.write("Prior to initiating experimental dataset expansion and discovery of new observation candidates, ")
        f.write("the exact Stage 18 canonical champion **Model H5** is formally frozen.\n\n")
        f.write("- **Frozen Model ID:** `H5_Consolidated_Hybrid_Structural_Model`\n")
        f.write("- **Origin Commit:** `d85963fbc`\n")
        f.write("- **Inference Boundary:** Strictly Causal ($WT \\text{ structure} + \\text{mutation identity} \\to \\text{prediction}$). Zero mutant coordinates at inference.\n\n")

        f.write("## 2. Model Architecture & Branch Specifications\n\n")
        f.write("### 2.1 Geometry Branch\n")
        f.write("- **Target:** 8.0 Å local C-alpha internal deformation (`TARGET_internal_deformation_8A`).\n")
        f.write("- **Model:** `HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)`.\n")
        f.write(f"- **Features ({len(combined_features)}):** WT packing density (6, 8, 12 Å), residue depth, solvent exposure, DNA distances, B-factor proxy, concentric shell residue counts, and mutation chemical delta descriptors.\n\n")

        f.write("### 2.2 Edge Remodeling Branch\n")
        f.write("- **Targets:** Edge-level contact loss (`TARGET_y_loss`) and contact gain (`TARGET_y_gain`).\n")
        f.write("- **Models:** Independent `HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)`.\n")
        f.write("- **Calibration:** Platt scaling via logistic regression on logit-transformed raw probabilities.\n\n")

        f.write("### 2.3 Hurdle Aggregation Branch\n")
        f.write("- **Stage A:** Probability of remodeling occurrence $P(|\\Delta C| > 0)$.\n")
        f.write("- **Stage B:** Conditional size-normalized contact rate $\\Delta C / N_{WT}$.\n")
        f.write("- **Consolidated Reconstruction:** $\\Delta C = (0.25 \\cdot \\text{Rate}_{edge} + 0.75 \\cdot \\text{Rate}_{hurdle}) \\times N_{WT}$.\n\n")

        f.write("### 2.4 Epistemic Uncertainty Procedure\n")
        f.write("- 10-member bagged ensemble with bootstrap pair resampling and perturbed seeds ($42 + 17b$).\n")
        f.write("- Outputs mean prediction $\\mu$ and epistemic standard deviation $\\sigma$.\n\n")

        f.write("## 3. Cryptographic Source Hashes\n\n")
        f.write("| File | SHA-256 Hash |\n")
        f.write("|:---|:---|\n")
        for fname, hval in source_hashes.items():
            f.write(f"| `{fname}` | `{hval}` |\n")

    print(f"Saved frozen model report to {rep_path}")

if __name__ == '__main__':
    main()
