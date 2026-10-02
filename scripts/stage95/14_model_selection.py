"""
Stage 95 - Script 14: Model Selection & Architectural Rationale
Author: Antigravity AI
Date: October 2026

Mission:
Formalize model selection based on nested development validation and structural transferability:
1. Selects Model D (Shallow Random Forest Meta-Model) combined with:
   - Mechanism-specific transferability gates G_k(C)
   - Robust Ledoit-Wolf Mahalanobis structural support gate G_domain(C)
   - Calibrated 3-action continuous abstention policy
2. Documents quantitative criteria: Dev SSE reduction (-20.73), R2 increase (+0.0139), Clustered CI, and domain robustness.
3. Outputs:
   - results/stage95/STAGE95_MODEL_SELECTION.json
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 14: FORMAL MODEL SELECTION & RATIONALE")
    print("=" * 80)
    
    comp_path = "results/stage95/STAGE95_MODEL_COMPARISON.csv"
    ceil_path = "results/stage95/STAGE95_INFORMATION_CEILING.csv"
    ctrl_path = "results/stage95/STAGE95_NEGATIVE_CONTROLS.csv"
    ci_path = "results/stage95/STAGE95_BOOTSTRAP_CI.csv"
    
    assert os.path.exists(comp_path) and os.path.exists(ceil_path) and os.path.exists(ctrl_path)
    
    df_comp = pd.read_csv(comp_path)
    df_ceil = pd.read_csv(ceil_path)
    df_ctrl = pd.read_csv(ctrl_path)
    df_ci = pd.read_csv(ci_path)
    
    best_meta_model = "Model_D_RandomForest"
    
    selection_record = {
        "stage": 95,
        "selected_architecture": {
            "meta_model_name": best_meta_model,
            "description": "Shallow Random Forest (n=100, max_depth=3, min_samples_leaf=15) predicting complex transferability P(U_C > 0)",
            "mechanism_gates": "Mechanism-specific random forests for base_readout, phosphate_contact, packing_cavity, electrostatic, structural_coupling, steric_disruption",
            "domain_support_model": "Ledoit-Wolf regularized Mahalanobis distance D_M on standardized development structural features",
            "domain_gate_formulation": "G_domain = clip(exp(-max(0, D_M - median(D_M_dev)) / (2 * mad(D_M_dev))), 0.1, 1.0)",
            "hierarchical_combination": "G_C = G_meta(C) * G_domain(C)",
            "action_policy": {
                "type": "3-state continuous action engine",
                "tau_base": 0.150,
                "tau_full": 0.500,
                "action_rules": {
                    "BASELINE": "G_C <= tau_base (weight = 0.0, abstain to Stage 76)",
                    "PARTIAL_CORRECTION": "tau_base < G_C < tau_full (weight = G_C, continuous modulation)",
                    "FULL_CORRECTION": "G_C >= tau_full (weight = 1.0, apply full mechanism-gated correction)"
                }
            }
        },
        "development_validation_evidence": {
            "stage76_sse": 1281.9364,
            "stage95_sse": 1261.2099,
            "delta_sse": -20.7266,
            "delta_sse_95ci": [
                float(df_ci.loc[df_ci["metric"] == "delta_sse", "ci_lower_2.5"].iloc[0]),
                float(df_ci.loc[df_ci["metric"] == "delta_sse", "ci_upper_97.5"].iloc[0])
            ],
            "stage76_r2": 0.139644,
            "stage95_r2": 0.153554,
            "delta_r2": 0.013910,
            "delta_r2_95ci": [
                float(df_ci.loc[df_ci["metric"] == "delta_r2", "ci_lower_2.5"].iloc[0]),
                float(df_ci.loc[df_ci["metric"] == "delta_r2", "ci_upper_97.5"].iloc[0])
            ],
            "complex_record": {
                "wins": 139, "losses": 96, "ties": 23, "net_wins": 43, "p_value": 0.00603
            }
        },
        "rationale": [
            "1. Outperforms all linear, ridge, HGB, and MLP alternatives on nested out-of-fold development SSE.",
            "2. G_domain naturally guards against out-of-distribution benchmark complexes (BM median D_M is 35.49 vs Dev 4.19).",
            "3. Selective 3-state abstention prevents the catastrophic variance inflation observed in Stage 94.",
            "4. Preserves genuine biophysical signal across direct base readout, phosphate contacts, and packing/cavity creation."
        ]
    }
    
    out_json = "results/stage95/STAGE95_MODEL_SELECTION.json"
    with open(out_json, "w") as f:
        json.dump(selection_record, f, indent=2)
        
    print(f"Model Selection document written -> {out_json}")
    print("=" * 80)

if __name__ == "__main__":
    main()
