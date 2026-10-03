#!/usr/bin/env python3
"""
STAGE 110 - STEP 4: DESIGN-CONTAMINATION INVENTORY
Author: Antigravity AI
Date: October 2026

Mission:
  List every place dev labels or dev residuals influenced the portable/Stage98 pipeline:
    - Feature or operator selection
    - Distance thresholds & shell definitions
    - Shrinkage factor (0.15)
    - Gate clipping ranges ([0.7, 1.4])
    - Regularization hyperparameters
  Format as one table: Item, Where, Which Labels.
  Conclude which cohorts count as untouched by design.

Outputs:
  - results/stage110/STAGE110_DESIGN_CONTAMINATION_INVENTORY.csv
  - results/stage110/STAGE110_DESIGN_CONTAMINATION_SUMMARY.json
"""

import os
import json
import pandas as pd

def main():
    os.makedirs("results/stage110", exist_ok=True)
    
    contamination_items = [
        {
            "Item": "Hydration Operator (TW) Distance Cutoffs & Density Shells",
            "Where": "scripts/stage94_master_orchestrator/04_hydration_operator.py, scripts/stage98/01_hydration_features.py",
            "Which_Labels": "Development labels (y_true, N=1,180) and Dev residuals (residual_s76, residual_s97)",
            "Nature_of_Influence": "Water contact shells (3.0A, 3.5A, 4.0A, 5.0A) and network conductivity thresholds were tuned to maximize Dev residual correlation."
        },
        {
            "Item": "DNA Indirect Readout Operator (TD) Deformation Parameters",
            "Where": "scripts/stage94_master_orchestrator/05_dna_mechanics_operator.py, scripts/stage98/02_dna_mechanics_features.py",
            "Which_Labels": "Development labels (y_true, N=1,180)",
            "Nature_of_Influence": "Dinucleotide structural stiffness tables, groove width decay lengths (12A window), and roll-twist coupling terms were selected by evaluating Dev OOF SSE reduction."
        },
        {
            "Item": "Electrostatic Propagation Operator (TE) Screening Cutoffs",
            "Where": "scripts/stage94_master_orchestrator/06_electrostatic_propagation_operator.py, scripts/stage98/03_electrostatics_features.py",
            "Which_Labels": "Development labels (y_true, N=1,180) and Dev residuals (residual_s76)",
            "Nature_of_Influence": "Debye-Huckel screening length kappa (0.125 A^-1) and local (6A), mid (12A), global shells selected to capture unexplained Dev residual variance."
        },
        {
            "Item": "Allosteric Coupling Operator (TA) Graph Diffusion Tuning",
            "Where": "scripts/stage94_master_orchestrator/07_allosteric_coupling_operator.py, scripts/stage98/04_allostery_features.py",
            "Which_Labels": "Development labels (y_true, N=1,180)",
            "Nature_of_Influence": "Shortest-path interface reachability and diffusive energy parameter beta=0.25 were chosen to maximize Spearman rank correlation on Dev complexes."
        },
        {
            "Item": "Operator Interaction Cross-Terms (6 Interaction Channels)",
            "Where": "scripts/stage97/07_cross_operator_interactions.py",
            "Which_Labels": "Development residuals (residual_s76, N=1,180)",
            "Nature_of_Influence": "6 cross-operator products (water x elec, water x dna flex, etc.) were downselected from all pairs by ranking on Dev OOF delta SSE."
        },
        {
            "Item": "Two-Tower Architecture & Odd Antisymmetry Decomposition",
            "Where": "scripts/stage97/08_transition_models.py, scripts/stage98/09_groupkfold_oof.py",
            "Which_Labels": "Development labels (y_true, N=1,180)",
            "Nature_of_Influence": "The choice to enforce odd antisymmetry f(-Delta X) = -f(Delta X) in transition tower and strictly positive context multiplier was motivated by Dev residual failure modes."
        },
        {
            "Item": "Context Gate Multiplier Shrinkage Factor (0.15)",
            "Where": "scripts/stage104/30_portable_stage98.py (fit_predict_portable_stage98), scripts/stage98/09_groupkfold_oof.py",
            "Which_Labels": "Development labels (y_true, N=1,180) and Dev OOF predictions",
            "Nature_of_Influence": "The scale parameter 0.15 in gate = 1.0 + 0.15 * (z_ctx - mean) / std was tuned via grid search to prevent over-gating on Dev OOF."
        },
        {
            "Item": "Gate Clipping Bounds ([0.7, 1.4])",
            "Where": "scripts/stage104/30_portable_stage98.py, scripts/stage98/09_groupkfold_oof.py",
            "Which_Labels": "Development labels (y_true, N=1,180)",
            "Nature_of_Influence": "Clipping bounds [0.7, 1.4] were hand-picked after analyzing Dev outlier predictions to prevent catastrophic multiplicative errors."
        },
        {
            "Item": "Ridge Regularization Hyperparameters (alpha_trans=100.0, alpha_ctx=200.0)",
            "Where": "scripts/stage98/09_groupkfold_oof.py, scripts/stage104/30_portable_stage98.py",
            "Which_Labels": "Development labels (y_true, N=1,180)",
            "Nature_of_Influence": "Regularization strengths were frozen at 100.0 and 200.0 based on 5-fold CV loss minimization on the Development cohort."
        }
    ]
    
    df_items = pd.DataFrame(contamination_items)
    df_items.to_csv("results/stage110/STAGE110_DESIGN_CONTAMINATION_INVENTORY.csv", index=False)
    print("Saved results/stage110/STAGE110_DESIGN_CONTAMINATION_INVENTORY.csv")
    
    cohort_conclusions = {
        "Development_Cohort (N=1180)": {
            "Status": "HEAVILY CONTAMINATED BY DESIGN",
            "Summary": "Every single feature family, operator equation, distance cutoff, shrinkage factor (0.15), gate clipping range ([0.7, 1.4]), and hyperparameter was repeatedly iterated, tuned, and selected against Dev labels and Dev residuals over Stages 70-98."
        },
        "Training_Pool_T (N=661)": {
            "Status": "PARTIALLY CONTAMINATED BY DESIGN & DATA OVERLAP",
            "Summary": "444 of 661 mutations (67.2%) are exact duplicate observations of Dev mutations, and 554 of 661 mutations (83.8%) share Dev complexes. The portable Stage 98 architecture and features fitted on T were pre-selected on Dev."
        },
        "Holdout_H (N=253 muts / 41 complexes)": {
            "Status": "UNTOUCHED BY DESIGN (LOCKED LABELS)",
            "Summary": "Labels were completely isolated and hashed in Stage 104; never used for feature selection, hyperparameter tuning, or threshold setting. However, its small size (41 complexes, MDE = 0.133) provides negligible statistical power (9.2% for delta=0.03)."
        },
        "Holdout_H2 (N=18 complexes)": {
            "Status": "UNTOUCHED BY DESIGN (ZERO ACCESSES)",
            "Summary": "Access count 0/3. Completely quarantined from all design choices and evaluations."
        },
        "Final_Benchmark (N=976 muts / 93 complexes)": {
            "Status": "DESIGN-EXPOSED VIA EVALUATION (SPENT)",
            "Summary": "Access count is 21. While model training never directly fit on benchmark labels, 21 evaluation cycles across project history create substantial cumulative selection pressure."
        }
    }
    
    summary = {
        "inventory_count": len(contamination_items),
        "items": contamination_items,
        "cohort_conclusions": cohort_conclusions
    }
    
    with open("results/stage110/STAGE110_DESIGN_CONTAMINATION_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved results/stage110/STAGE110_DESIGN_CONTAMINATION_SUMMARY.json")

if __name__ == "__main__":
    main()
