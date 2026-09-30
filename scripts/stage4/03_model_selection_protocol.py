"""
Stage 4 - Step 3: Build Benchmark-Blind Model Selection Protocol
===============================================================
Pre-registers the strict model selection protocol in
results/stage4/model_selection_protocol.json BEFORE any benchmark evaluation.

Mandatory Constraints:
- No benchmark metrics (y_bm) may be used for any model, feature, weight, or hyperparameter selection.
- Model selection is governed entirely by:
  A. Strict 5-fold PDB GroupKFold within the 1,180 expanded training pool
  B. Leave-one-source-out cross-database transfer validation (NABE, SAMPDI, PEMPNI)
  C. Sequence-cluster homology holdout (clusters at 90%, 80%, 70% identity)
"""

import os
import json
from datetime import datetime, timezone

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 3: BUILD BENCHMARK-BLIND MODEL SELECTION PROTOCOL")
    print("=" * 75)

    protocol = {
        "protocol_name": "Stage 4 Benchmark-Blind Model Selection & Lock Protocol",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PRE_REGISTERED_LOCKED",
        "governing_principles": [
            "Strict separation between training pool (1,180 mutations) and frozen benchmark (976 mutations).",
            "Zero benchmark label inspection during feature selection, model tuning, ensemble weighting, and calibration.",
            "All candidate rankings derived strictly from internal cross-validation and source-holdout validation.",
            "Model parameters, ensemble weights, and preprocessing scalers permanently locked in final_model_lock.json prior to frozen benchmark evaluation."
        ],
        "allowed_validation_schemes": {
            "primary_internal_cv": {
                "name": "5-Fold PDB GroupKFold",
                "dataset": "data/expanded/expanded_train_pool.csv (1,180 records, 258 PDBs)",
                "group_key": "pdb_id",
                "n_splits": 5,
                "shuffle": True,
                "random_state": 42
            },
            "cross_source_validation": {
                "name": "Leave-One-Source-Out",
                "sources": ["NABE", "PNBACE_SAMPDI", "PNBACE_PEMPNI"],
                "metric": "Cross-source generalizability across experimental origins"
            },
            "homology_cluster_validation": {
                "name": "Sequence-Cluster GroupKFold",
                "identity_thresholds": [0.90, 0.80, 0.70],
                "metric": "Generalization beyond homologous protein families"
            }
        },
        "forbidden_actions": [
            "Using frozen benchmark DeltaDeltaG labels for hyperparameter tuning",
            "Using benchmark predictions to select ensemble members or weights",
            "Fitting calibration curves (linear/isotonic) on frozen benchmark data",
            "Selecting target weighting or loss functions based on benchmark correlation",
            "Modifying frozen benchmark files in data/processed/ or results/frozen_baseline/"
        ],
        "candidate_models": {
            "C1": {
                "name": "Physics-Only XGBoost",
                "features": "38 interface physics and thermodynamic features (phys_feats)",
                "algorithm": "XGBRegressor",
                "hyperparameters": {
                    "n_estimators": 100,
                    "max_depth": 4,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "random_state": 42
                }
            },
            "C2": {
                "name": "Corrected ESM + Physics XGBoost",
                "features": "1280d ESM embeddings (with forward/reverse antisymmetric delta) + 38d physics features",
                "algorithm": "XGBRegressor",
                "hyperparameters": {
                    "n_estimators": 100,
                    "max_depth": 4,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "random_state": 42
                }
            },
            "C3": {
                "name": "Corrected ESM-Antisymmetric + Physics MLP",
                "features": "1318d concatenated feature vector",
                "algorithm": "SmallMLP (Linear(1318,128) -> LayerNorm -> ReLU -> Dropout(0.2) -> Linear(128,64) -> LayerNorm -> ReLU -> Dropout(0.2) -> Linear(64,1))",
                "hyperparameters": {
                    "epochs": 40,
                    "lr": 0.001,
                    "batch_size": 32,
                    "weight_decay": 1e-4,
                    "seed": 42
                }
            },
            "C4": {
                "name": "Mutation-Centric Invariant Features + Corrected ESM",
                "features": "Lightweight sequence-level mutation physicochemical deltas (charge, hydrophobicity, volume, BLOSUM62) + ESM mutation-site embedding delta",
                "algorithm": "Ridge/XGBoost on structure-free mutation descriptors",
                "hyperparameters": {
                    "n_estimators": 80,
                    "max_depth": 3,
                    "learning_rate": 0.05,
                    "random_state": 42
                }
            },
            "C5": {
                "name": "Nested OOF-Stacked Ensemble of C1-C4",
                "algorithm": "Linear meta-learner fitted strictly on inner training fold OOF predictions",
                "weighting_schemes_to_test": ["equal_weighting", "nnls_nonnegative_least_squares", "ridge_stacking"]
            }
        },
        "model_selection_decision_rule": {
            "composite_score_formula": "0.50 * r_GroupKFold + 0.30 * r_SourceHoldout + 0.20 * r_FamilyHoldout",
            "tie_breaking": "Prefer model with lower parameter count and lower structural sensitivity",
            "lock_enforcement": "The model with highest composite score will be locked in results/stage4/final_model_lock.json BEFORE benchmark evaluation."
        }
    }

    out_file = "results/stage4/model_selection_protocol.json"
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(protocol, f, indent=2)

    print(f"Pre-registered protocol saved to: {out_file}")
    print("Protocol locked: Benchmark labels are strictly forbidden from participating in selection.")

if __name__ == "__main__":
    main()
