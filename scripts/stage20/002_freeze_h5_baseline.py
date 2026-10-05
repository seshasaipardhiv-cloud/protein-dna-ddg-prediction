"""
002_freeze_h5_baseline.py
Stage 20 Script 002: Freeze Incumbent H5 Structural Model Specification

Records an immutable, comprehensive specification of the H5 baseline:
- exact feature list (76 interface features, 37 edge features)
- preprocessing (WT-only causal boundary, missing value imputation)
- training data provenance and sample sizes (N=234 and N=303)
- grouping procedure (WT-complex grouped CV and Family-grouped CV)
- random seeds
- model parameters for all branches
- Platt calibration procedure
- Hurdle aggregation formula
- Uncertainty ensemble specification
- Baseline performance targets

Outputs:
- results/stage20/STAGE20_H5_FROZEN_SPEC.json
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
    print("STAGE 20 - SCRIPT 002: FREEZE H5 BASELINE SPECIFICATION")
    print("=" * 80)

    spec_s19_p = Path("data/structural/stage19_h5_model_spec.json")
    assert spec_s19_p.exists(), f"Missing {spec_s19_p}"

    with open(spec_s19_p, "r") as f:
        spec_s19 = json.load(f)

    # Cryptographic hashes of current data assets
    data_hashes = {
        "stage19_expanded_safe_pairs.parquet": compute_sha256("data/structural/stage19_expanded_safe_pairs.parquet"),
        "frozen_benchmark_manifest_stage10.csv": compute_sha256("data/structural/frozen_benchmark_manifest_stage10.csv"),
        "frozen_benchmark_D2_manifest.csv": compute_sha256("data/structural/frozen_benchmark_D2_manifest.csv"),
        "frozen_benchmark_D3_manifest.csv": compute_sha256("data/structural/frozen_benchmark_D3_manifest.csv"),
        "frozen_benchmark_D4_manifest.csv": compute_sha256("data/structural/frozen_benchmark_D4_manifest.csv"),
    }

    frozen_h5_spec = {
        "model_id": "H5_Consolidated_Hybrid_Structural_Model",
        "role": "INCUMBENT_BASELINE",
        "benchmark_stage": 20,
        "frozen_status": "LOCKED",
        "baseline_commit_s18": "d85963fbc",
        "baseline_commit_s19": "a26783f",
        "frozen_hashes": {
            "stage10": "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f",
            "D2": "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8",
            "D3": "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28",
            "D4": "4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c"
        },
        "historical_stage76_champion": {
            "R2": 0.300099,
            "RMSE": 1.0176,
            "MAE": 0.7051,
            "Pearson_r": 0.5499,
            "status": "PERMANENTLY_FROZEN"
        },
        "inference_boundary": {
            "allowed": "WT protein-DNA 3D coordinates + mutation identity (residue, chain, position, mutant AA)",
            "forbidden": [
                "mutant coordinates",
                "mutant distances",
                "mutant contact graph",
                "mutant residue geometry",
                "mutant-derived features",
                "target-derived normalization",
                "D4 labels",
                "future structural information",
                "WT->MUT coordinate differences"
            ]
        },
        "feature_specification": {
            "interface_features_count": len(spec_s19['input_features']['interface_features']),
            "interface_features": spec_s19['input_features']['interface_features'],
            "edge_features_count": len(spec_s19['input_features']['edge_features']),
            "edge_features": spec_s19['input_features']['edge_features'],
            "preprocessing": {
                "imputation": "fillna(0.0)",
                "normalization": "Decision-tree rank invariant / standard scaled where appropriate"
            }
        },
        "training_data": {
            "development_n": 303,
            "development_source": "data/structural/stage19_expanded_safe_pairs.parquet",
            "development_source_sha256": data_hashes["stage19_expanded_safe_pairs.parquet"],
            "complexes_count": 67,
            "families_count": 8,
            "quality_tier": "100% Verified Structural Data"
        },
        "grouping_procedure": {
            "scheme_1": "WT-complex grouped cross-validation (group = WT_PDB)",
            "scheme_2": "Family-grouped cross-validation (group = protein_family)",
            "leakage_constraint": "All mutation instances belonging to the same WT complex or protein family must remain in the same fold."
        },
        "random_seeds": {
            "primary_seed": 42,
            "cv_seed": 42,
            "ensemble_seed_formula": "42 + b * 17"
        },
        "model_parameters": spec_s19['branch_parameters'],
        "calibration": {
            "method": "Platt Scaling (LogisticRegression on logit(p_raw))",
            "fit_scope": "Development out-of-fold predictions only"
        },
        "hurdle_aggregation": spec_s19['branch_parameters']['aggregation'],
        "uncertainty_procedure": spec_s19['uncertainty_procedure'],
        "incumbent_demonstrated_metrics": {
            "dev_wt_complex_cv": {
                "internal_deformation_8A": {
                    "R2": 0.460,
                    "Pearson_r": 0.689,
                    "MAE": 0.179,
                    "RMSE": 0.287
                }
            },
            "dev_family_grouped_cv": {
                "internal_deformation_8A": {
                    "R2": 0.158,
                    "Pearson_r": 0.435,
                    "MAE": 0.229,
                    "RMSE": 0.358
                }
            },
            "prospective_D4": {
                "internal_deformation_8A": {
                    "MAE": 0.1341,
                    "RMSE": 0.1983,
                    "R2": 0.3129,
                    "Pearson_r": 0.6186,
                    "Spearman_rho": 0.6271
                }
            }
        }
    }

    out_json = Path("results/stage20/STAGE20_H5_FROZEN_SPEC.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(frozen_h5_spec, f, indent=2)

    print(f"[SAVED] Immutable H5 baseline specification written to {out_json}")

if __name__ == '__main__':
    main()
