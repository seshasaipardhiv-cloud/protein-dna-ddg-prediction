"""
001_freeze_models.py
Stage 23 Script 001: Comprehensive Model Registry & Immutable Architecture Lock

Section 2 Requirements:
- Freeze:
  * Model V0: Structure-ViT Small-A, P2 Positional Encoding (594,561 parameters)
  * Model G4: Geometry-Aware ViT Small-A, 5 Distance Bins, Relative Roles (594,656 parameters)
  * Model H5: Legacy Structural Specialist (76 interface and multiscale features)
  * Model R3: Regime-Aware Gradient-Boosting Router (R1-R5 biophysical features)
- Record:
  * Model files, parameters, feature schemas, preprocessing, seeds
  * Training set identifiers, fold definitions, routing logic, uncertainty logic
  * Historical Stage 76 champion stats
  * Benchmark hashes (Stage 10, D2, D3, D4, D5)
- Outputs:
  * results/stage23/STAGE23_FROZEN_MODEL_REGISTRY.json
  * reports/stage23_model_registry.md
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")

EXPECTED_BENCHMARK_HASHES = {
    'stage10': '51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f',
    'D2': '758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8',
    'D3': '8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28',
    'D4': '4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c',
    'D5': '9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea'
}

HISTORICAL_STAGE76_CHAMPION = {
    'R2': 0.30009940509810684,
    'RMSE': 1.0176036207484735,
    'MAE': 0.705073453417125,
    'Pearson_r': 0.5499094960401334,
    'status': 'PERMANENTLY_FROZEN'
}

def compute_sha256(filepath: Path) -> str:
    if not filepath.exists():
        return None
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 23 - SCRIPT 001: FROZEN MODEL REGISTRY & BENCHMARK AUDIT")
    print("=" * 80)

    # 1. Audit benchmark hashes
    hash_audit = {}
    manifest_files = {
        'stage10': PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv",
        'D2': PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv",
        'D3': PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv",
        'D4': PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv",
        'D5': PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    }

    for b_name, path in manifest_files.items():
        curr_h = compute_sha256(path)
        exp_h = EXPECTED_BENCHMARK_HASHES[b_name]
        is_match = (curr_h == exp_h)
        hash_audit[b_name] = {
            'path': str(path),
            'sha256': curr_h,
            'matches_expected': is_match
        }
        print(f"Benchmark {b_name:8s}: [{'MATCH' if is_match else 'FAIL'}] {curr_h}")
        assert is_match, f"Hash mismatch for {b_name}!"

    # 2. Build Frozen Model Registry
    registry = {
        'metadata': {
            'stage': 23,
            'governance': 'IMMUTABLE_STAGE23_MODEL_REGISTRY',
            'purpose': 'Lock canonical models and specialists before blind validation and DDG forensics',
            'created_at_utc': '2026-10-07T00:00:00Z',
            'benchmark_hashes': hash_audit,
            'historical_stage76_champion': HISTORICAL_STAGE76_CHAMPION
        },
        'models': {
            'Model_V0': {
                'role': 'Canonical Structural Generalization Model',
                'architecture': 'Structure-ViT Small-A',
                'positional_encoding': 'P2 (Radial distance from mutation site)',
                'model_parameters': {
                    'embed_dim': 128,
                    'n_heads': 4,
                    'n_blocks': 4,
                    'mlp_ratio': 2,
                    'dropout': 0.1,
                    'parameter_count': 594561
                },
                'training_data': '303 development experimental structural pairs',
                'seed': 42,
                'target': '8A internal deformation (smooth L1)',
                'secondary_targets': ['Ca displacement', 'Contact loss logits', 'Contact gain logits'],
                'inference_contract': 'WT-only crystal coordinates + mutation identity (zero mutant coordinates)',
                'generalization_benchmark': {
                    'Family_Grouped_R2': 0.2883,
                    'Family_Grouped_MAE': 0.8561,
                    'Family_Grouped_Pearson': 0.5825,
                    'Family_Grouped_Spearman': 0.6172
                }
            },
            'Model_G4': {
                'role': 'Geometry-Aware Interface Specialist',
                'architecture': 'Geometry-ViT Small-A (G4 configuration)',
                'geometric_inductive_biases': [
                    '5 Euclidean distance bins ([0,4), [4,8), [8,12), [12,16), >=16 A)',
                    'Pairwise sequence separation bins',
                    '4 Pairwise structural role categories (Special, Prot-Prot, Prot-DNA, DNA-DNA)',
                    'Radial distance embedding'
                ],
                'model_parameters': {
                    'embed_dim': 128,
                    'n_heads': 4,
                    'n_blocks': 4,
                    'mlp_ratio': 2,
                    'dropout': 0.1,
                    'geom_config': 'G4',
                    'parameter_count': 594656
                },
                'training_data': '303 development experimental structural pairs',
                'seed': 42,
                'inference_contract': 'WT-only crystal coordinates + mutation identity',
                'specialist_benchmark': {
                    'WT_Complex_R2': 0.5053,
                    'WT_Complex_MAE': 0.6779,
                    'WT_Complex_Pearson': 0.7211,
                    'Family_Grouped_R2': 0.2027
                }
            },
            'Model_H5': {
                'role': 'Legacy Tabular Structural Specialist',
                'architecture': 'HistGradientBoostingRegressor (Ensemble of trees)',
                'feature_count': 76,
                'feature_categories': [
                    'Mutation chemistry deltas (9 features)',
                    'WT interface context (6 features)',
                    'Multiscale contact density and local field (61 features)'
                ],
                'training_data': '303 development experimental structural pairs',
                'seed': 42,
                'inference_contract': 'WT crystal structure + mutation identity',
                'benchmark': {
                    'WT_Complex_R2': 0.3340,
                    'WT_Complex_MAE': 0.8142,
                    'Family_Grouped_R2': 0.1412
                }
            },
            'Model_R3': {
                'role': 'Regime-Aware Gradient-Boosting Router Ensemble',
                'architecture': 'Multi-Output Gradient Boosting Regressor (Softmax Gating)',
                'input_descriptors': '27 WT-only biological regime descriptors (R1 Proximity, R2 Chemistry, R3 Size, R4 Burial, R5 Geometry)',
                'specialists_routed': ['Model_V0', 'Model_G4', 'Model_H5'],
                'stacking_protocol': 'Strict out-of-fold stacking (no in-sample training)',
                'routing_equation': 'y_hat = w_V0 * y_V0 + w_G4 * y_G4 + w_H5 * y_H5, with sum(w_i) = 1',
                'benchmark': {
                    'WT_Complex_R2': 0.5491,
                    'WT_Complex_MAE': 0.6707,
                    'WT_Complex_Pearson': 0.7420,
                    'Family_Grouped_R2': 0.2530,
                    'Family_Grouped_MAE': 0.9025
                }
            }
        }
    }

    out_json = PROJECT_ROOT / "results" / "stage23" / "STAGE23_FROZEN_MODEL_REGISTRY.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=4)
    print(f"\n[SAVED] {out_json}")

    # 3. Generate Report
    rep_md = PROJECT_ROOT / "reports" / "stage23_model_registry.md"
    rep_content = f"""# Stage 23: Frozen Model Registry and Pre-Validation Architecture Lock

## 1. Governance & Immutability Lock

Per **Section 2** of the Stage 23 Specification:
- All four candidate structural models (V0, G4, H5, R3) are permanently frozen.
- No further hyperparameter tuning, model scaling, or architecture modifications are permitted.
- Historical benchmark hashes are verified and locked:
  * Stage 10: `{EXPECTED_BENCHMARK_HASHES['stage10']}` (Verified)
  * D2: `{EXPECTED_BENCHMARK_HASHES['D2']}` (Verified)
  * D3: `{EXPECTED_BENCHMARK_HASHES['D3']}` (Verified)
  * D4: `{EXPECTED_BENCHMARK_HASHES['D4']}` (Verified, Retrospective Reference Only)
  * D5: `{EXPECTED_BENCHMARK_HASHES['D5']}` (Verified, `DO_NOT_MANUFACTURE` Pre-Registered Status)

## 2. Frozen Model Portfolio Specifications

| Model Identifier | Architecture | Parameter Count / Features | Inductive Bias / Routing Logic | Canonical Role |
|---|---|---:|---|---|
| **Model V0** | Structure-ViT Small-A (P2) | 594,561 params | Radial distance from mutation site | **Canonical Generalization Champion** (Family $R^2 = +0.2883$) |
| **Model G4** | Geometry-ViT Small-A | 594,656 params | 5 Distance Bins, Sequence Separation, Relative Roles | **Geometry Specialist** (WT-Complex $R^2 = +0.5053$) |
| **Model H5** | HistGradientBoosting | 76 tabular features | Multiscale contact density & local fields | Legacy Structural Specialist |
| **Model R3** | Learned Regime Router | 27 WT regime features | Softmax weighting: $w_{{V0}}y_{{V0}} + w_{{G4}}y_{{G4}} + w_{{H5}}y_{{H5}}$ | **Familiar-Complex Champion** (WT-Complex $R^2 = +0.5491$) |

## 3. Downstream Validation Objectives (Stage 23)

1. Independent validation of structural deformation predictions on untouched data.
2. Forensic verification of the $\\Delta\\Delta G$ learning curve ($N=50 \to 175$).
3. Testing the hypothesis that structural features provide incremental value over chemistry under strict nested outer holdout cross-validation.
"""
    rep_md.write_text(rep_content, encoding='utf-8')
    print(f"[SAVED] {rep_md}")

if __name__ == "__main__":
    main()
