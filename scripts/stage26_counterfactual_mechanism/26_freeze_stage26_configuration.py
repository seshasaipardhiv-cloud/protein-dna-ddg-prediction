"""
Stage 26 - Step 26: Freeze Stage 26 Configuration
=================================================
Locks the complete Stage 26 model configuration before final benchmark evaluation.
Creates results/stage26/STAGE26_FROZEN_CONFIG.json.
Guarantees STRICT immutability: no benchmark-driven tuning or hyperparameter adjustment.
"""

import os
import sys
import json
import hashlib
import numpy as np

def freeze_configuration():
    print("=" * 80)
    print("STAGE 26 - STEP 26: FREEZE STAGE 26 CONFIGURATION")
    print("=" * 80)

    # 1. Load beta fit
    with open("results/stage26/global_beta_fit.json", "r") as f:
        beta_fit = json.load(f)

    beta_selected = beta_fit['beta_selected']

    # 2. Check hashes of input artifacts
    hash_files = [
        "data/stage26/mechanism_signatures.npz",
        "data/stage26/mechanism_prototypes.npz",
        "data/stage26/interaction_events.npz",
        "data/stage26/field_electrostatic.npz",
        "data/stage26/field_hbond.npz",
        "data/stage26/field_packing.npz",
        "data/stage26/field_stacking.npz",
        "data/stage26/field_solvation.npz",
        "data/stage26/field_conformation.npz"
    ]

    file_hashes = {}
    for fp in hash_files:
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                file_hashes[os.path.basename(fp)] = hashlib.sha256(f.read()).hexdigest()[:16]

    frozen_config = {
        "stage": 26,
        "paradigm": "Counterfactual Local Interaction Field + Physics-Bottleneck + Invariant Mechanism Learning",
        "timestamp": "2026-09-24T09:30:00Z",
        "working_champion": {
            "source": "Stage 25 Primary Model E",
            "r2": 0.257947,
            "sse": 1071.5330,
            "pearson_r": 0.5248,
            "mae": 0.7308,
            "rmse": 1.0478
        },
        "frozen_benchmark": {
            "n_mutations": 976,
            "n_complexes": 93,
            "sst": 1444.0118,
            "path": "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
        },
        "model_architecture": {
            "input_dimension": 61,
            "specialist_bottleneck_dim": 48,
            "prototype_similarities_dim": 12,
            "partner_token_dim": 1,
            "latent_dim": 32,
            "lambda_cpx": 0.40,
            "lambda_assay": 0.20,
            "n_folds": 5,
            "validation_scheme": "5-fold PDB GroupKFold"
        },
        "residual_correction": {
            "beta_selected": beta_selected,
            "beta_bounds": [0.0, 0.10],
            "beta_selection_source": "Strict 5-fold OOF residual SSE minimization ONLY"
        },
        "dataset_hashes": file_hashes,
        "rules": [
            "ZERO benchmark-driven modifications",
            "Promotion strictly requires R2 > 0.257947 and SSE < 1071.5330 on raw benchmark evaluation",
            "If raw candidate fails, safety gate enforces KEEP STAGE25 CHAMPION"
        ]
    }

    out_file = "results/stage26/STAGE26_FROZEN_CONFIG.json"
    with open(out_file, "w") as f:
        json.dump(frozen_config, f, indent=2)

    print(f"Successfully froze Stage 26 configuration into {out_file}:")
    print(f"  Working Champion Reference : R² = {frozen_config['working_champion']['r2']:.6f}, SSE = {frozen_config['working_champion']['sse']:.4f}")
    print(f"  Locked Global Beta         : {beta_selected:.6f}")
    print(f"  Artifact Hashes Count      : {len(file_hashes)}")
    print("Step 26 complete.")
    print("=" * 80)

if __name__ == '__main__':
    freeze_configuration()
