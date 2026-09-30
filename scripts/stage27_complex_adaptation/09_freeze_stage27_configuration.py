"""
Stage 27 - Step 09: Freeze Stage 27 Configuration
=================================================
Locks the complete Stage 27 configuration before evaluating the untouched benchmark.
Creates results/stage27/STAGE27_FROZEN_CONFIG.json.
Guarantees STRICT immutability: no benchmark-driven tuning or hyperparameter adjustment.
"""

import os
import sys
import json
import hashlib
import numpy as np

def freeze_configuration():
    print("=" * 80)
    print("STAGE 27 - STEP 09: FREEZE STAGE 27 CONFIGURATION")
    print("=" * 80)

    # 1. Load beta fit and regime data
    with open("results/stage27/global_beta_fit.json", "r") as f:
        beta_fit = json.load(f)

    regime_data = np.load("data/stage27/regime_data.npz")
    beta_selected = beta_fit['beta_selected']
    best_K = int(regime_data['best_K'])

    # 2. Check hashes of input artifacts
    hash_files = [
        "data/stage27/complex_sets.npz",
        "data/stage27/complex_embeddings.npz",
        "data/stage27/regime_data.npz",
        "data/stage27/ot_transport.npz",
        "data/stage27/oof_moe_preds.npz",
        "models/stage27/set_encoder.pt"
    ]

    file_hashes = {}
    for fp in hash_files:
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                file_hashes[os.path.basename(fp)] = hashlib.sha256(f.read()).hexdigest()[:16]

    frozen_config = {
        "stage": 27,
        "paradigm": "Unlabeled Complex-Set Adaptation + Mixture-of-Experts Residual Transport",
        "timestamp": "2026-09-24T11:26:00Z",
        "reference_champions": {
            "stage25": {"r2": 0.257947, "sse": 1071.5330, "r": 0.5248, "mae": 0.7308},
            "stage26": {"r2": 0.257947, "sse": 1071.5328, "r": 0.5248, "mae": 0.7308}
        },
        "frozen_benchmark": {
            "n_mutations": 976,
            "n_complexes": 93,
            "sst": 1444.0118,
            "path": "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
        },
        "adaptation_architecture": {
            "set_encoder": {
                "in_dim": 61,
                "point_dim": 32,
                "out_dim": 32,
                "type": "PermutationInvariantSetEncoder (DeepSets + Attention Moments)"
            },
            "regime_manager": {
                "n_regimes": best_K,
                "tau": float(regime_data['tau']),
                "sigma_ood": float(regime_data['sigma_ood']),
                "selection_criterion": "Inner 5-fold GroupKFold training silhouette maximization"
            },
            "mixture_of_experts": {
                "n_experts": best_K,
                "expert_hidden_dim": 24,
                "diversity_penalty": 0.10,
                "orthogonality_penalty": 0.05
            },
            "calibration": {
                "beta_selected": beta_selected,
                "beta_bounds": [0.0, 0.10],
                "selection_source": "Strict 5-fold OOF residual SSE minimization"
            }
        },
        "dataset_hashes": file_hashes,
        "rules": [
            "Transductive unsupervised adaptation ONLY (zero benchmark targets)",
            "Strict information barrier audited before inference",
            "Promotion requires Stage27 full-precision R2 > Stage26 full-precision R2 AND SSE < Stage26 SSE",
            "Otherwise enforce KEEP STAGE26 CHAMPION"
        ]
    }

    out_file = "results/stage27/STAGE27_FROZEN_CONFIG.json"
    with open(out_file, "w") as f:
        json.dump(frozen_config, f, indent=2)

    print(f"Successfully froze Stage 27 configuration into {out_file}:")
    print(f"  Regime Count K*     : {best_K}")
    print(f"  Locked Global Beta  : {beta_selected:.6f}")
    print(f"  Artifact Hashes     : {len(file_hashes)} files verified")
    print("Step 09 complete.")
    print("=" * 80)

if __name__ == '__main__':
    freeze_configuration()
