"""
Stage 28 - Step 08: Freeze Stage 28 Configuration
=================================================
Per Section 48 of Stage 28 Mission:
Records immutable configuration, hashes, seeds, and hyperparameters before benchmark evaluation:
  - Benchmark manifest hash
  - Stage 26 delivery prediction hash
  - Observation graph and hierarchical model specifications
  - Neural architecture and distillation loss parameters
  - Global calibration parameters
Outputs results/stage28/STAGE28_FROZEN_CONFIG.json.
"""

import os
import sys
import json
import hashlib

def sha256_file(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def freeze_configuration():
    print("=" * 80)
    print("STAGE 28 - STEP 08: FREEZE STAGE 28 CONFIGURATION")
    print("=" * 80)

    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    s26_pred_path = "results/stage26/STAGE26_PREDICTIONS.csv"
    beta_fit_path = "results/stage28/global_beta_fit.json"

    with open(beta_fit_path) as f:
        beta_fit = json.load(f)

    frozen_config = {
        "stage": "Stage 28",
        "title": "Measurement-Graph Deconvolution + Latent Affinity Distillation + Source-Conditioned Observation Model",
        "timestamp": "2026-09-24T19:35:00Z",
        "benchmark_file": bench_path,
        "benchmark_sha256": sha256_file(bench_path),
        "train_file": train_path,
        "train_sha256": sha256_file(train_path),
        "stage26_predictions_file": s26_pred_path,
        "stage26_predictions_sha256": sha256_file(s26_pred_path),
        "authoritative_baselines": {
            "stage25_champion_r2": 0.257947,
            "stage25_champion_sse": 1071.5330,
            "stage26_delivery_r2": 0.257947,
            "stage26_delivery_sse": 1071.5328,
            "sst": 1444.0118,
            "n_benchmark": 976,
            "n_unseen_complexes": 93
        },
        "hierarchical_model_config": {
            "nu_student_t": 4.0,
            "tau_b_prior": 0.5,
            "tau_gamma_prior": 0.05,
            "tau_a_prior": 0.3,
            "prior_mu_var": 4.0,
            "use_source_slope": True,
            "use_assay_effect": True,
            "max_iter": 50
        },
        "neural_distillation_config": {
            "in_dim": 61,
            "hidden_dim": 32,
            "latent_dim": 16,
            "dropout": 0.1,
            "lambda_grl": 0.5,
            "huber_delta": 1.0,
            "learning_rate": 1.5e-3,
            "epochs": 60
        },
        "calibration_config": {
            "bounds": beta_fit.get("bounds", [0.0, 0.10]),
            "beta_selected": beta_fit.get("beta_selected", 0.0)
        },
        "random_seeds": [11, 22, 33, 44, 55],
        "frozen_status": "LOCKED"
    }

    out_file = "results/stage28/STAGE28_FROZEN_CONFIG.json"
    with open(out_file, "w") as f:
        json.dump(frozen_config, f, indent=2)

    print(f"Frozen Configuration Successfully Locked in {out_file}:")
    print(f"  Benchmark SHA256 : {frozen_config['benchmark_sha256'][:16]}...")
    print(f"  Stage 26 SHA256  : {frozen_config['stage26_predictions_sha256'][:16]}...")
    print(f"  Beta Selected    : {frozen_config['calibration_config']['beta_selected']:.6f}")
    print("Step 08 complete.")
    print("=" * 80)

if __name__ == '__main__':
    freeze_configuration()
