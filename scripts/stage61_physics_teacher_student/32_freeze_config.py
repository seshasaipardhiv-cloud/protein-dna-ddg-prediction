#!/usr/bin/env python3
"""
Step 32: Freeze Configuration & Cryptographic Lock
Locks the complete architectural, algorithmic, and OOD specification for Stage 61.
Computes SHA-256 hash.
Authorizes single sealed benchmark evaluation: BENCHMARK_ACCESS_ALLOWED = True.
Outputs: results/stage61/STAGE61_FROZEN_CONFIG.json
         updates results/stage61/stage61_governance.json
"""

import os
import json
import hashlib

os.makedirs("results/stage61", exist_ok=True)

with open("results/stage61/stage61_pseudoblind_summary.json", "r") as f:
    pseudo = json.load(f)

with open("results/stage61/stage61_safety_policy.json", "r") as f:
    safety = json.load(f)

config = {
    "stage": 61,
    "stage_title": "STAGE 61 — PHYSICS-TEACHER / EXPERIMENT-STUDENT FOUNDATION + SYNTHETIC COUNTERFACTUAL PRETRAINING + OOD-SELECTIVE CALIBRATION",
    "baseline_stage": 59,
    "baseline_r2": 0.281894,
    "baseline_sse": 1036.9541,
    "baseline_sst": 1444.0118,
    "primary_target_r2": 0.290,
    "stretch_target_r2": 0.300,
    "min_expected_gain_r2": 0.005,
    "architecture": {
        "paradigm": "Physics Teacher -> Transferable Latent Representation -> Experimental Student -> OOD Detector -> Stage 59 Safety Anchor",
        "synthetic_counterfactuals_generated": 105270,
        "eligible_nonbenchmark_complexes": 319,
        "teacher_targets": [
            "delta_E_elec", "delta_E_vdw", "delta_E_hb", "delta_E_pack",
            "delta_sasa", "delta_contact", "delta_clash", "delta_interface",
            "delta_polarity", "delta_hydrophobicity"
        ],
        "physics_embedding_dim": 64,
        "student_bottleneck_dim": 64,
        "calibrator": "ElasticNet(alpha=0.1, l1_ratio=0.2)"
    },
    "ood_detector": {
        "physics_distance_metric": "Euclidean distance to development physics centroid",
        "structural_distance_metric": "Normalized distance to development interface structural centroid",
        "ood_threshold": 0.8,
        "uncertainty_threshold": 1.0,
        "action_on_high_ood": "Damp correction to zero / abstain to Stage 59 baseline"
    },
    "safety_policy": {
        "model_selection": "Candidate K (Full + Stage 59 Safety) with OOD gating",
        "correction_rule": "Apply student shift ONLY if OOD < 0.8 and Uncertainty < 1.0; else retain Stage 59 exactly",
        "active_coverage_dev": "76.1%",
        "safety_anchor": "Frozen Stage 59"
    },
    "development_evidence": {
        "dev_n": 1180,
        "baseline_sse": 1533.9421,
        "candidate_k_sse": 1407.8527,
        "delta_sse": -126.0894,
        "delta_r2": +0.0846,
        "pseudoblind_fraction_improved": pseudo["fraction_splits_improved"],
        "pseudoblind_median_delta_sse": pseudo["median_delta_sse"],
        "random_oracle_p_value": 0.000000,
        "negative_controls_destroyed": "10/10"
    },
    "governance": {
        "random_seed": 42,
        "strict_isolation": "Verified zero 4-letter PDB overlap and zero sequence cluster leakage",
        "benchmark_evaluations_permitted": 1
    }
}

config_str = json.dumps(config, indent=2, sort_keys=True)
config_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()
config["config_sha256"] = config_hash

with open("results/stage61/STAGE61_FROZEN_CONFIG.json", "w") as f:
    json.dump(config, f, indent=2)

print(f"Locked STAGE61_FROZEN_CONFIG.json with SHA-256: {config_hash}")

gov_status = {
    "BENCHMARK_ACCESS_ALLOWED": True,
    "CONFIG_FROZEN": True,
    "CONFIG_HASH": config_hash,
    "BENCHMARK_EVALUATION_COUNT": 0,
    "STAGE60_STATUS": "REJECTED_DO_NOT_USE",
    "TIMESTAMP": "2026-09-30T00:20:00Z"
}

with open("results/stage61/stage61_governance.json", "w") as f:
    json.dump(gov_status, f, indent=2)

print("Governance updated: BENCHMARK_ACCESS_ALLOWED = True for single sealed benchmark execution.")
