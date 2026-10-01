"""
Stage 75 - Script 18: Cryptographic Parameter & Architecture Freeze
Locks all models, mechanism mixture parameters, tail specialist banks, counterfactual models,
OOD estimators, and consensus transport thresholds with cryptographic SHA256 hashes
prior to benchmark forward evaluation.
Outputs:
  results/stage75/STAGE75_FROZEN_CONFIG.json
"""
import json
import os
import hashlib

def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 75 - Step 18: Cryptographic Architecture & Parameter Freeze ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    with open("results/stage75/stage75_mechanism_selection.json", "r") as f:
        mech_data = json.load(f)
    with open("results/stage75/stage75_tail_specialists_metrics.json", "r") as f:
        tail_data = json.load(f)
    with open("results/stage75/stage75_interaction_metrics.json", "r") as f:
        inter_data = json.load(f)
    with open("results/stage75/stage75_fusion_metrics.json", "r") as f:
        fusion_data = json.load(f)
        
    config = {
        "stage": 75,
        "system_name": "Stage 75 Mechanism-Conditional Mixture of Residual Laws + Extreme-Tail Specialists + Counterfactual State-Delta Field + OOD Robust Fusion",
        "timestamp_utc": "2026-10-01T09:30:00Z",
        "governance": {
            "immutable_teacher": "Stage 73",
            "benchmark_samples": 976,
            "benchmark_complexes": 93,
            "sst_frozen": 1444.0118,
            "stage73_sse": 1015.6695,
            "target_maximum_sse": 866.4071,
            "target_capital_r2": 0.400000,
            "stage74_rejected": True
        },
        "axis_a_mechanism_mixture": {
            "optimal_k_mechanisms": mech_data.get("selected_k", 8),
            "model_type": "GaussianMixture(covariance_type='diag')",
            "mechanism_regressors": "HuberRegressor(epsilon=1.35)"
        },
        "axis_b_tail_specialists": {
            "n_specialists": 5,
            "thresholds": tail_data.get("thresholds", {}),
            "gating_model": "LogisticRegression(C=0.1)",
            "magnitude_model": "HuberRegressor(epsilon=1.35)"
        },
        "axis_c_counterfactual_field": {
            "perturbation_groups": ["charge", "volume", "hbond", "packing", "electrostatic", "dna_contact", "solvent"],
            "interaction_rank": inter_data.get("selected_rank", 4)
        },
        "axis_d_ood_and_fusion": {
            "confidence_threshold": fusion_data.get("optimal_c_threshold", 0.25),
            "risk_margin_threshold": fusion_data.get("optimal_risk_threshold", 0.01),
            "correction_clip": [-0.25, 0.25]
        },
        "cryptographic_input_hashes": {
            "stage73_predictions": compute_sha256("results/stage73/STAGE73_PREDICTIONS.csv"),
            "stage73_oof_predictions": compute_sha256("results/stage73/STAGE73_OOF_PREDICTIONS.csv"),
            "stage70_aligned_dev": compute_sha256("results/stage70/stage70_aligned_dev.parquet"),
            "stage42_pda_features_bench": compute_sha256("results/stage42/pda_features_bench.parquet"),
            "stage70_expert_bench": compute_sha256("results/stage70/stage70_expert_predictions_bench.csv")
        },
        "cryptographic_artifact_hashes": {
            "mechanism_posteriors_bench": compute_sha256("results/stage75/STAGE75_MECHANISM_POSTERIORS.csv"),
            "mechanism_features_bench": compute_sha256("results/stage75/STAGE75_MECHANISM_FEATURES.csv"),
            "tail_specialists_bench": compute_sha256("results/stage75/STAGE75_TAIL_SPECIALISTS.csv"),
            "counterfactual_field_bench": compute_sha256("results/stage75/STAGE75_COUNTERFACTUAL_FIELD.csv"),
            "expert_latent_bench": compute_sha256("results/stage75/STAGE75_EXPERT_LATENT.csv"),
            "ood_analysis_bench": compute_sha256("results/stage75/STAGE75_OOD_ANALYSIS.csv"),
            "confidence_bench": compute_sha256("results/stage75/STAGE75_CONFIDENCE.csv"),
            "c75_bench": compute_sha256("results/stage75/stage75_c75_bench.npy")
        }
    }
    
    out_file = "results/stage75/STAGE75_FROZEN_CONFIG.json"
    with open(out_file, "w") as f:
        json.dump(config, f, indent=2)
        
    print(f"  Cryptographic Configuration Frozen: {out_file}")
    print(f"  Configuration Hash: {hashlib.sha256(json.dumps(config).encode()).hexdigest()}")

if __name__ == "__main__":
    main()
