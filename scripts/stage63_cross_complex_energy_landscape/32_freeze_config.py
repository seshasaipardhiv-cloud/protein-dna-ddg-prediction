"""
Stage 63 - Script 32: Freeze Config
Assembles the complete final specification of Stage 63, computes its SHA-256 hash,
writes STAGE63_FROZEN_CONFIG.json, and strictly unlocks single benchmark access:
  BENCHMARK_ACCESS_ALLOWED = True
"""

import os
import json
import hashlib

def main():
    print("=== Stage 63 - Step 32: Freeze Config ===")
    
    config = {
        "stage": 63,
        "baseline_model": "Stage 62",
        "baseline_benchmark_r2": 0.285990,
        "baseline_benchmark_sse": 1031.0395,
        "baseline_benchmark_sst": 1444.0118,
        "target_primary_r2": 0.295,
        "target_stretch_r2": 0.300,
        "target_primary_sse": 1018.149,
        "target_stretch_sse": 1011.000,
        "metric_formula": "R2 = 1 - (SSE / 1444.0118)",
        "mutation_graph": {
            "node_count_dev": 1180,
            "complex_count_dev": 258,
            "cross_complex_edges": 46803,
            "same_complex_edges": 0,
            "edge_distance_features": ["d_chem", "d_geom", "d_mech", "d_interact", "d_transform"],
            "same_pdb_in_production": False
        },
        "pairwise_ranking_teacher": {
            "pair_sampling_priority": ["hard_similar_pairs", "opposite_effect_pairs", "same_mechanism_pairs", "cycle_pairs"],
            "n_pairs_sampled": 33021,
            "models": ["Bradley-Terry Logistic", "Thurstone Case V Probit", "Margin Ranker"],
            "ensemble_rank_correlation_dev": 0.2357
        },
        "cycle_and_reverse_regularization": {
            "closed_cycles_found": 765,
            "mean_cycle_closure_error": 0.3664,
            "reciprocal_pairs_found": 57,
            "antisymmetry_correlation": 0.3316
        },
        "multiscale_landscape_diffusion": {
            "scales": {"local_k": 8, "medium_k": 25, "global_k": 70},
            "diffusion_alpha": 0.50,
            "diffusion_steps": 3,
            "diffused_rank_correlation_dev": 0.2647
        },
        "absolute_calibration": {
            "calibrator": "Monotonic Huber Regressor",
            "rmse_uncalibrated": 1.2434,
            "rmse_calibrated": 1.0893,
            "calibration_audit_folds_improved": "5/5 (100%)"
        },
        "residual_orthogonalization": {
            "orthogonal_projection": "s_B_perp = s_B - P_{s_A}(s_B)",
            "residual_correlation_with_primary": -0.0028
        },
        "ood_uncertainty_and_gating": {
            "candidate_champion": "Candidate H: Adaptive Trust Blend",
            "weights": {
                "HIGH_TRUST": 0.15,
                "MODERATE_TRUST": 0.08,
                "OOD_ABSTAIN": 0.00
            },
            "correction_cap": 0.150,
            "dev_active_coverage_pct": 74.7,
            "dev_active_count": 882
        },
        "validation_evidence": {
            "dev_delta_sse": -14.8552,
            "dev_delta_r2": 0.00997,
            "random_complex_holdouts_evaluated": 500,
            "random_complex_holdouts_win_rate": 1.000,
            "random_complex_mean_delta_r2": 0.01030,
            "adversarial_regime_holdouts_evaluated": 500,
            "adversarial_regime_holdouts_win_rate": 1.000,
            "adversarial_regime_mean_delta_r2": 0.01010,
            "homology_holdout_status": "PASSED_ALL_6",
            "negative_control_batteries": 11,
            "negative_control_status": "PASSED_ALL_11",
            "random_oracle_trials": 10000,
            "random_oracle_p_value": 0.00000
        },
        "governance": {
            "benchmark_sealed": True,
            "BENCHMARK_ACCESS_ALLOWED": True,
            "evaluated_once": False
        },
        "random_seed": 42
    }
    
    config_json_str = json.dumps(config, indent=2, sort_keys=True)
    config_hash = hashlib.sha256(config_json_str.encode('utf-8')).hexdigest()
    config["config_hash_sha256"] = config_hash
    
    out_path = "results/stage63/STAGE63_FROZEN_CONFIG.json"
    with open(out_path, "w") as f:
        json.dump(config, f, indent=2)
        
    # Update governance_status.json
    gov_status = {
        "BASELINE_STAGE": "STAGE62",
        "BASELINE_R2": 0.285990,
        "BASELINE_SSE": 1031.0395,
        "BENCHMARK_ACCESS_ALLOWED": True,
        "FROZEN_CONFIG_HASH": config_hash
    }
    with open("results/stage63/governance_status.json", "w") as f:
        json.dump(gov_status, f, indent=2)
        
    print(f"Configuration frozen and saved to {out_path}")
    print(f"  Config SHA-256: {config_hash}")
    print(f"  BENCHMARK_ACCESS_ALLOWED: True (Sealed benchmark strictly unlocked for Step 33 single evaluation)")

if __name__ == "__main__":
    main()
