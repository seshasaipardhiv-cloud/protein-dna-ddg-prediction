"""
Stage 62 - Script 32: Freeze Config
Assembles the complete final specification of Stage 62, computes its SHA-256 hash,
writes STAGE62_FROZEN_CONFIG.json, and strictly unlocks single benchmark access:
  BENCHMARK_ACCESS_ALLOWED = True
"""

import os
import json
import hashlib

def main():
    print("=== Stage 62 - Step 32: Freeze Config ===")
    
    config = {
        "stage": 62,
        "baseline_model": "Stage 59",
        "baseline_benchmark_r2": 0.281894,
        "baseline_benchmark_sse": 1036.9542,
        "target_primary_r2": 0.290,
        "target_stretch_r2": 0.300,
        "pseudo_domains": {
            "method": "KMeans_physical + structural_cross_combinations",
            "n_kmeans_domains": 64,
            "n_structural_domains": 19,
            "n_mutational_domains": 8,
            "n_complex_clusters": 48
        },
        "adversarial_miner": {
            "n_rounds": 5,
            "failure_domain_count": 35,
            "upweighting_strategy": "softmax_hardness_curriculum"
        },
        "experts": {
            "expert_family": [
                "expA_chem", "expB_struct", "expC_mut", "expD_interact",
                "expE_source", "expF_backgrd", "expG_relat", "expH_lowdim",
                "exp_IRM", "exp_GroupDRO", "exp_Meta", "exp_Invariant"
            ],
            "irm_lambda": 0.10,
            "groupdro_eta": 0.50,
            "cvar_alpha": 0.20,
            "meta_learning_algorithm": "Reptile",
            "meta_learning_beta": 0.02
        },
        "expert_gate": {
            "gate_type": "disagreement_attenuated_inverse_domain_variance",
            "disagreement_metric": "sigma_experts",
            "attenuation_decay": 0.50,
            "directional_consensus_power": 2
        },
        "safety_policy": {
            "objective": "Section 7 worst-domain objective J(f)",
            "selected_coverage_pct": 10.0,
            "correction_cap": 0.150,
            "active_count_dev": 118,
            "worst_10pct_domain_delta_sse": 0.0000
        },
        "holdout_battery": {
            "random_complex_holdouts": 500,
            "adversarial_regime_holdouts": 500,
            "homology_holdout_status": "PASSED_ALL_6",
            "placebo_controls_status": "PASSED_ALL_10",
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
    
    out_path = "results/stage62/STAGE62_FROZEN_CONFIG.json"
    with open(out_path, "w") as f:
        json.dump(config, f, indent=2)
        
    print(f"Configuration frozen and saved to {out_path}")
    print(f"  Config SHA-256: {config_hash}")
    print(f"  BENCHMARK_ACCESS_ALLOWED: True (Sealed benchmark unlocked for Step 33 single evaluation)")

if __name__ == "__main__":
    main()
