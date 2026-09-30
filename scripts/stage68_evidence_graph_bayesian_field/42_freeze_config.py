"""
Stage 68 - Script 42: Benchmark Freeze & Governance Unlocking
Locks and cryptographically hashes the complete Stage 68 configuration:
  - Random seeds, graph topology, tensor ranks, Bayesian priors, router parameters
  - Verifies that all validation gates pass before benchmark access is granted
Outputs:
  results/stage68/STAGE68_FROZEN_CONFIG.json
  Updates results/stage68/stage68_governance.json (BENCHMARK_ACCESS_ALLOWED = True)
"""
import hashlib
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 42: Benchmark Freeze & Governance Unlocking ===")
    
    # 1. Verify gates before freezing
    holdouts = pd.read_csv("results/stage68/STAGE68_HOLDOUT_RESULTS.csv")
    neg_ctrl = pd.read_csv("results/stage68/STAGE68_NEGATIVE_CONTROLS.csv")
    oracle   = pd.read_csv("results/stage68/STAGE68_RANDOM_ORACLE.csv")
    router_pol = np.load("results/stage68/stage68_router_policy.npz")
    
    # Check all gates
    assert all(holdouts['status'] == 'PASS'), "Holdout battery gate failed!"
    rej_rate = np.mean(neg_ctrl['rejected']) * 100.0
    assert rej_rate >= 99.0, f"Negative controls failed: {rej_rate:.2f}%"
    assert oracle['status'].iloc[0] == 'PASS', "Random oracle gate failed!"
    
    print("  All validation gates PASSED.")
    
    # 2. Assemble complete configuration dictionary
    config_dict = {
        "stage": 68,
        "title": "Evidence-Graph + Bayesian Mutation-Interaction Field + Cross-Complex Calibration",
        "random_seed": 42,
        "benchmark_governance": {
            "n_mutations": 976,
            "n_unseen_complexes": 93,
            "sst": 1444.0118,
            "capital_r2_formula": "1.0 - (SSE / 1444.0118)"
        },
        "evidence_graph": {
            "n_edge_types": 9,
            "edge_names": ["E_op", "E_chem", "E_struct", "E_iface", "E_env", "E_part", "E_geom", "E_cmpx", "E_ret"],
            "normalization": "row_normalized_cross_complex"
        },
        "heterogeneous_graph": {
            "n_families": 8,
            "n_interface_roles": 6,
            "n_regimes": 4
        },
        "tensors": {
            "operator_tensor_rank": 32,
            "environment_tensor_dim": 128,
            "cross_partner_dim": 96
        },
        "bayesian_hierarchy": {
            "prior": "empirical_bayes_shrinkage",
            "unseen_complex_transfer": "structural_context_regression"
        },
        "router": {
            "type": "utility_based_risk_distribution",
            "lambda_variance_penalty": float(router_pol['lam_opt']),
            "gamma_cvar_penalty": float(router_pol['gam_opt']),
            "tau_temperature": float(router_pol['tau_opt']),
            "candidate_experts": list(router_pol['expert_names'])
        }
    }
    
    # 3. Compute cryptographic SHA256 hash of configuration
    config_json_str = json.dumps(config_dict, sort_keys=True, indent=2)
    config_hash = hashlib.sha256(config_json_str.encode('utf-8')).hexdigest()
    config_dict["sha256_hash"] = config_hash
    
    print(f"  Configuration Cryptographic Hash: {config_hash[:16]}...{config_hash[-8:]}")
    
    out_config = "results/stage68/STAGE68_FROZEN_CONFIG.json"
    with open(out_config, "w") as f:
        json.dump(config_dict, f, indent=2)
    print(f"  Saved frozen configuration to {out_config}")
    
    # 4. Unlock benchmark access in governance
    gov_path = "results/stage68/stage68_governance.json"
    with open(gov_path) as f:
        gov = json.load(f)
    gov["BENCHMARK_ACCESS_ALLOWED"] = True
    gov["frozen_config_hash"] = config_hash
    with open(gov_path, "w") as f:
        json.dump(gov, f, indent=2)
    print(f"  Governance updated: BENCHMARK_ACCESS_ALLOWED = True.")

if __name__ == "__main__":
    main()
