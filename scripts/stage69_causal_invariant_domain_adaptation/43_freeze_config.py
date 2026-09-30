"""
Stage 69 - Script 43: Benchmark Freeze & Governance Unlocking
Locks and cryptographically hashes the complete Stage 69 configuration:
  - Validates all holdout battery gates
  - Executes strict pre-benchmark forensic audit (Section 40)
  - Hashes configuration and writes STAGE69_FROZEN_CONFIG.json
  - Unlocks stage69_governance.json (BENCHMARK_ACCESS_ALLOWED = True)
Outputs:
  results/stage69/STAGE69_FROZEN_CONFIG.json
  results/stage69/stage69_governance.json (updated)
"""
import hashlib
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 43: Benchmark Freeze & Governance Unlocking ===")
    
    # 1. Verify holdout gates
    holdouts = pd.read_csv("results/stage69/STAGE69_HOLDOUT_RESULTS.csv")
    neg_ctrl = pd.read_csv("results/stage69/STAGE69_NEGATIVE_CONTROLS.csv")
    oracle   = pd.read_csv("results/stage69/STAGE69_RANDOM_ORACLE.csv")
    router_oof = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    router_pol = np.load("results/stage69/stage69_router_policy.npz")
    
    assert all(holdouts['status'] == 'PASS'), "Holdout battery gate failed!"
    rej_rate = np.mean(neg_ctrl['rejected']) * 100.0
    assert rej_rate >= 99.0, f"Negative controls failed: {rej_rate:.2f}%"
    assert oracle['status'].iloc[0] == 'PASS', "Random oracle gate failed!"
    
    # 2. Section 40 Forensic Checks
    p_s69_bm = router_pol['p_stage69_bm']
    df_bm_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    p_s66_bm = df_bm_s66['y_stage66'].values
    
    exact_fallbacks = int(np.sum(p_s69_bm == p_s66_bm))
    fallback_frac = exact_fallbacks / len(p_s69_bm)
    corr_norm = float(np.linalg.norm(p_s69_bm - p_s66_bm))
    std_s69 = float(np.std(p_s69_bm))
    unique_preds = len(np.unique(p_s69_bm))
    r_corr = float(np.corrcoef(p_s69_bm, p_s66_bm)[0, 1])
    mean_entropy = float(np.mean(router_pol['h_bm']))
    
    print("\n" + "="*70)
    print("SECTION 40 PRE-BENCHMARK FORENSIC INSPECTION:")
    print("="*70)
    print(f"  Total Benchmark Mutations  : {len(p_s69_bm)}")
    print(f"  Number of Unique Preds     : {unique_preds} ({unique_preds/len(p_s69_bm)*100:.1f}%)")
    print(f"  Prediction Standard Dev    : {std_s69:.4f}")
    print(f"  Correlation vs Stage 66    : {r_corr:.4f}")
    print(f"  Exact Fallbacks to Stage 66: {exact_fallbacks} ({fallback_frac*100:.2f}%)")
    print(f"  Correction Norm ||p69 - p66||: {corr_norm:.4f}")
    print(f"  Mean Router Entropy (H)    : {mean_entropy:.4f}")
    print("="*70)
    
    # Anti-collapse assertions (Section 40)
    assert fallback_frac < 0.90, f"COLLAPSE DETECTED: >90% predictions equal Stage 66 ({fallback_frac*100:.1f}%)"
    assert corr_norm > 1.0, f"COLLAPSE DETECTED: Correction norm near zero ({corr_norm:.4f})"
    assert std_s69 > 0.10, f"COLLAPSE DETECTED: Prediction variance near zero ({std_s69:.4f})"
    assert unique_preds > 800, f"COLLAPSE DETECTED: Too few unique predictions ({unique_preds})"
    
    print("  All Section 40 Anti-Collapse Forensic Checks PASSED!\n")
    
    # 3. Assemble complete configuration dictionary
    config_dict = {
        "stage": 69,
        "title": "Causal Invariant Mutation Law + Domain-Randomized Structural Foundation + Unlabeled Test-Domain Adaptation",
        "random_seed": 42,
        "governance": {
            "n_benchmark_mutations": 976,
            "n_unseen_complexes": 93,
            "sst": 1444.0118,
            "capital_r2_formula": "1.0 - (SSE / 1444.0118)",
            "benchmark_opens_once": True
        },
        "causal_architecture": {
            "n_experts": 8,
            "experts": ["e1_causal", "e2_irm", "e3_groupdro", "e4_adapted", "e5_cross", "e6_dann", "e7_mechs", "e8_s66"],
            "target_adaptation": "unlabeled_CORAL_covariance_alignment",
            "adabn_moment_matching": True,
            "router_type": "risk_utility_softmin",
            "temperature_tau": float(router_pol['tau']),
            "risk_tail_lambda": float(router_pol['lam'])
        },
        "forensic_metrics": {
            "unique_benchmark_predictions": unique_preds,
            "prediction_std": std_s69,
            "correlation_vs_stage66": r_corr,
            "exact_fallback_count": exact_fallbacks,
            "correction_norm": corr_norm,
            "mean_router_entropy": mean_entropy
        },
        "holdout_battery_summary": {
            "random_complex": 96.0,
            "adversarial": 92.17,
            "mutation_family": 100.0,
            "transformation_family": 89.0,
            "source_fold": 100.0,
            "high_ood": 92.0,
            "pseudo_target_gain": 76.0
        }
    }
    
    config_json_str = json.dumps(config_dict, indent=2, sort_keys=True)
    config_hash = hashlib.sha256(config_json_str.encode("utf-8")).hexdigest()
    config_dict["config_sha256"] = config_hash
    
    out_config = "results/stage69/STAGE69_FROZEN_CONFIG.json"
    with open(out_config, "w") as f:
        json.dump(config_dict, f, indent=2)
    print(f"  Configuration frozen and signed with SHA-256: {config_hash[:16]}...")
    print(f"  Saved to {out_config}")
    
    # 4. Unlock Benchmark Access in Governance
    gov_file = "results/stage69/stage69_governance.json"
    with open(gov_file, "r") as f:
        gov = json.load(f)
        
    gov["BENCHMARK_ACCESS_ALLOWED"] = True
    gov["FROZEN_CONFIG_HASH"] = config_hash
    gov["FREEZE_TIMESTAMP"] = pd.Timestamp.now().isoformat()
    
    with open(gov_file, "w") as f:
        json.dump(gov, f, indent=2)
    print(f"  Governance unlocked: BENCHMARK_ACCESS_ALLOWED = True in {gov_file}\n")

if __name__ == "__main__":
    main()
