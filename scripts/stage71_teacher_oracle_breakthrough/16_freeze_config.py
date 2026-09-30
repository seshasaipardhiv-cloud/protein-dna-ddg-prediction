"""
Stage 71 - Script 16: Parameter Freeze & Governance Sealing
Freezes all Stage 71 configuration parameters, weights, and component hashes:
  - Winning multi-system configuration
  - Selected physical error features and candidate experts
  - Optimal gating parameters and adaptive bounds
  - CORAL domain adaptation parameters
  - Cryptographic SHA-256 hashes of all development artifacts
Unlocks governance for the single official benchmark evaluation.
Outputs:
  results/stage71/STAGE71_FROZEN_CONFIG.json
  results/stage71/stage71_governance.json (updated to BENCHMARK_ACCESS_ALLOWED: True)
"""
import hashlib
import json
import os
import pandas as pd

def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()

def main():
    print("=== Stage 71 - Step 16: Parameter Freeze & Governance Sealing ===")
    
    with open("results/stage71/stage71_combination_winner.json") as f:
        winner = json.load(f)
    win_cfg = winner['winning_configuration']
    
    with open("results/stage71/stage71_axis_f_metrics.json") as f:
        gate_metrics = json.load(f)
    best_alpha = gate_metrics['best_alpha']
    
    dev_artifacts = [
        "results/stage71/stage71_governance.json",
        "results/stage71/stage70_forensic_audit.json",
        "results/stage71/stage71_full_registry.csv",
        "results/stage71/STAGE71_RESIDUAL_PREDICTIONS.csv",
        "results/stage71/STAGE71_ORACLE_ADVANTAGE.csv",
        "results/stage71/STAGE71_LOW_RANK_BASIS.csv",
        "results/stage71/STAGE71_EXPERT_CORRECTION_MATRIX.csv",
        "results/stage71/stage71_environment_holdouts.csv",
        "results/stage71/STAGE71_DOMAIN_ADAPTATION.csv",
        "results/stage71/stage71_coral_adapter.npz",
        "results/stage71/STAGE71_GATE_ANALYSIS.csv",
        "results/stage71/stage71_counterfactual_check.csv",
        "results/stage71/STAGE71_COMPONENT_ABLATION.csv",
        "results/stage71/STAGE71_OOF_PREDICTIONS.csv",
        "results/stage71/stage71_anti_collapse_audit.json",
        "results/stage71/STAGE71_HOLDOUT_RESULTS.csv",
        "results/stage71/STAGE71_RANDOM_ORACLE.csv",
        "results/stage71/STAGE71_NEGATIVE_CONTROLS.csv"
    ]
    
    hashes = {}
    for art in dev_artifacts:
        h = compute_sha256(art)
        if h:
            hashes[art] = h
            
    frozen_config = {
        "stage": 71,
        "title": "Teacher-Anchored Oracle Distillation + Residual Error Geometry",
        "timestamp": pd.Timestamp.now().isoformat(),
        "winning_configuration": win_cfg,
        "winning_oof_sse": winner['winning_oof_sse'],
        "delta_sse_vs_s66_oof": winner['delta_sse_vs_s66'],
        "fixed_random_seed": 42,
        "hyperparameters": {
            "best_alpha_gate": best_alpha,
            "adaptive_bound_formula": "min(0.4, 0.2 + 0.2 * g_i)",
            "coral_regularization": 0.01,
            "ridge_alpha_range": [10.0, 10000.0],
            "n_physical_features": 24,
            "n_candidate_experts": 15
        },
        "artifact_hashes": hashes,
        "status": "FROZEN_AND_SEALED"
    }
    
    frozen_file = "results/stage71/STAGE71_FROZEN_CONFIG.json"
    with open(frozen_file, "w") as f:
        json.dump(frozen_config, f, indent=2)
    print(f"  Saved frozen configuration: {frozen_file}")
    
    # Unlock governance for benchmark evaluation
    with open("results/stage71/stage71_governance.json", "r") as f:
        gov = json.load(f)
    gov["BENCHMARK_ACCESS_ALLOWED"] = True
    gov["frozen_config_sha256"] = compute_sha256(frozen_file)
    with open("results/stage71/stage71_governance.json", "w") as f:
        json.dump(gov, f, indent=2)
    print("  Governance updated: BENCHMARK_ACCESS_ALLOWED = True (Single evaluation authorized)")

if __name__ == "__main__":
    main()
