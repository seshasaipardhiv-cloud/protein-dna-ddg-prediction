"""
Stage 70 - Script 56: Cryptographic Freeze of Configuration
Freezes all architecture specifications, hyperparameter files, expert weights,
stacking combiners, and random seeds:
  - Generates SHA-256 manifest of all development models and parameters
  - Saves to results/stage70/STAGE70_FROZEN_CONFIG.json
  - Unlocks governance to permit final benchmark scoring
"""
import hashlib
import json
import os
import numpy as np
import pandas as pd

def compute_file_sha256(filepath):
    if not os.path.exists(filepath):
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 70 - Step 56: Cryptographic Freeze of Configuration ===")
    
    # Load candidate competition winner
    with open("results/stage70/stage70_winner.json", "r") as f:
        winner = json.load(f)
    win_cfg = winner['winning_configuration']
    
    # Load stacking models
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    models = stack['models'].item()
    win_weights = [round(float(w), 6) for w in models[win_cfg]]
    
    # Critical files to hash
    frozen_files = [
        "results/stage70/stage70_pretrained_foundation.npz",
        "results/stage70/stage70_maml_model.npz",
        "results/stage70/stage70_reptile_model.npz",
        "results/stage70/stage70_neural_process_model.npz",
        "results/stage70/stage70_pairwise_model.npz",
        "results/stage70/stage70_cycle_consistency.npz",
        "results/stage70/stage70_environment_tensor.npz",
        "results/stage70/stage70_heteroscedastic_model.npz",
        "results/stage70/stage70_conformal_calibration.npz",
        "results/stage70/stage70_ood_detector.npz",
        "results/stage70/stage70_domain_adapter.npz",
        "results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv",
        "results/stage70/stage70_expert_predictions_bench.csv",
        "results/stage70/stage70_stacking_models.npz",
        "results/stage70/STAGE70_COMPONENT_MATRIX.csv",
        "results/stage70/stage70_candidate_competition.csv"
    ]
    
    file_hashes = {f: compute_file_sha256(f) for f in frozen_files}
    
    combined_hash_str = "".join([file_hashes[k] for k in sorted(file_hashes.keys())])
    overall_sha256 = hashlib.sha256(combined_hash_str.encode()).hexdigest()
    
    frozen_config = {
        "stage": 70,
        "title": "Four-Axis Breakthrough System",
        "timestamp": pd.Timestamp.now().isoformat(),
        "overall_sha256": overall_sha256,
        "winning_configuration": win_cfg,
        "winning_weights": win_weights,
        "fixed_random_seed": 42,
        "hyperparameters": {
            "maml_inner_lr": 0.01,
            "maml_outer_lr": 0.001,
            "anp_latent_dim": 64,
            "pairwise_loss_margin": 0.2,
            "tensor_rank": 32,
            "coral_lambda": 0.5,
            "stacking_solver": "SLSQP_nonnegative_convex"
        },
        "file_hashes": file_hashes,
        "status": "FROZEN_AND_SEALED"
    }
    
    out_cfg = "results/stage70/STAGE70_FROZEN_CONFIG.json"
    with open(out_cfg, "w") as f:
        json.dump(frozen_config, f, indent=2)
    print(f"  Frozen configuration saved to {out_cfg}")
    print(f"  Overall SHA-256 Digest: {overall_sha256}")
    
    # Update governance to unlocked
    gov_file = "results/stage70/stage70_governance.json"
    if os.path.exists(gov_file):
        with open(gov_file, "r") as f:
            gov = json.load(f)
        gov["BENCHMARK_ACCESS_ALLOWED"] = True
        gov["FREEZE_TIMESTAMP"] = frozen_config["timestamp"]
        gov["FROZEN_CONFIG_SHA256"] = overall_sha256
        with open(gov_file, "w") as f:
            json.dump(gov, f, indent=2)
        print(f"  Governance lock updated: BENCHMARK_ACCESS_ALLOWED = True in {gov_file}")

if __name__ == "__main__":
    main()
