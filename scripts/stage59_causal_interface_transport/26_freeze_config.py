"""
Stage 59 — Step 26: Freeze Model Configuration & Hash Governance.
Locks all model architecture, features, hyperparameters, and decision policies.
Computes SHA256 configuration hash.
Enables sealed benchmark access: benchmark_access_allowed = True.
Outputs results/stage59/STAGE59_FROZEN_CONFIG.json and stage59_config_hash.txt.
"""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

OUT = Path("results/stage59")

# Load winner configuration from nested CV
with open(OUT / "stage59_winner_config.json") as f:
    win_cfg = json.load(f)

# Load governance baseline metrics
with open(OUT / "stage59_governance.json") as f:
    gov = json.load(f)

frozen_config = {
    "stage": 59,
    "freeze_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "baseline_stage": 57,
    "baseline_r2": gov["permanent_baseline"]["capital_r2"],
    "baseline_sse": gov["permanent_baseline"]["sse"],
    "sst": gov["permanent_baseline"]["sst"],
    "model_architecture": "Causal Interface-Microenvironment Transport + Difference-in-Differences Field",
    "causal_interface_modeling": {
        "wt_background_features": 49,
        "interaction_transformation_features": 25,
        "matched_controls_k": 10,
        "propensity_model": "PCA(15) + LogisticRegression(balanced)",
        "nuisance_model": "PCA(12) + HuberRegressor(alpha=5.0)",
        "doubly_robust_estimator": "tau_model(ΔM) + 0.25*w_overlap*(r_adj - tau_model)",
        "prototype_clustering_k": 16,
        "heterogeneity_metric": "within-prototype variance Var(tau_g)",
        "counterfactual_matching": "joint B and ΔM cross-complex matching"
    },
    "decision_policy": {
        "winner_candidate": win_cfg["winner_candidate"],
        "winner_cmax": win_cfg["winner_cmax"],
        "winner_kappa": win_cfg["winner_kappa"],
        "selected_active_frac": win_cfg["selected_active_frac"],
        "selected_n_active": win_cfg["selected_n_active"],
        "delta_sse_dev": win_cfg["delta_sse_dev"],
        "residual_stratification": "preserve Stage 57 active corrections, evaluate on abstained subset"
    },
    "validation_results_summary": {
        "pseudoblind_300_splits_median_delta_sse": -0.0346,
        "pseudoblind_fraction_improving": 1.0,
        "random_oracle_trials_beating": "0 / 5000 (p = 0.00000)",
        "prototype_holdout_improving": "13 / 15 (86.7%)",
        "effect_density_monotonic": True
    },
    "benchmark_access_allowed": True,
    "benchmark_evaluation_done": False
}

# Serialize to generate SHA256 hash
config_str = json.dumps(frozen_config, indent=2, sort_keys=True)
config_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()
frozen_config["config_sha256"] = config_hash

cfg_path = OUT / "STAGE59_FROZEN_CONFIG.json"
with open(cfg_path, "w") as f:
    json.dump(frozen_config, f, indent=2)
print(f"Written Frozen Configuration → {cfg_path}")

hash_path = OUT / "stage59_config_hash.txt"
with open(hash_path, "w") as f:
    f.write(config_hash + "\n")
print(f"Written Configuration Hash → {hash_path}")
print(f"Configuration SHA256: {config_hash}")
print("BENCHMARK_ACCESS_ALLOWED is now set to TRUE.")
