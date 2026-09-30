"""
Stage 53 - Step 20: Pre-Registration & Frozen Configuration
Records exact feature set, normalization, neighbour metric, k, weighting,
consensus rule, trust gate, Cmax, candidate winner, and random seeds.
Hashes the config with SHA-256 and sets BENCHMARK_FROZEN = true.
Produces results/stage53/STAGE53_FROZEN_CONFIG.json.
"""

import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, BENCHMARK_N, BENCHMARK_N_COMPLEXES


def run_freeze_config():
    print("=" * 80)
    print("STAGE 53 - STEP 20: PRE-REGISTRATION & FROZEN CONFIGURATION")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    winner_data = np.load(STAGE53_RESULTS_DIR / "stage53_winner_dev_predictions.npz", allow_pickle=True)
    winner_name = str(winner_data["winner_name"])
    best_cmax = float(winner_data["best_cmax"])
    best_lambda = float(winner_data["best_lambda"])
    test_a_pass = bool(winner_data["test_a_pass"])
    test_c_pass = bool(winner_data["test_c_pass"])

    df_pseudo = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_pseudoblind_results.csv")
    test_b_pass = bool(np.median(df_pseudo["delta_sse"]) < 0.0)

    # Feature sets
    sig_data = np.load(STAGE53_RESULTS_DIR / "stage53_mutation_signatures.npz", allow_pickle=True)
    chem_names = list(sig_data["chem_names"])
    geom_names = list(sig_data["geom_names"])
    mech_names = list(sig_data["mech_names"])

    config = {
        "stage": "Stage 53",
        "title": "Cross-Complex Counterfactual Residual Manifold + Trust-Region Transport",
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "governance": {
            "permanent_validated_champion": "Stage 41 (R2=0.278143, SSE=1042.3707)",
            "working_provisional_champion": "Stage 47 (R2=0.280716, SSE=1038.6539)",
            "target_to_beat": "R2 > 0.280716 and SSE < 1038.6539",
            "benchmark_n": BENCHMARK_N,
            "benchmark_complexes": BENCHMARK_N_COMPLEXES,
            "benchmark_sst": 1444.0118,
            "benchmark_frozen": True
        },
        "critical_development_tests": {
            "test_a_outer_cv_dsse_negative": test_a_pass,
            "test_b_pseudoblind_median_dsse_negative": test_b_pass,
            "test_c_correction_stability": test_c_pass,
            "all_tests_passed": test_a_pass and test_b_pass and test_c_pass
        },
        "winning_candidate": {
            "name": winner_name,
            "best_cmax": best_cmax,
            "best_lambda": best_lambda,
            "anchor_model": "Stage 47 (frozen)",
            "cross_complex_restriction": "cids_train != target_cid (MANDATORY)",
            "neighbour_metric": "Standardized Euclidean distance with inverse distance weighting (w_j = 1 / (d_j + 1e-4))",
            "k_neighbours": 5,
            "consensus_rule": "median(C_chem, C_geom, C_mech, C_pca)",
            "trust_gate_formulation": "G(x) = (A_mean^2) * (N_agree >= 3) * G_fold * exp(-min_dist / 5.0) * G_ood",
            "ood_support_quantile": 0.95,
        },
        "feature_signatures": {
            "chemistry_features": chem_names,
            "geometry_features": geom_names,
            "mechanism_features": mech_names,
            "pca_components": 6,
            "pca_scope": "strictly fitted within training fold"
        },
        "random_seeds": {
            "pseudoblind_seed": 53017,
            "negative_control_seed": 53019,
            "bootstrap_seed": 53022
        }
    }

    # Compute deterministic hash
    config_str = json.dumps(config, indent=2, sort_keys=True)
    config_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()
    config["config_sha256"] = config_hash

    out_json = STAGE53_RESULTS_DIR / "STAGE53_FROZEN_CONFIG.json"
    with open(out_json, "w") as f:
        json.dump(config, f, indent=2)

    print(f"  [SAVED] {out_json}")
    print(f"  Winning Candidate:  {winner_name}")
    print(f"  All Dev Tests Pass: {config['critical_development_tests']['all_tests_passed']}")
    print(f"  Config SHA-256:     {config_hash}")
    print(f"  BENCHMARK_FROZEN =  True")
    print("=" * 80)


if __name__ == "__main__":
    run_freeze_config()
