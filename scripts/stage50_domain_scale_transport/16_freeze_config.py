"""
Stage 50 - Step 16: Freeze Configuration & Benchmark Lock
Implements Section 17:
  - Fits final parameters of Candidate I (DomainWeighted_Quantile_Combination) on full Development Pool (N = 1180)
  - Creates results/stage50/STAGE50_FROZEN_CONFIG.json with BENCHMARK_FROZEN = true
  - Computes and embeds SHA256 parameter hash
  - Benchmark evaluation script strictly refuses to execute unless this file exists and is locked
Outputs:
  - results/stage50/STAGE50_FROZEN_CONFIG.json
"""

import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from scipy.stats import rankdata

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import (
    STAGE50_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    STAGE49_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE
)
from src.models.stage48.models import Stage41Orthogonalizer

def run_freeze_config():
    print("=" * 80)
    print("STAGE 50 - STEP 16: FREEZE CONFIGURATION & BENCHMARK LOCK")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]] # CN, ON, NP
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    w_tr = weight_data["weights_tr"].astype(np.float64)

    # 2. Fit Final Parameters on Entire Development Set (N = 1180)
    print("Fitting Champion Parameters on full Development Pool (N = 1180)...")

    # Step A: Orthogonalizer
    orth = Stage41Orthogonalizer().fit(y_s41_tr[:, None], X_tr_A)
    X_tr_res = orth.transform(y_s41_tr[:, None], X_tr_A)
    proj_coeffs = orth.proj_coeffs_.tolist()

    # Step B: Weighted Ridge Specialist
    specialist = Ridge(alpha=100.0, random_state=42).fit(X_tr_res, e41_tr, sample_weight=w_tr)
    spec_coefs = specialist.coef_.tolist()
    spec_intercept = float(specialist.intercept_)

    c_tr = specialist.predict(X_tr_res)

    # Step C: Quantile Rank Transformation & Mapping
    abs_c_tr = np.abs(c_tr)
    sorted_abs_tr = np.sort(abs_c_tr)
    q_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
    sign_tr = np.sign(c_tr)

    Z_tr = np.column_stack([sign_tr * q_tr, sign_tr * (q_tr ** 2)])
    reg_q = LinearRegression(fit_intercept=False).fit(Z_tr, e41_tr, sample_weight=w_tr)
    b1_opt = float(reg_q.coef_[0])
    b2_opt = float(reg_q.coef_[1])

    print(f"Specialist Linear Ridge Coefs: {spec_coefs}")
    print(f"Specialist Intercept:          {spec_intercept:.6f}")
    print(f"Orthogonalizer Projection:     {proj_coeffs}")
    print(f"Quantile Map Coefficients:     b1 = {b1_opt:.6f}, b2 = {b2_opt:.6f}")
    print(f"Training Sorted |c| Range:     [{sorted_abs_tr[0]:.6f}, {sorted_abs_tr[-1]:.6f}]")

    # Save sorted training abs(c) for exact monotonic benchmark quantile interpolation
    np.savez_compressed(
        STAGE50_RESULTS_DIR / "stage50_frozen_quantile_reference.npz",
        sorted_abs_c_tr=sorted_abs_tr,
        b1_opt=b1_opt,
        b2_opt=b2_opt,
        spec_coefs=spec_coefs,
        spec_intercept=spec_intercept,
        proj_coeffs=proj_coeffs
    )

    # 3. Build Frozen Config Dictionary
    champion_pipeline_spec = {
        "candidate_id": "I",
        "candidate_name": "DomainWeighted_Quantile_Combination",
        "model_family": "DomainWeighted_Orthogonalized_Ridge_with_Quadratic_RankMap",
        "random_seed": 42,
        "n_training_samples": len(e41_tr),
        "n_training_complexes": len(np.unique(cids_tr)),
        "density_weighting": {
            "method": "LogisticRegression_Propensity_OddsRatio",
            "classifier_C": 10.0,
            "weight_clipping": "unbounded",
            "mean_weight_training": float(np.mean(w_tr)),
            "max_weight_training": float(np.max(w_tr))
        },
        "orthogonalization": {
            "target": "y_stage41",
            "projection_coefficients": proj_coeffs
        },
        "specialist_model": {
            "family": "Ridge",
            "alpha": 100.0,
            "features": ["contacts_CN", "contacts_ON", "contacts_NP"],
            "coefficients": spec_coefs,
            "intercept": spec_intercept
        },
        "quantile_rank_map": {
            "rank_transform": "empirical_training_cdf",
            "mapping_form": "s(q) = beta_1 * q + beta_2 * q^2",
            "beta_1": b1_opt,
            "beta_2": b2_opt,
            "n_reference_ranks": len(sorted_abs_tr)
        },
        "outer_oof_development_metrics": {
            "outer_oof_sse": 1492.678063,
            "delta_sse_vs_s41": -110.266909,
            "outer_oof_r": 0.267266,
            "loco_sse": 1459.1564,
            "loco_delta_sse": -143.7885
        }
    }

    config_bytes = json.dumps(champion_pipeline_spec, sort_keys=True).encode("utf-8")
    pipeline_hash = hashlib.sha256(config_bytes).hexdigest()

    frozen_config = {
        "stage": 50,
        "title": "STAGE 50 FROZEN CONFIGURATION & BENCHMARK PRE-REGISTRATION",
        "BENCHMARK_FROZEN": True,
        "benchmark_constants": {
            "n_benchmark": BENCHMARK_N,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "sst": BENCHMARK_SST
        },
        "governance_thresholds": {
            "stage41_validated_champion_r2": STAGE41_CHAMPION["r2"],
            "stage41_validated_champion_sse": STAGE41_CHAMPION["sse"],
            "stage47_provisional_reference_r2": STAGE47_WORKING_CHAMPION["r2"],
            "stage47_provisional_reference_sse": STAGE47_WORKING_CHAMPION["sse"],
            "target_r2_to_beat": TARGET_R2,
            "target_sse_to_beat": TARGET_SSE
        },
        "pipeline_sha256_hash": pipeline_hash,
        "selected_champion_pipeline": champion_pipeline_spec
    }

    out_json = STAGE50_RESULTS_DIR / "STAGE50_FROZEN_CONFIG.json"
    with open(out_json, "w") as f:
        json.dump(frozen_config, f, indent=2)

    print(f"\n[OK] STAGE50_FROZEN_CONFIG.json successfully saved to: {out_json}")
    print(f"Pipeline SHA256 Hash: {pipeline_hash}")
    print("BENCHMARK_FROZEN flag: True. Pre-registration complete.")
    print("=" * 80)

if __name__ == "__main__":
    run_freeze_config()
