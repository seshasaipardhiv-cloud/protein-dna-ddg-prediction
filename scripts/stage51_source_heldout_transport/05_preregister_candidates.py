"""
Stage 51 - Step 05: Pre-Register Candidate Transport Operators
Formally pre-registers all transport operator candidates BEFORE any CV.

Candidates are designed to answer the core Stage 51 question:
    "Can a transport rule learned from repeated source-held-out experiments
     generalize to a completely untouched benchmark?"

Candidate design principles:
  - Each candidate uses only training-source data to fit parameters
  - Each candidate is evaluated on the held-out source pseudo-benchmark
  - No candidate uses benchmark data for selection
  - Amplitude must be selected from dev-CV only

Pre-registered candidates:
  A. Stage 41 baseline (permanent reference, no contact transport)
  B. Sign-only transport: y = y41 + beta * sign(c), beta from source-CV
  C. Clipped linear transport: y = y41 + clip(beta * c, -alpha, alpha), from source-CV
  D. Isotonic regression calibration of c on training, applied to held-out
  E. Rank-normalized transport: y = y41 + gamma * rank(c)/N * sign(c), gamma from CV
  F. Median-amplitude transport: beta = median(e41) / median(|c|) from training portion
  G. Robust regression transport: Huber-loss fitted beta on training portion
  H. Stage 47 style (quadratic ridge): apply Stage47 parameters directly
  I. Meta-ensemble: majority-vote on sign with conservative amplitude floor

Outputs:
  - results/stage51/stage51_candidate_preregistration.json
"""

import sys
import json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR, TARGET_R2, TARGET_SSE


def run_preregister_candidates():
    print("=" * 80)
    print("STAGE 51 - STEP 05: PRE-REGISTER CANDIDATE TRANSPORT OPERATORS")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    candidates = [
        {
            "id": "A",
            "name": "Stage41_Baseline",
            "description": (
                "Permanent Stage 41 validated zero-shot baseline. "
                "No contact transport applied. y = y41."
            ),
            "contact_transport": False,
            "amplitude_selection": "none",
            "implementation": "y_pred = y41"
        },
        {
            "id": "B",
            "name": "Sign_Only_Transport",
            "description": (
                "Sign-only transport with scalar amplitude selected by source-held-out CV. "
                "y = y41 + beta * sign(c). "
                "beta is chosen from [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] "
                "by minimizing mean-held-out-source SSE across LOSO folds. "
                "This tests if the direction of correction is consistently useful "
                "even when amplitude is highly uncertain."
            ),
            "contact_transport": True,
            "amplitude_selection": "grid_search_loso",
            "beta_grid": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
            "implementation": "y_pred = y41 + beta * np.sign(c)"
        },
        {
            "id": "C",
            "name": "Clipped_Linear_Transport",
            "description": (
                "Clipped linear: y = y41 + clip(beta * c, -clip_val, clip_val). "
                "beta grid: [0.05, 0.10, 0.15, 0.20, 0.25]. "
                "clip_val grid: [0.5, 1.0, 1.5]. "
                "Both selected jointly by minimizing LOSO mean SSE."
            ),
            "contact_transport": True,
            "amplitude_selection": "grid_search_loso",
            "beta_grid": [0.05, 0.10, 0.15, 0.20, 0.25],
            "clip_grid": [0.5, 1.0, 1.5],
            "implementation": "y_pred = y41 + np.clip(beta * c, -clip_val, clip_val)"
        },
        {
            "id": "D",
            "name": "Isotonic_Calibrated_Transport",
            "description": (
                "Isotonic regression calibration of raw contact signal c. "
                "For each LOSO fold: fit IsotonicRegression(c_tr, e41_tr), "
                "predict calibrated correction on held-out source. "
                "Tests whether shape of correction can be learned without amplitude assumption."
            ),
            "contact_transport": True,
            "amplitude_selection": "isotonic_regression",
            "implementation": "c_cal = isotonic.predict(c); y_pred = y41 + c_cal"
        },
        {
            "id": "E",
            "name": "Rank_Normalized_Transport",
            "description": (
                "Rank-normalized: y = y41 + gamma * (rank(|c|)/N) * sign(c). "
                "gamma selected from [0.1, 0.2, 0.3, 0.5, 0.7, 1.0] by LOSO SSE. "
                "Decouples rank information from raw amplitude scale."
            ),
            "contact_transport": True,
            "amplitude_selection": "grid_search_loso",
            "gamma_grid": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
            "implementation": "y_pred = y41 + gamma * rank(abs(c))/N * sign(c)"
        },
        {
            "id": "F",
            "name": "Median_Amplitude_Transport",
            "description": (
                "Median-amplitude: beta = median(e41_tr) / median(|c_tr|) per LOSO fold. "
                "This sets amplitude from training residuals rather than a fixed grid. "
                "y = y41 + beta * c. "
                "No external grid — purely derived from training portion of each fold."
            ),
            "contact_transport": True,
            "amplitude_selection": "median_ratio",
            "implementation": "beta = median(e41_tr) / median(abs(c_tr)); y_pred = y41 + beta * c"
        },
        {
            "id": "G",
            "name": "Robust_Huber_Transport",
            "description": (
                "Huber-loss regression of c -> e41 fit on each LOSO training portion. "
                "beta_huber found by HuberRegressor(epsilon=1.35). "
                "Robust to outlier residuals which may be source-specific. "
                "y = y41 + beta_huber * c."
            ),
            "contact_transport": True,
            "amplitude_selection": "huber_regression",
            "implementation": "beta_huber = HuberRegressor().fit(c_tr, e41_tr).coef_[0]; y_pred = y41 + beta_huber * c"
        },
        {
            "id": "H",
            "name": "Stage47_Direct_Application",
            "description": (
                "Direct application of Stage 47 frozen parameters (quadratic specialist) "
                "without re-fitting. Tests whether the Stage 47 operator generalizes "
                "across source-held-out pseudo-benchmarks as it did on the frozen benchmark. "
                "Loaded from results/stage47/STAGE47_FROZEN_CONFIG.json."
            ),
            "contact_transport": True,
            "amplitude_selection": "frozen_stage47",
            "implementation": "Use Stage47 frozen contact_coefficients directly"
        },
        {
            "id": "I",
            "name": "Conservative_Sign_Shrinkage",
            "description": (
                "Conservative shrinkage: applies sign-only correction only when the "
                "LOSO CV evidence is strongly consistent (>70% of LOSO folds agree the "
                "correction reduces SSE). Otherwise falls back to Stage 41 baseline. "
                "beta = 0.10 fixed (smallest non-trivial amplitude from grid). "
                "Designed to be safe rather than aggressive."
            ),
            "contact_transport": True,
            "amplitude_selection": "consistency_gated",
            "beta_fixed": 0.10,
            "consistency_threshold": 0.70,
            "implementation": (
                "if fraction_improving_folds > threshold: y_pred = y41 + 0.10 * sign(c) "
                "else: y_pred = y41"
            )
        }
    ]

    preregistration = {
        "stage": 51,
        "preregistration_timestamp": datetime.utcnow().isoformat() + "Z",
        "scientific_question": (
            "Can a transport operator learned entirely from source-held-out experiments "
            "in the development pool generalize to the completely unseen frozen benchmark?"
        ),
        "target_benchmark": {
            "r2_to_beat": TARGET_R2,
            "sse_to_beat": TARGET_SSE,
            "description": "Stage 47 provisional working champion"
        },
        "selection_protocol": (
            "Candidate winner is chosen by mean LOSO-SSE across all valid "
            "leave-one-source-out folds. The winner is frozen BEFORE any benchmark access. "
            "If no candidate improves over Stage 41 baseline in LOSO-SSE, Stage 51 "
            "returns NO_IMPROVEMENT without touching the benchmark."
        ),
        "stopping_rule": (
            "If the best LOSO candidate does not beat Stage 41 baseline LOSO-SSE by at "
            "least 0.5%, Stage 51 is declared NO_IMPROVEMENT and the benchmark is NOT "
            "evaluated. This prevents spurious benchmark evaluation."
        ),
        "candidates": candidates,
        "total_candidates": len(candidates)
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_candidate_preregistration.json"
    with open(out_json, "w") as f:
        json.dump(preregistration, f, indent=2)

    print(f"Pre-registered {len(candidates)} candidate transport operators:")
    for c in candidates:
        print(f"  [{c['id']}] {c['name']}: {c['description'][:60]}...")
    print(f"\n[OK] Pre-registration saved to: {out_json}")
    print(f"\nStopping rule: candidate must beat Stage41 LOSO-SSE by >=0.5% to proceed to benchmark.")
    print("=" * 80)
    return preregistration


if __name__ == "__main__":
    run_preregister_candidates()
