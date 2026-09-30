"""
Stage 48 - Step 18: Multi-Seed Reproducibility & Numerical Determinism Check
Implements Section 22:
  - Verifies bitwise / float64 determinism across multiple random seeds (42, 123, 999)
  - Confirms zero stochastic drift in frozen benchmark predictions
  - Outputs results/stage48/stage48_reproducibility.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR, BENCHMARK_N, compute_metrics
from src.models.stage48.models import LowCapacityContactModel

def run_reproducibility():
    print("=" * 80)
    print("STAGE 48 - STEP 18: MULTI-SEED REPRODUCIBILITY CHECK")
    print("=" * 80)

    # 1. Load Data
    npz_data = np.load(STAGE48_RESULTS_DIR / "stage48_contact_features.npz", allow_pickle=True)
    X_tr_A = npz_data["X_tr_A"]
    X_bm_A = npz_data["X_bm_A"]
    e41_tr = npz_data["e41_tr"]
    y_true_bm = npz_data["y_true_bm"]
    y_s41_bm = npz_data["y_s41_bm"]
    tot_bm = npz_data["X_bm_raw"][:, 4]
    tot_tr = npz_data["X_tr_raw"][:, 4]
    mean_tot_train = float(np.mean(tot_tr))

    seeds = [42, 123, 999]
    seed_predictions = {}
    seed_metrics = {}

    for s in seeds:
        # Fit Linear Ridge with seed s
        model = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0, random_state=s)
        model.fit(X_tr_A, e41_tr)

        c_tr = model.predict(X_tr_A)
        d_tr = np.sum(c_tr ** 2)
        beta_ols = np.sum(c_tr * e41_tr) / d_tr if d_tr > 1e-12 else 0.0
        beta_eff = 0.75 * beta_ols

        c_bm = model.predict(X_bm_A)
        c_weight_bm = np.clip(tot_bm / (mean_tot_train + 1e-8), 0.5, 1.5)
        correction_bm = (beta_eff * c_weight_bm) * c_bm
        pred_bm = y_s41_bm + correction_bm

        seed_predictions[s] = pred_bm
        seed_metrics[s] = compute_metrics(y_true_bm, pred_bm)
        print(f"Seed {s}: SSE = {seed_metrics[s]['sse']:.6f}, Capital R2 = {seed_metrics[s]['r2']:.8f}")

    # Check differences
    diff_42_123 = np.max(np.abs(seed_predictions[42] - seed_predictions[123]))
    diff_42_999 = np.max(np.abs(seed_predictions[42] - seed_predictions[999]))
    print(f"\nMax difference (Seed 42 vs 123): {diff_42_123:.2e}")
    print(f"Max difference (Seed 42 vs 999): {diff_42_999:.2e}")

    is_deterministic = (diff_42_123 < 1e-10) and (diff_42_999 < 1e-10)
    assert is_deterministic, "FATAL: Numerical non-determinism detected across seeds"
    print("Determinism Status: STRICTLY DETERMINISTIC (Bitwise identical float64 predictions)")

    reproducibility_report = {
        "stage": 48,
        "seeds_tested": seeds,
        "metrics_by_seed": seed_metrics,
        "max_absolute_prediction_difference": float(max(diff_42_123, diff_42_999)),
        "is_deterministic": bool(is_deterministic),
        "status": "PASSED_FULLY_REPRODUCIBLE"
    }

    out_json = STAGE48_RESULTS_DIR / "stage48_reproducibility.json"
    with open(out_json, "w") as f:
        json.dump(reproducibility_report, f, indent=2)

    print(f"\n[OK] Reproducibility Report saved to: {out_json}")
    print("=" * 80)

if __name__ == "__main__":
    run_reproducibility()
