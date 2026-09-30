"""
Stage 50 - Step 13: Leave-One-Complex-Out (LOCO) Cross-Validation
Implements Section 15:
  - Complete LOCO evaluation across all 258 complexes (N = 1180 mutations)
  - Zero target or complex leakage
  - Computes:
      * Overall LOCO SSE, Capital R2, MAE, RMSE, Pearson r
      * Number of complexes improved vs worsened
      * Complex-level clustered bootstrap (5000 replicates) 95% CI on Delta SSE
  - Outputs:
      * results/stage50/stage50_loco_summary.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from scipy.stats import rankdata

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N, compute_metrics
from src.models.stage48.models import Stage41Orthogonalizer

def run_loco():
    print("=" * 80)
    print("STAGE 50 - STEP 13: LEAVE-ONE-COMPLEX-OUT (LOCO) VALIDATION (258 COMPLEXES)")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_true_tr = feat_data["y_true_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    w_tr = weight_data["weights_tr"].astype(np.float64)

    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)
    print(f"Executing LOCO across {n_complexes} complexes...")

    loco_preds = np.zeros(len(e41_tr), dtype=np.float64)
    complex_delta_sses = []

    for i, cid in enumerate(u_cids):
        val_mask = (cids_tr == cid)
        tr_mask = ~val_mask

        X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
        X_f_val, y_f_val = X_tr_A[val_mask], e41_tr[val_mask]
        y_s41_f_tr = y_s41_tr[tr_mask]
        y_s41_f_val = y_s41_tr[val_mask]
        w_f_tr = w_tr[tr_mask]

        orth = Stage41Orthogonalizer().fit(y_s41_f_tr[:, None], X_f_tr)
        X_f_tr_res = orth.transform(y_s41_f_tr[:, None], X_f_tr)
        X_f_val_res = orth.transform(y_s41_f_val[:, None], X_f_val)

        spec = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr, sample_weight=w_f_tr)
        c_tr = spec.predict(X_f_tr_res)
        c_val = spec.predict(X_f_val_res)

        abs_c_tr = np.abs(c_tr)
        sorted_abs = np.sort(abs_c_tr)
        q_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
        q_val = np.searchsorted(sorted_abs, np.abs(c_val)) / len(sorted_abs)
        sign_tr = np.sign(c_tr)
        sign_val = np.sign(c_val)

        Z_tr = np.column_stack([sign_tr * q_tr, sign_tr * (q_tr ** 2)])
        Z_val = np.column_stack([sign_val * q_val, sign_val * (q_val ** 2)])

        reg = LinearRegression(fit_intercept=False).fit(Z_tr, y_f_tr, sample_weight=w_f_tr)
        corr_val = reg.predict(Z_val)

        loco_preds[val_mask] = corr_val

        sse_41_c = float(np.sum(y_f_val ** 2))
        sse_50_c = float(np.sum((y_f_val - corr_val) ** 2))
        complex_delta_sses.append(sse_50_c - sse_41_c)

        if (i + 1) % 50 == 0 or (i + 1) == n_complexes:
            print(f"  Processed {i + 1}/{n_complexes} complexes...")

    y_loco_final = y_s41_tr + loco_preds
    dev_sst = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    m41 = compute_metrics(y_true_tr, y_s41_tr, sst=dev_sst)
    m50 = compute_metrics(y_true_tr, y_loco_final, sst=dev_sst)

    complex_delta_sses = np.array(complex_delta_sses)
    n_improved = int(np.sum(complex_delta_sses < -1e-6))
    n_worsened = int(np.sum(complex_delta_sses > 1e-6))
    n_tied = n_complexes - n_improved - n_worsened

    # Clustered Bootstrap on Complex Deltas (5,000 replicates)
    print("\nRunning 5000 Clustered Bootstrap replicates across complexes...")
    rng = np.random.default_rng(42)
    boot_deltas = []
    for _ in range(5000):
        sample_indices = rng.integers(0, n_complexes, size=n_complexes)
        boot_deltas.append(float(np.sum(complex_delta_sses[sample_indices])))

    ci_low = float(np.percentile(boot_deltas, 2.5))
    ci_high = float(np.percentile(boot_deltas, 97.5))

    print(f"\nLOCO Overall Performance:")
    print(f"  Stage 41 LOCO SSE: {m41['sse']:.4f}")
    print(f"  Stage 50 LOCO SSE: {m50['sse']:.4f}")
    print(f"  Delta SSE:         {m50['sse'] - m41['sse']:+.4f}")
    print(f"  Delta R2:          {m50['r2'] - m41['r2']:+.6f}")
    print(f"  Complexes Improved: {n_improved} / {n_complexes} ({n_improved / n_complexes * 100:.1f}%)")
    print(f"  Complexes Worsened: {n_worsened} / {n_complexes} ({n_worsened / n_complexes * 100:.1f}%)")
    print(f"  95% Bootstrap Delta SSE CI: [{ci_low:.2f}, {ci_high:.2f}]")

    loco_summary_df = pd.DataFrame([
        {"metric": "Overall_SSE", "stage41": m41["sse"], "stage50_loco": m50["sse"], "delta": m50["sse"] - m41["sse"]},
        {"metric": "Capital_R2", "stage41": m41["r2"], "stage50_loco": m50["r2"], "delta": m50["r2"] - m41["r2"]},
        {"metric": "MAE", "stage41": m41["mae"], "stage50_loco": m50["mae"], "delta": m50["mae"] - m41["mae"]},
        {"metric": "RMSE", "stage41": m41["rmse"], "stage50_loco": m50["rmse"], "delta": m50["rmse"] - m41["rmse"]},
        {"metric": "Pearson_r", "stage41": m41["pearson_r"], "stage50_loco": m50["pearson_r"], "delta": m50["pearson_r"] - m41["pearson_r"]},
        {"metric": "Complexes_Improved", "stage41": 0.0, "stage50_loco": float(n_improved), "delta": float(n_improved)},
        {"metric": "Complexes_Worsened", "stage41": 0.0, "stage50_loco": float(n_worsened), "delta": float(n_worsened)},
        {"metric": "Bootstrap_95_CI_Low", "stage41": 0.0, "stage50_loco": ci_low, "delta": ci_low},
        {"metric": "Bootstrap_95_CI_High", "stage41": 0.0, "stage50_loco": ci_high, "delta": ci_high}
    ])
    out_csv = STAGE50_RESULTS_DIR / "stage50_loco_summary.csv"
    loco_summary_df.to_csv(out_csv, index=False)

    print(f"\n[OK] LOCO summary saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    run_loco()
