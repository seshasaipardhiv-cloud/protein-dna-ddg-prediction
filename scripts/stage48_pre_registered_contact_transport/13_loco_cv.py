"""
Stage 48 - Step 13: Leave-One-Complex-Out (LOCO) Cross-Validation
Implements Section 15:
  - Strict Leave-One-Complex-Out validation across all 258 training complexes (N=1180 mutations)
  - Evaluates pre-registered Orthogonalized Contact Residual Specialist
  - Reports:
      * Overall LOCO SSE, Delta SSE vs Stage 41, Capital R2
      * Mean & Median Complex R2
      * MAE, RMSE, Pearson r
      * Number of complexes improved vs worsened
      * Bootstrap 95% Complex-Level CI
Outputs:
  - results/stage48/stage48_loco_summary.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

def run_loco_cv():
    print("=" * 80)
    print("STAGE 48 - STEP 13: LEAVE-ONE-COMPLEX-OUT (LOCO) CROSS-VALIDATION")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    y_s41_tr = data["y_s41_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_tr_A = data["X_tr_A"]

    n_samples = len(y_true_tr)
    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)
    print(f"Executing LOCO across {n_complexes} complexes ({n_samples} mutations)...")

    loco_preds = np.zeros(n_samples, dtype=np.float64)
    complex_summary_rows = []

    # Vectorized / fast LOCO loop
    for c_idx, holdout_cid in enumerate(u_cids):
        val_mask = (cids_tr == holdout_cid)
        tr_mask = ~val_mask

        # Fit orthogonalizer on 257 training complexes
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
        X_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
        X_val_res = orth.transform(y_s41_tr[val_mask, None], X_tr_A[val_mask])

        # Fit specialist
        m = LowCapacityContactModel(model_family="huber", alpha=50.0)
        m.fit(X_tr_res, e41_tr[tr_mask])

        # Self-calibrated beta on training set
        tr_preds = m.predict(X_tr_res)
        d_tr = np.sum(tr_preds ** 2)
        beta_tr = (np.sum(tr_preds * e41_tr[tr_mask]) / d_tr) * 0.75 if d_tr > 1e-12 else 0.0

        val_c = m.predict(X_val_res)
        corr_val = beta_tr * val_c
        loco_preds[val_mask] = y_s41_tr[val_mask] + corr_val

        # Per-complex metrics
        y_val_true = y_true_tr[val_mask]
        y_val_s41 = y_s41_tr[val_mask]
        y_val_s48 = loco_preds[val_mask]

        sse_41 = float(np.sum((y_val_true - y_val_s41) ** 2))
        sse_48 = float(np.sum((y_val_true - y_val_s48) ** 2))
        delta_sse = sse_48 - sse_41

        sst_cmplx = float(np.sum((y_val_true - np.mean(y_val_true)) ** 2))
        r2_cmplx = float(1.0 - sse_48 / sst_cmplx) if sst_cmplx > 1e-6 else np.nan

        complex_summary_rows.append({
            "complex_id": holdout_cid,
            "n_mutations": int(np.sum(val_mask)),
            "sse_stage41": sse_41,
            "sse_stage48": sse_48,
            "delta_sse": delta_sse,
            "improved": delta_sse < -1e-6,
            "worsened": delta_sse > 1e-6,
            "unchanged": abs(delta_sse) <= 1e-6,
            "complex_r2": r2_cmplx
        })

    # Overall LOCO metrics
    total_sse_48 = float(np.sum((y_true_tr - loco_preds) ** 2))
    total_sse_41 = float(np.sum((y_true_tr - y_s41_tr) ** 2))
    delta_total_sse = total_sse_48 - total_sse_41

    sst_total = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    r2_loco_48 = float(1.0 - total_sse_48 / sst_total)
    r2_loco_41 = float(1.0 - total_sse_41 / sst_total)
    delta_loco_r2 = r2_loco_48 - r2_loco_41

    mae_48 = float(np.mean(np.abs(y_true_tr - loco_preds)))
    mae_41 = float(np.mean(np.abs(y_true_tr - y_s41_tr)))
    rmse_48 = float(np.sqrt(np.mean((y_true_tr - loco_preds) ** 2)))
    rmse_41 = float(np.sqrt(np.mean((y_true_tr - y_s41_tr) ** 2)))
    r_48 = float(np.corrcoef(y_true_tr, loco_preds)[0, 1])

    df_cmplx = pd.DataFrame(complex_summary_rows)
    n_improved = int(df_cmplx["improved"].sum())
    n_worsened = int(df_cmplx["worsened"].sum())
    n_unchanged = int(df_cmplx["unchanged"].sum())

    valid_r2s = df_cmplx["complex_r2"].dropna()
    mean_cmplx_r2 = float(np.mean(valid_r2s))
    med_cmplx_r2 = float(np.median(valid_r2s))

    # Bootstrap Complex-Level CI
    rng = np.random.RandomState(42)
    boot_delta_sses = []
    c_indices = np.arange(n_complexes)
    for _ in range(2000):
        b_idx = rng.choice(c_indices, size=n_complexes, replace=True)
        boot_delta = float(df_cmplx.iloc[b_idx]["delta_sse"].sum())
        boot_delta_sses.append(boot_delta)

    ci_025 = float(np.percentile(boot_delta_sses, 2.5))
    ci_975 = float(np.percentile(boot_delta_sses, 97.5))

    print(f"\n[LOCO Cross-Validation Overall Results]")
    print(f"  Stage 41 LOCO SSE:      {total_sse_41:.4f} (R2 = {r2_loco_41:.6f})")
    print(f"  Stage 48 LOCO SSE:      {total_sse_48:.4f} (R2 = {r2_loco_48:.6f})")
    print(f"  Delta SSE vs Stage 41:  {delta_total_sse:+.4f}")
    print(f"  Delta R2 vs Stage 41:   {delta_loco_r2:+.6f}")
    print(f"  MAE:                    {mae_48:.4f} (S41: {mae_41:.4f})")
    print(f"  RMSE:                   {rmse_48:.4f} (S41: {rmse_41:.4f})")
    print(f"  Pearson r:              {r_48:.4f}")
    print(f"\n[Complex-Level Distribution]")
    print(f"  Complexes Improved:     {n_improved}/{n_complexes} ({n_improved/n_complexes*100:.1f}%)")
    print(f"  Complexes Worsened:     {n_worsened}/{n_complexes} ({n_worsened/n_complexes*100:.1f}%)")
    print(f"  Complexes Unchanged:    {n_unchanged}/{n_complexes}")
    print(f"  Mean Complex R2:        {mean_cmplx_r2:.4f}")
    print(f"  Median Complex R2:      {med_cmplx_r2:.4f}")
    print(f"  Bootstrap 95% Delta SSE CI: [{ci_025:.2f}, {ci_975:.2f}]")

    # Output Summary Table
    loco_summary_metrics = [{
        "metric": "Overall_SSE",
        "stage41": total_sse_41,
        "stage48_loco": total_sse_48,
        "delta": delta_total_sse
    }, {
        "metric": "Capital_R2",
        "stage41": r2_loco_41,
        "stage48_loco": r2_loco_48,
        "delta": delta_loco_r2
    }, {
        "metric": "MAE",
        "stage41": mae_41,
        "stage48_loco": mae_48,
        "delta": mae_48 - mae_41
    }, {
        "metric": "RMSE",
        "stage41": rmse_41,
        "stage48_loco": rmse_48,
        "delta": rmse_48 - rmse_41
    }, {
        "metric": "Pearson_r",
        "stage41": float(np.corrcoef(y_true_tr, y_s41_tr)[0, 1]),
        "stage48_loco": r_48,
        "delta": r_48 - float(np.corrcoef(y_true_tr, y_s41_tr)[0, 1])
    }, {
        "metric": "Complexes_Improved",
        "stage41": 0,
        "stage48_loco": n_improved,
        "delta": n_improved
    }, {
        "metric": "Complexes_Worsened",
        "stage41": 0,
        "stage48_loco": n_worsened,
        "delta": n_worsened
    }, {
        "metric": "Bootstrap_95_CI_Low",
        "stage41": 0.0,
        "stage48_loco": ci_025,
        "delta": ci_025
    }, {
        "metric": "Bootstrap_95_CI_High",
        "stage41": 0.0,
        "stage48_loco": ci_975,
        "delta": ci_975
    }]
    df_loco_summary = pd.DataFrame(loco_summary_metrics)
    out_csv = STAGE48_RESULTS_DIR / "stage48_loco_summary.csv"
    df_loco_summary.to_csv(out_csv, index=False)
    print(f"\n[OK] LOCO Summary saved to: {out_csv}")
    print(df_loco_summary.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_loco_cv()
