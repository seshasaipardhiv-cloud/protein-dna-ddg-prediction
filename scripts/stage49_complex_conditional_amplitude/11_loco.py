"""
Stage 49 - Step 11: Leave-One-Complex-Out (LOCO) Cross-Validation
Implements Section 15:
  Runs complete LOCO CV across all 258 development complexes:
    - In each fold, holding out 1 complex
    - Orthogonalizing and training specialist on remaining 257 complexes
    - Training complex amplitude meta-model on remaining 257 complexes
    - Predicting amplitude beta(x_complex) zero-shot for held-out complex
    - Computing mutation predictions and complex-level performance
    - 5,000 complex-level bootstrap resamples for 95% confidence interval
Outputs:
  - results/stage49/stage49_loco_summary.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

def run_loco():
    print("=" * 80)
    print("STAGE 49 - STEP 11: LEAVE-ONE-COMPLEX-OUT (LOCO) CROSS-VALIDATION")
    print("=" * 80)

    # 1. Load Data
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true_tr = data48["y_true_tr"]
    y_s41_tr = data48["y_s41_tr"]
    e41_tr = data48["e41_tr"]
    cids_tr = data48["cids_tr"]
    X_tr_A = data48["X_tr_A"]

    # Select CN, ON, NP
    X_feat = X_tr_A[:, [0, 1, 2]]

    desc_data = np.load(STAGE49_RESULTS_DIR / "stage49_complex_descriptors.npz", allow_pickle=True)
    X_cmplx_tr = desc_data["X_cmplx_tr"]
    cids_cmplx = desc_data["cids_cmplx_tr"]

    n_samples = len(y_true_tr)
    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)
    print(f"Executing LOCO across {n_complexes} complexes ({n_samples} mutations)...")

    loco_preds = np.zeros(n_samples, dtype=np.float64)
    loco_betas = np.zeros(n_complexes, dtype=np.float64)
    complex_summary_rows = []

    for c_idx, holdout_cid in enumerate(u_cids):
        val_mask = (cids_tr == holdout_cid)
        tr_mask = ~val_mask

        cmplx_tr_mask = (cids_cmplx != holdout_cid)
        cmplx_val_mask = (cids_cmplx == holdout_cid)
        tr_cids = cids_cmplx[cmplx_tr_mask]

        # 1. Orthogonalize vs y_s41 on 257 complexes
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_feat[tr_mask])
        X_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_feat[tr_mask])
        X_val_res = orth.transform(y_s41_tr[val_mask, None], X_feat[val_mask])

        # 2. Fit contact specialist
        m = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
        m.fit(X_tr_res, e41_tr[tr_mask])
        c_tr = m.predict(X_tr_res)

        denom_tr = np.sum(c_tr ** 2)
        beta_global = float(np.sum(c_tr * e41_tr[tr_mask]) / denom_tr) if denom_tr > 1e-12 else 0.0

        # 3. Construct EB-shrunk targets on 257 training complexes
        y_beta_tr = []
        for cid in tr_cids:
            mask_cid = (cids_tr[tr_mask] == cid)
            n_c = int(np.sum(mask_cid))
            e_c = e41_tr[tr_mask][mask_cid]
            c_c = c_tr[mask_cid]
            c_sq = float(np.sum(c_c ** 2))
            ec = float(np.sum(e_c * c_c))

            b_local = ec / (c_sq + 0.5)
            w = float(n_c) / (float(n_c) + 3.0)
            b_eb = w * b_local + (1.0 - w) * beta_global
            y_beta_tr.append(b_eb)

        y_beta_tr = np.array(y_beta_tr, dtype=np.float64)

        # 4. Fit Meta-Model
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_cmplx_tr[cmplx_tr_mask])
        X_val_s = scaler.transform(X_cmplx_tr[cmplx_val_mask])

        reg = Ridge(alpha=500.0, random_state=42)
        reg.fit(X_tr_s, y_beta_tr)
        beta_pred_val = float(reg.predict(X_val_s)[0])
        loco_betas[c_idx] = beta_pred_val

        # 5. Predict held-out complex mutations
        val_c = m.predict(X_val_res)
        corr_val = beta_pred_val * val_c
        loco_preds[val_mask] = y_s41_tr[val_mask] + corr_val

        # Per-complex metrics
        y_val_t = y_true_tr[val_mask]
        y_val_41 = y_s41_tr[val_mask]
        y_val_49 = loco_preds[val_mask]

        sse_41 = float(np.sum((y_val_t - y_val_41) ** 2))
        sse_49 = float(np.sum((y_val_t - y_val_49) ** 2))
        delta_sse_c = sse_49 - sse_41

        sst_c = float(np.sum((y_val_t - np.mean(y_val_t)) ** 2))
        r2_c = float(1.0 - sse_49 / sst_c) if sst_c > 1e-6 else np.nan

        complex_summary_rows.append({
            "complex_id": holdout_cid,
            "n_mutations": int(np.sum(val_mask)),
            "beta_pred": beta_pred_val,
            "sse_stage41": sse_41,
            "sse_stage49": sse_49,
            "delta_sse": delta_sse_c,
            "improved": delta_sse_c < -1e-6,
            "worsened": delta_sse_c > 1e-6,
            "unchanged": abs(delta_sse_c) <= 1e-6,
            "complex_r2": r2_c
        })

    # Overall LOCO metrics
    total_sse_49 = float(np.sum((y_true_tr - loco_preds) ** 2))
    total_sse_41 = float(np.sum((y_true_tr - y_s41_tr) ** 2))
    delta_total_sse = total_sse_49 - total_sse_41

    sst_total = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    r2_loco_49 = float(1.0 - total_sse_49 / sst_total)
    r2_loco_41 = float(1.0 - total_sse_41 / sst_total)
    delta_loco_r2 = r2_loco_49 - r2_loco_41

    mae_49 = float(np.mean(np.abs(y_true_tr - loco_preds)))
    mae_41 = float(np.mean(np.abs(y_true_tr - y_s41_tr)))
    rmse_49 = float(np.sqrt(np.mean((y_true_tr - loco_preds) ** 2)))
    rmse_41 = float(np.sqrt(np.mean((y_true_tr - y_s41_tr) ** 2)))
    r_49 = float(np.corrcoef(y_true_tr, loco_preds)[0, 1])

    df_cmplx = pd.DataFrame(complex_summary_rows)
    n_improved = int(df_cmplx["improved"].sum())
    n_worsened = int(df_cmplx["worsened"].sum())
    n_unchanged = int(df_cmplx["unchanged"].sum())

    valid_r2s = df_cmplx["complex_r2"].dropna()
    mean_cmplx_r2 = float(np.mean(valid_r2s))
    med_cmplx_r2 = float(np.median(valid_r2s))

    # Complex Bootstrap (5,000 replicates)
    rng = np.random.RandomState(42)
    boot_delta_sses = []
    c_indices = np.arange(n_complexes)
    for _ in range(5000):
        b_c_idx = rng.choice(c_indices, size=n_complexes, replace=True)
        boot_delta = float(df_cmplx.iloc[b_c_idx]["delta_sse"].sum())
        boot_delta_sses.append(boot_delta)

    ci_025 = float(np.percentile(boot_delta_sses, 2.5))
    ci_975 = float(np.percentile(boot_delta_sses, 97.5))

    print(f"\n[LOCO Cross-Validation Overall Results]")
    print(f"  Stage 41 LOCO SSE:      {total_sse_41:.4f} (R2 = {r2_loco_41:.6f})")
    print(f"  Stage 49 LOCO SSE:      {total_sse_49:.4f} (R2 = {r2_loco_49:.6f})")
    print(f"  Delta SSE vs Stage 41:  {delta_total_sse:+.4f}")
    print(f"  Delta R2 vs Stage 41:   {delta_loco_r2:+.6f}")
    print(f"  MAE:                    {mae_49:.4f} (S41: {mae_41:.4f})")
    print(f"  RMSE:                   {rmse_49:.4f} (S41: {rmse_41:.4f})")
    print(f"  Pearson r:              {r_49:.4f}")
    print(f"\n[Complex-Level Distribution]")
    print(f"  Complexes Improved:     {n_improved}/{n_complexes} ({n_improved/n_complexes*100:.1f}%)")
    print(f"  Complexes Worsened:     {n_worsened}/{n_complexes} ({n_worsened/n_complexes*100:.1f}%)")
    print(f"  Mean Complex R2:        {mean_cmplx_r2:.4f}")
    print(f"  Median Complex R2:      {med_cmplx_r2:.4f}")
    print(f"  Bootstrap 95% Delta SSE CI: [{ci_025:.2f}, {ci_975:.2f}]")

    # Output Summary Table
    loco_summary_metrics = [{
        "metric": "Overall_SSE",
        "stage41": total_sse_41,
        "stage49_loco": total_sse_49,
        "delta": delta_total_sse
    }, {
        "metric": "Capital_R2",
        "stage41": r2_loco_41,
        "stage49_loco": r2_loco_49,
        "delta": delta_loco_r2
    }, {
        "metric": "MAE",
        "stage41": mae_41,
        "stage49_loco": mae_49,
        "delta": mae_49 - mae_41
    }, {
        "metric": "RMSE",
        "stage41": rmse_41,
        "stage49_loco": rmse_49,
        "delta": rmse_49 - rmse_41
    }, {
        "metric": "Pearson_r",
        "stage41": float(np.corrcoef(y_true_tr, y_s41_tr)[0, 1]),
        "stage49_loco": r_49,
        "delta": r_49 - float(np.corrcoef(y_true_tr, y_s41_tr)[0, 1])
    }, {
        "metric": "Complexes_Improved",
        "stage41": 0,
        "stage49_loco": n_improved,
        "delta": n_improved
    }, {
        "metric": "Complexes_Worsened",
        "stage41": 0,
        "stage49_loco": n_worsened,
        "delta": n_worsened
    }, {
        "metric": "Bootstrap_95_CI_Low",
        "stage41": 0.0,
        "stage49_loco": ci_025,
        "delta": ci_025
    }, {
        "metric": "Bootstrap_95_CI_High",
        "stage41": 0.0,
        "stage49_loco": ci_975,
        "delta": ci_975
    }]
    df_loco_summary = pd.DataFrame(loco_summary_metrics)
    out_csv = STAGE49_RESULTS_DIR / "stage49_loco_summary.csv"
    df_loco_summary.to_csv(out_csv, index=False)
    print(f"\n[OK] LOCO Summary saved to: {out_csv}")
    print(df_loco_summary.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_loco()
