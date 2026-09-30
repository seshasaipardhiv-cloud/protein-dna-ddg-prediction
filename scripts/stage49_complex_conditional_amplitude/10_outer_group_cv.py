"""
Stage 49 - Step 10: Complete Nested Outer GroupKFold Cross-Validation
Implements Section 4 & 15:
  Runs complete 3-level leakage-safe evaluation of the winning meta-transport pipeline:
    - Base Specialist: CN + ON + NP orthogonalized against y_stage41
    - Complex Amplitude Meta-Model: Ridge(alpha=500) trained on EB-shrunk targets
    - Evaluated on 5-Fold Outer GroupKFold (258 complexes, 1180 mutations)
Outputs:
  - results/stage49/stage49_outer_oof.csv
  - results/stage49/stage49_group_cv_summary.csv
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
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

def run_outer_group_cv():
    print("=" * 80)
    print("STAGE 49 - STEP 10: COMPLETE NESTED OUTER GROUPKFOLD CROSS-VALIDATION")
    print("=" * 80)

    # 1. Load Data
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true_tr = data48["y_true_tr"]
    y_s41_tr = data48["y_s41_tr"]
    e41_tr = data48["e41_tr"]
    cids_tr = data48["cids_tr"]
    X_tr_A = data48["X_tr_A"] # [CN, ON, NP, SC]

    # Select CN, ON, NP
    X_feat = X_tr_A[:, [0, 1, 2]]

    desc_data = np.load(STAGE49_RESULTS_DIR / "stage49_complex_descriptors.npz", allow_pickle=True)
    X_cmplx_tr = desc_data["X_cmplx_tr"]
    cids_cmplx = desc_data["cids_cmplx_tr"]

    n_samples = len(y_true_tr)
    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)

    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)
    outer_cmplx_folds = np.zeros(n_complexes, dtype=int)
    for i, cid in enumerate(cids_cmplx):
        outer_cmplx_folds[i] = outer_folds[cids_tr == cid][0]

    outer_pred_corrections = np.zeros(n_samples, dtype=np.float64)
    outer_pred_totals = np.zeros(n_samples, dtype=np.float64)
    outer_pred_betas = np.zeros(n_samples, dtype=np.float64)
    fold_metrics = []

    print("\nExecuting 5-Fold Outer GroupKFold...")
    for outer_f in range(5):
        val_cmplx_mask = (outer_cmplx_folds == outer_f)
        tr_cmplx_mask = ~val_cmplx_mask
        val_mut_mask = (outer_folds == outer_f)
        tr_mut_mask = ~val_mut_mask

        tr_cids = cids_cmplx[tr_cmplx_mask]
        val_cids = cids_cmplx[val_cmplx_mask]

        # 1. Orthogonalize vs y_s41 strictly inside outer training fold
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mut_mask, None], X_feat[tr_mut_mask])
        X_tr_in = orth.transform(y_s41_tr[tr_mut_mask, None], X_feat[tr_mut_mask])
        X_val_in = orth.transform(y_s41_tr[val_mut_mask, None], X_feat[val_mut_mask])

        # 2. Fit Contact Specialist on training fold
        m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
        m_tr.fit(X_tr_in, e41_tr[tr_mut_mask])
        c_in = m_tr.predict(X_tr_in)

        denom_in = np.sum(c_in ** 2)
        beta_global_in = float(np.sum(c_in * e41_tr[tr_mut_mask]) / denom_in) if denom_in > 1e-12 else 0.0

        # 3. Construct EB-shrunk amplitude targets on training complexes
        y_beta_tr = []
        for cid in tr_cids:
            mask_cid = (cids_tr[tr_mut_mask] == cid)
            n_c = int(np.sum(mask_cid))
            e_c = e41_tr[tr_mut_mask][mask_cid]
            c_c = c_in[mask_cid]
            c_sq = float(np.sum(c_c ** 2))
            ec = float(np.sum(e_c * c_c))

            b_local = ec / (c_sq + 0.5)
            w = float(n_c) / (float(n_c) + 3.0)
            b_eb = w * b_local + (1.0 - w) * beta_global_in
            y_beta_tr.append(b_eb)

        y_beta_tr = np.array(y_beta_tr, dtype=np.float64)

        # 4. Fit Meta-Model predicting complex amplitude
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_cmplx_tr[tr_cmplx_mask])
        X_val_s = scaler.transform(X_cmplx_tr[val_cmplx_mask])

        reg = Ridge(alpha=500.0, random_state=42)
        reg.fit(X_tr_s, y_beta_tr)
        beta_pred_val = reg.predict(X_val_s)

        # 5. Predict on held-out validation mutations
        val_c = m_tr.predict(X_val_in)
        pred_corr_val = np.zeros(len(val_c), dtype=np.float64)
        pred_beta_val = np.zeros(len(val_c), dtype=np.float64)

        for idx, cid in enumerate(val_cids):
            sub_mask = (cids_tr[val_mut_mask] == cid)
            pred_corr_val[sub_mask] = beta_pred_val[idx] * val_c[sub_mask]
            pred_beta_val[sub_mask] = beta_pred_val[idx]

        outer_pred_corrections[val_mut_mask] = pred_corr_val
        outer_pred_betas[val_mut_mask] = pred_beta_val
        outer_pred_totals[val_mut_mask] = y_s41_tr[val_mut_mask] + pred_corr_val

        f_sse_49 = float(np.sum((y_true_tr[val_mut_mask] - outer_pred_totals[val_mut_mask]) ** 2))
        f_sse_41 = float(np.sum((y_true_tr[val_mut_mask] - y_s41_tr[val_mut_mask]) ** 2))

        fold_metrics.append({
            "outer_fold": outer_f,
            "n_samples": int(np.sum(val_mut_mask)),
            "n_complexes": int(np.sum(val_cmplx_mask)),
            "sse_stage49": f_sse_49,
            "sse_stage41": f_sse_41,
            "delta_sse": f_sse_49 - f_sse_41,
            "mean_beta_pred": float(np.mean(beta_pred_val)),
            "std_beta_pred": float(np.std(beta_pred_val))
        })

    # Overall OOF Performance
    total_sse_49 = float(np.sum((y_true_tr - outer_pred_totals) ** 2))
    total_sse_41 = float(np.sum((y_true_tr - y_s41_tr) ** 2))
    sst_tr = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))

    r2_49 = float(1.0 - total_sse_49 / sst_tr)
    r2_41 = float(1.0 - total_sse_41 / sst_tr)
    delta_sse = total_sse_49 - total_sse_41
    delta_r2 = r2_49 - r2_41

    mae_49 = float(np.mean(np.abs(y_true_tr - outer_pred_totals)))
    mae_41 = float(np.mean(np.abs(y_true_tr - y_s41_tr)))
    rmse_49 = float(np.sqrt(np.mean((y_true_tr - outer_pred_totals) ** 2)))
    rmse_41 = float(np.sqrt(np.mean((y_true_tr - y_s41_tr) ** 2)))
    r_49 = float(np.corrcoef(y_true_tr, outer_pred_totals)[0, 1])
    r_41 = float(np.corrcoef(y_true_tr, y_s41_tr)[0, 1])

    print(f"\n[Overall Outer 5-Fold GroupKFold CV Performance]")
    print(f"  Stage 41 Base SSE:    {total_sse_41:.4f} (R2 = {r2_41:.6f})")
    print(f"  Stage 49 Outer OOF SSE:{total_sse_49:.4f} (R2 = {r2_49:.6f})")
    print(f"  Delta SSE vs S41:     {delta_sse:+.4f}")
    print(f"  Delta R2 vs S41:      {delta_r2:+.6f}")
    print(f"  MAE:                  {mae_49:.4f} (S41: {mae_41:.4f})")
    print(f"  RMSE:                 {rmse_49:.4f} (S41: {rmse_41:.4f})")
    print(f"  Pearson r:            {r_49:.4f} (S41: {r_41:.4f})")

    # Save Outer OOF predictions
    df_oof = pd.DataFrame({
        "mutation_idx": np.arange(n_samples),
        "complex_id": cids_tr,
        "outer_fold": outer_folds,
        "y_true": y_true_tr,
        "y_stage41": y_s41_tr,
        "contact_correction": outer_pred_corrections,
        "beta_pred": outer_pred_betas,
        "y_stage49_oof": outer_pred_totals,
        "residual_stage49": y_true_tr - outer_pred_totals
    })
    out_oof_csv = STAGE49_RESULTS_DIR / "stage49_outer_oof.csv"
    df_oof.to_csv(out_oof_csv, index=False)

    df_summary = pd.DataFrame([{
        "metric": "SSE",
        "stage41": total_sse_41,
        "stage49_oof": total_sse_49,
        "delta": delta_sse
    }, {
        "metric": "Capital_R2",
        "stage41": r2_41,
        "stage49_oof": r2_49,
        "delta": delta_r2
    }, {
        "metric": "MAE",
        "stage41": mae_41,
        "stage49_oof": mae_49,
        "delta": mae_49 - mae_41
    }, {
        "metric": "RMSE",
        "stage41": rmse_41,
        "stage49_oof": rmse_49,
        "delta": rmse_49 - rmse_41
    }, {
        "metric": "Pearson_r",
        "stage41": r_41,
        "stage49_oof": r_49,
        "delta": r_49 - r_41
    }])
    out_summary_csv = STAGE49_RESULTS_DIR / "stage49_group_cv_summary.csv"
    df_summary.to_csv(out_summary_csv, index=False)

    print(f"\n[OK] Outer OOF outputs saved to: {out_oof_csv} and {out_summary_csv}")
    print(df_summary.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_outer_group_cv()
