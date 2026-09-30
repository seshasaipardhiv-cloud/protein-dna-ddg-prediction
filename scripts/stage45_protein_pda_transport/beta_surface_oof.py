"""
Stage 45 - Step 05: Beta Surface and Sign Test on OOF Protein Data
Evaluates Sections 5 & 6:
  1. Test positive vs negative beta sign foldwise across 5 PDB GroupKFolds on protein mutations
  2. Nested OOF calibration over boundary intervals:
     [-0.02, +0.02], [-0.05, +0.05], [-0.10, +0.10],
     [-0.20, +0.20], [-0.30, +0.30], [-0.50, +0.50]
  3. Reports learned beta, foldwise beta, boundary-hit frequency, OOF Delta SSE, OOF Delta R2, fold variance
Outputs results/stage45/stage45_beta_surface_oof.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45 import compute_metrics
from src.models.stage45.residual_transport import ResidualTransportModel

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_beta_surface_oof():
    print("=" * 70)
    print("STAGE 45 - STEP 05: BETA SURFACE & SIGN TEST ON OOF PROTEIN DATA")
    print("=" * 70)

    res_data = np.load(OUTPUT_DIR / "stage45_oof_residuals.npz")
    y_true_oof = res_data["y_true_oof"]
    y_s41_oof = res_data["y_s41_oof"]
    c_pda_oof = res_data["c_pda_5fold"]
    is_prot = res_data["is_protein_oof"]
    folds = res_data["folds"]

    y_prot = y_true_oof[is_prot]
    y_s41_prot = y_s41_oof[is_prot]
    c_pda_prot = c_pda_oof[is_prot]
    folds_prot = folds[is_prot]

    sst_prot = float(np.sum((y_prot - np.mean(y_prot)) ** 2))
    base_sse = float(np.sum((y_prot - y_s41_prot) ** 2))
    base_r2 = float(1.0 - base_sse / sst_prot)

    print(f"OOF Protein Base Stage 41 SSE: {base_sse:.4f}, R²: {base_r2:.6f}")

    # 1. Section 5: Foldwise Positive vs Negative Beta Sign Test
    print("\n--- Section 5: Foldwise Positive vs Negative Beta Test ---")
    fold_sign_rows = []
    for f in range(5):
        val_mask = (folds_prot == f)
        tr_mask = (folds_prot != f)
        
        # Fit optimal positive beta on training folds
        denom_tr = np.sum(c_pda_prot[tr_mask] ** 2)
        numer_tr = np.sum((y_prot[tr_mask] - y_s41_prot[tr_mask]) * c_pda_prot[tr_mask])
        unconstrained_b = numer_tr / denom_tr if denom_tr > 0 else 0.0

        b_pos = float(np.clip(unconstrained_b, 0.0, 0.50))
        b_neg = float(np.clip(unconstrained_b, -0.50, 0.0))

        # Evaluate on held-out validation fold
        val_sst = float(np.sum((y_prot[val_mask] - np.mean(y_prot[val_mask])) ** 2))
        val_base_sse = float(np.sum((y_prot[val_mask] - y_s41_prot[val_mask]) ** 2))
        val_base_r2 = float(1.0 - val_base_sse / val_sst)

        # Pos prediction
        pred_pos = y_s41_prot[val_mask] + b_pos * c_pda_prot[val_mask]
        sse_pos = float(np.sum((y_prot[val_mask] - pred_pos) ** 2))
        r2_pos = float(1.0 - sse_pos / val_sst)

        # Neg prediction
        pred_neg = y_s41_prot[val_mask] + b_neg * c_pda_prot[val_mask]
        sse_neg = float(np.sum((y_prot[val_mask] - pred_neg) ** 2))
        r2_neg = float(1.0 - sse_neg / val_sst)

        fold_sign_rows.append({
            "fold": f + 1,
            "unconstrained_beta": round(unconstrained_b, 4),
            "beta_positive": round(b_pos, 4),
            "beta_negative": round(b_neg, 4),
            "pos_val_delta_sse": round(sse_pos - val_base_sse, 4),
            "pos_val_delta_r2": round(r2_pos - val_base_r2, 6),
            "neg_val_delta_sse": round(sse_neg - val_base_sse, 4),
            "neg_val_delta_r2": round(r2_neg - val_base_r2, 6),
        })

    df_fold_sign = pd.DataFrame(fold_sign_rows)
    print(df_fold_sign.to_string())

    # 2. Section 6: Nested OOF Calibration across Range Boundaries
    print("\n--- Section 6: Nested Calibration Across Range Boundaries ---")
    ranges = [
        (-0.02, 0.02),
        (-0.05, 0.05),
        (-0.10, 0.10),
        (-0.20, 0.20),
        (-0.30, 0.30),
        (-0.50, 0.50),
    ]

    range_rows = []
    for min_b, max_b in ranges:
        fold_betas = []
        val_preds = np.zeros_like(y_prot)
        boundary_hits = 0

        for f in range(5):
            val_mask = (folds_prot == f)
            tr_mask = (folds_prot != f)

            denom_tr = np.sum(c_pda_prot[tr_mask] ** 2)
            numer_tr = np.sum((y_prot[tr_mask] - y_s41_prot[tr_mask]) * c_pda_prot[tr_mask])
            unconstrained_b = numer_tr / denom_tr if denom_tr > 0 else 0.0

            clamped_b = float(np.clip(unconstrained_b, min_b, max_b))
            fold_betas.append(clamped_b)
            if np.isclose(clamped_b, min_b) or np.isclose(clamped_b, max_b):
                boundary_hits += 1

            val_preds[val_mask] = y_s41_prot[val_mask] + clamped_b * c_pda_prot[val_mask]

        # Overall OOF metrics on protein mutations
        oof_sse = float(np.sum((y_prot - val_preds) ** 2))
        oof_r2 = float(1.0 - oof_sse / sst_prot)
        delta_sse = oof_sse - base_sse
        delta_r2 = oof_r2 - base_r2
        mean_b = float(np.mean(fold_betas))
        var_b = float(np.var(fold_betas))

        # Full training fit beta
        denom_all = np.sum(c_pda_prot ** 2)
        numer_all = np.sum((y_prot - y_s41_prot) * c_pda_prot)
        all_unconstrained = numer_all / denom_all if denom_all > 0 else 0.0
        all_learned_b = float(np.clip(all_unconstrained, min_b, max_b))

        range_rows.append({
            "boundary_range": f"[{min_b:+.2f}, {max_b:+.2f}]",
            "learned_beta_all": round(all_learned_b, 4),
            "mean_fold_beta": round(mean_b, 4),
            "fold_beta_var": round(var_b, 6),
            "fold_betas": [round(b, 4) for b in fold_betas],
            "boundary_hit_freq": f"{boundary_hits}/5 ({boundary_hits/5*100.0:.0f}%)",
            "oof_delta_sse": round(delta_sse, 4),
            "oof_delta_r2": round(delta_r2, 6),
            "oof_r2": round(oof_r2, 6),
            "oof_sse": round(oof_sse, 4),
        })

    df_ranges = pd.DataFrame(range_rows)
    print(df_ranges.to_string())

    out_csv = OUTPUT_DIR / "stage45_beta_surface_oof.csv"
    df_ranges.to_csv(out_csv, index=False)
    print(f"\nSaved beta surface analysis to {out_csv}")

    return df_ranges, df_fold_sign

if __name__ == "__main__":
    run_beta_surface_oof()
