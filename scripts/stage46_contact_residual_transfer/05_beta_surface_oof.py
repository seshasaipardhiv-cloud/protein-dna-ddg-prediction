"""
Stage 46 - Step 05: Beta Surface and Foldwise Sign Test
Evaluates Section 9:
  - Unconstrained beta estimates across all 5 PDB GroupKFolds
  - Mean beta, SD beta, and sign consistency
  - Evaluates bounded intervals [-0.05, 0.05], [-0.10, 0.10], [-0.20, 0.20], [-0.30, 0.30]
Outputs results/stage46/stage46_beta_surface.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_beta_surface_oof():
    print("=" * 70)
    print("STAGE 46 - STEP 05: BETA SURFACE & FOLDWISE SIGN TEST")
    print("=" * 70)

    data_feat = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    e41_tr = data_feat["e41_tr"]
    folds_tr = data_feat["folds_tr"]
    y_true_tr = data_feat["y_true_tr"]
    sst_tr = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    base_sse = float(np.sum(e41_tr ** 2))

    data_oof = np.load(OUTPUT_DIR / "stage46_specialist_oof_models.npz")

    # Audit key models
    test_models = [
        "Model_1_Raw4_Ridge_100",
        "Model_4_NormRatios_Ridge_100",
        "Model_5_Raw_Deltas_Ridge_100",
        "Model_6_Contact_Uncertainty_Ridge_100",
    ]

    surface_rows = []

    for mod_name in test_models:
        c_oof = data_oof[f"c_oof_{mod_name}"]

        # 1. Foldwise unconstrained beta
        fold_betas = []
        for f in range(5):
            val_m = (folds_tr == f)
            tr_m = (folds_tr != f)
            denom = np.sum(c_oof[tr_m] ** 2)
            numer = np.sum(e41_tr[tr_m] * c_oof[tr_m])
            b_unconstrained = numer / denom if denom > 0 else 0.0
            fold_betas.append(b_unconstrained)

        mean_b = float(np.mean(fold_betas))
        sd_b = float(np.std(fold_betas))
        sign_consistent = all(b > 0 for b in fold_betas)

        # 2. Evaluate boundary ranges
        bounds = [0.05, 0.10, 0.20, 0.25, 0.30, 0.50]
        for b_max in bounds:
            b_clamped = [float(np.clip(b, -b_max, b_max)) for b in fold_betas]
            hits = sum(1 for b in b_clamped if np.isclose(abs(b), b_max))

            # Out of fold predictions with clamped beta
            val_preds = np.zeros_like(e41_tr)
            for f in range(5):
                val_m = (folds_tr == f)
                val_preds[val_m] = b_clamped[f] * c_oof[val_m]

            sse_corr = float(np.sum((e41_tr - val_preds) ** 2))
            r2_corr = float(1.0 - sse_corr / sst_tr)
            dsse = sse_corr - base_sse
            dr2 = r2_corr - (1.0 - base_sse / sst_tr)

            surface_rows.append({
                "model_name": mod_name,
                "bound_interval": f"[-{b_max:.2f}, +{b_max:.2f}]",
                "max_beta": b_max,
                "mean_unconstrained_beta": round(mean_b, 4),
                "sd_unconstrained_beta": round(sd_b, 4),
                "sign_consistency": "100% POSITIVE" if sign_consistent else "MIXED",
                "mean_clamped_beta": round(float(np.mean(b_clamped)), 4),
                "boundary_hit_freq": f"{hits}/5 ({hits/5*100:.0f}%)",
                "oof_delta_sse": round(dsse, 4),
                "oof_delta_r2": round(dr2, 6),
            })

    df_surface = pd.DataFrame(surface_rows)
    out_csv = OUTPUT_DIR / "stage46_beta_surface.csv"
    df_surface.to_csv(out_csv, index=False)

    print(df_surface[["model_name", "bound_interval", "mean_unconstrained_beta", "sign_consistency", "boundary_hit_freq", "oof_delta_sse", "oof_delta_r2"]].to_string())
    print(f"\nSaved beta surface to {out_csv}")

    return df_surface

if __name__ == "__main__":
    run_beta_surface_oof()
