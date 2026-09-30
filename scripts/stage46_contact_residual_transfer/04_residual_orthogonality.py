"""
Stage 46 - Step 04: Residual Orthogonality Analysis
Computes on OOF data (N=1,180 protein mutations):
  - corr(c_contact, e41) (Pearson r & Spearman rho)
  - OLS slope
  - Residual variance explained
  - Correlation with c_PDA_full (from Stage 45)
  - Evaluates whether contact specialist preserves useful residual signal
    while stripping away whole-model domain shift
Outputs results/stage46/stage46_residual_correlation.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_residual_orthogonality():
    print("=" * 70)
    print("STAGE 46 - STEP 04: RESIDUAL ORTHOGONALITY ANALYSIS")
    print("=" * 70)

    # Load data
    data_feat = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    e41_tr = data_feat["e41_tr"]
    y_true_tr = data_feat["y_true_tr"]

    # Load Stage 45 full PDA residual for comparison
    res45 = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz")
    c_pda_full = res45["c_pda_5fold"][res45["is_protein_oof"]]

    # Load OOF predictions from Step 03
    data_oof = np.load(OUTPUT_DIR / "stage46_specialist_oof_models.npz")

    key_models = [
        ("Model_1_Raw4_Ridge_100", data_oof["c_oof_Model_1_Raw4_Ridge_100"]),
        ("Model_2_Deltas_Ridge_100", data_oof["c_oof_Model_2_Deltas_Ridge_100"]),
        ("Model_3_WT_MUT_Ridge_100", data_oof["c_oof_Model_3_WT_MUT_Ridge_100"]),
        ("Model_4_NormRatios_Ridge_100", data_oof["c_oof_Model_4_NormRatios_Ridge_100"]),
        ("Model_5_Raw_Deltas_Ridge_100", data_oof["c_oof_Model_5_Raw_Deltas_Ridge_100"]),
        ("Model_6_Contact_Uncertainty_Ridge_100", data_oof["c_oof_Model_6_Contact_Uncertainty_Ridge_100"]),
        ("Stage45_Full_PDA_Residual", c_pda_full),
    ]

    rows = []
    for name, c_vec in key_models:
        r_ce, p_ce = pearsonr(c_vec, e41_tr)
        rho_ce, p_rho = spearmanr(c_vec, e41_tr)

        ols = LinearRegression().fit(c_vec[:, None], e41_tr)
        slope = float(ols.coef_[0])
        r2_explained = float(ols.score(c_vec[:, None], e41_tr))

        r_with_full, _ = pearsonr(c_vec, c_pda_full)

        rows.append({
            "model_name": name,
            "pearson_r_e41": round(float(r_ce), 4),
            "p_val_pearson": float(p_ce),
            "spearman_rho_e41": round(float(rho_ce), 4),
            "ols_slope": round(float(slope), 4),
            "var_explained_pct": round(float(r2_explained * 100.0), 2),
            "corr_with_full_pda_residual": round(float(r_with_full), 4),
        })

    df_ortho = pd.DataFrame(rows)
    out_csv = OUTPUT_DIR / "stage46_residual_correlation.csv"
    df_ortho.to_csv(out_csv, index=False)

    print(df_ortho[["model_name", "pearson_r_e41", "spearman_rho_e41", "ols_slope", "var_explained_pct", "corr_with_full_pda_residual"]].to_string())
    print(f"\nSaved residual orthogonality analysis to {out_csv}")

    return df_ortho

if __name__ == "__main__":
    run_residual_orthogonality()
