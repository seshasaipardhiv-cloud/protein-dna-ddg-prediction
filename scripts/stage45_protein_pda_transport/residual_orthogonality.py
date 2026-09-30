"""
Stage 45 - Step 04: Forensic Orthogonality & Complementarity Test
Computes on OOF protein mutations (N=1180):
  - corr(c_PDA, e41) [Pearson & Spearman]
  - OLS slope of e41 on c_PDA
  - Partial correlation controlling for:
      1. Stage 41 prediction (y_s41)
      2. Mutation magnitude (|y_s41|)
      3. Complex identity (within-complex fixed effects)
  - Residual variance explained
  - corr(c_PDA, y) and corr(c_PDA, y_s41)
Outputs results/stage45/stage45_residual_correlation.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_partial_corr(x: np.ndarray, y: np.ndarray, covars: np.ndarray) -> float:
    """
    Compute partial correlation between x and y controlling for covariate matrix covars
    using Frisch-Waugh-Lovell residualization.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    covars = np.asarray(covars, dtype=np.float64)
    
    # Residualize x on covars
    reg_x = LinearRegression().fit(covars, x)
    res_x = x - reg_x.predict(covars)
    
    # Residualize y on covars
    reg_y = LinearRegression().fit(covars, y)
    res_y = y - reg_y.predict(covars)
    
    if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
        return 0.0
    r, _ = pearsonr(res_x, res_y)
    return float(r)

def run_residual_orthogonality():
    print("=" * 70)
    print("STAGE 45 - STEP 04: FORENSIC ORTHOGONALITY & COMPLEMENTARITY TEST")
    print("=" * 70)

    res_data = np.load(OUTPUT_DIR / "stage45_oof_residuals.npz")
    y_true_oof = res_data["y_true_oof"]
    y_s41_oof = res_data["y_s41_oof"]
    e41_oof = res_data["e41_oof"]
    c_pda_5fold = res_data["c_pda_5fold"]
    c_pda_loco = res_data["c_pda_loco"]
    is_prot = res_data["is_protein_oof"]
    cids_oof = res_data["complex_ids_oof"]

    # Filter to protein mutations only
    y_prot = y_true_oof[is_prot]
    y_s41_prot = y_s41_oof[is_prot]
    e41_prot = e41_oof[is_prot]
    c_5f_prot = c_pda_5fold[is_prot]
    c_loco_prot = c_pda_loco[is_prot]
    cids_prot = cids_oof[is_prot]
    n_prot = len(y_prot)

    print(f"Analyzing {n_prot} OOF Protein Mutations...")

    # Analysis for 5-Fold and LOCO PDA residual
    methods = [("5-Fold GroupKFold", c_5f_prot), ("Leave-One-Complex-Out (LOCO)", c_loco_prot)]
    rows = []

    for name, c_pda in methods:
        r_ce, p_ce = pearsonr(c_pda, e41_prot)
        rho_ce, p_rho = spearmanr(c_pda, e41_prot)
        
        # OLS slope
        ols = LinearRegression().fit(c_pda[:, None], e41_prot)
        slope = float(ols.coef_[0])
        r2_explained = float(ols.score(c_pda[:, None], e41_prot))

        # Partial correlations
        # 1. Controlling for y_s41
        pcorr_ys41 = compute_partial_corr(c_pda, e41_prot, y_s41_prot[:, None])
        
        # 2. Controlling for y_s41 and mutation magnitude (|y_s41|)
        mag_s41 = np.abs(y_s41_prot)
        covars_mag = np.column_stack([y_s41_prot, mag_s41])
        pcorr_mag = compute_partial_corr(c_pda, e41_prot, covars_mag)

        # 3. Controlling for complex identity via one-hot complex indicators
        complex_dummies = pd.get_dummies(cids_prot, drop_first=True).values.astype(np.float64)
        covars_complex = np.column_stack([y_s41_prot, mag_s41, complex_dummies])
        pcorr_complex = compute_partial_corr(c_pda, e41_prot, covars_complex)

        # Corrs with y and y_s41
        r_cy, _ = pearsonr(c_pda, y_prot)
        r_cs41, _ = pearsonr(c_pda, y_s41_prot)

        rows.append({
            "pda_source": name,
            "pearson_r_c_e41": round(r_ce, 4),
            "p_val_pearson": float(p_ce),
            "spearman_rho_c_e41": round(rho_ce, 4),
            "p_val_spearman": float(p_rho),
            "ols_slope": round(slope, 4),
            "var_explained_pct": round(r2_explained * 100.0, 2),
            "partial_corr_controlling_ys41": round(pcorr_ys41, 4),
            "partial_corr_controlling_magnitude": round(pcorr_mag, 4),
            "partial_corr_controlling_complexes": round(pcorr_complex, 4),
            "corr_c_y": round(r_cy, 4),
            "corr_c_ys41": round(r_cs41, 4),
        })

        print(f"\n--- Results for {name} ---")
        print(f"  Pearson corr(c_PDA, e41):       {r_ce:.4f} (p={p_ce:.4e})")
        print(f"  Spearman corr(c_PDA, e41):      {rho_ce:.4f} (p={p_rho:.4e})")
        print(f"  OLS Slope:                      {slope:.4f}")
        print(f"  Residual Variance Explained:    {r2_explained * 100.0:.2f}%")
        print(f"  Partial corr (controlling y41): {pcorr_ys41:.4f}")
        print(f"  Partial corr (+ magnitude):     {pcorr_mag:.4f}")
        print(f"  Partial corr (+ complex IDs):   {pcorr_complex:.4f}")
        print(f"  corr(c_PDA, y_true):            {r_cy:.4f}")
        print(f"  corr(c_PDA, y_Stage41):         {r_cs41:.4f}")

    df_res = pd.DataFrame(rows)
    out_csv = OUTPUT_DIR / "stage45_residual_correlation.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved residual correlation analysis to {out_csv}")

    return df_res

if __name__ == "__main__":
    run_residual_orthogonality()
