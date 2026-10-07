"""
009_ddg_latent_biological_effect.py
Stage 25 Script 009: Latent Biological Effect Decomposition for ΔΔG Affinity Modeling

Section 13 & 14 Requirements:
- Explicitly model affinity observations as:
  Observed ddG = Biological effect (z_bio) + Assay context offset + residual noise
- Construct latent biological effect z_bio from:
  * Mutation chemistry (delta charge, volume, polarity, flexibility, aromaticity)
  * Interface perturbation (G4 deformation, C-alpha displacement, contact loss/gain)
  * Electrostatic and structural uncertainty
- Fit calibration:
  pred_ddg = a * z_bio + b + assay_adjustment
- Evaluated strictly under 5-Fold WT-Complex CV (zero complex or assay leakage).
- Output: results/stage25/STAGE25_DDG_LATENT_BIO.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]

STRUCT_COLS = [
    'g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma',
    'v0_pred_deform', 'v0_pred_ca', 'v0_prob_loss', 'v0_prob_gain', 'v0_sigma',
    'r3_pred_deform'
]

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4)
    }

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 009: LATENT BIOLOGICAL EFFECT AFFINITY MODELING")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p)
    N = len(df)
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    # Candidate 1: Chemistry-Only Baseline (Parsimonious Linear Huber)
    pred_chem_only = np.zeros(N)
    # Candidate 2: Chemistry + Direct Structural Concatenation
    pred_direct_concat = np.zeros(N)
    # Candidate 3: Two-Stage Latent Bio Effect (z_bio + calibrated shrinkage)
    pred_latent_bio = np.zeros(N)
    # Candidate 4: Latent Bio + Quality-Tier Context Calibration
    pred_latent_calibrated = np.zeros(N)

    gkf = GroupKFold(n_splits=5)

    for train_idx, test_idx in gkf.split(df, y_true, groups):
        # 1. Chemistry Baseline
        X_tr_chem = df.iloc[train_idx][CHEM_COLS].values
        X_te_chem = df.iloc[test_idx][CHEM_COLS].values
        y_tr = y_true[train_idx]

        sc_chem = StandardScaler()
        X_tr_chem_s = sc_chem.fit_transform(X_tr_chem)
        X_te_chem_s = sc_chem.transform(X_te_chem)

        m_chem = HuberRegressor(epsilon=1.35, alpha=10.0)
        m_chem.fit(X_tr_chem_s, y_tr)
        pred_chem_only[test_idx] = m_chem.predict(X_te_chem_s)

        # 2. Direct Concat
        X_tr_all = df.iloc[train_idx][CHEM_COLS + STRUCT_COLS].values
        X_te_all = df.iloc[test_idx][CHEM_COLS + STRUCT_COLS].values
        sc_all = StandardScaler()
        X_tr_all_s = sc_all.fit_transform(X_tr_all)
        X_te_all_s = sc_all.transform(X_te_all)

        m_concat = HuberRegressor(epsilon=1.35, alpha=20.0)
        m_concat.fit(X_tr_all_s, y_tr)
        pred_direct_concat[test_idx] = m_concat.predict(X_te_all_s)

        # 3. Latent Biological Effect Model
        # z_bio combines structural disruption and chemistry through a regularized latent projection
        sc_struct = StandardScaler()
        X_tr_struct_s = sc_struct.fit_transform(df.iloc[train_idx][STRUCT_COLS].values)
        X_te_struct_s = sc_struct.transform(df.iloc[test_idx][STRUCT_COLS].values)

        # Train biological structural impact estimator on training fold
        m_struct_bio = Ridge(alpha=50.0).fit(X_tr_struct_s, y_tr)
        z_bio_tr = m_struct_bio.predict(X_tr_struct_s)
        z_bio_te = m_struct_bio.predict(X_te_struct_s)

        # Blend z_bio with chemistry via shrinkage calibration:
        # y_hat = w_chem * y_chem + w_bio * z_bio
        # Fit optimal weights with positive constraint on training fold
        X_blend_tr = np.column_stack([m_chem.predict(X_tr_chem_s), z_bio_tr])
        X_blend_te = np.column_stack([pred_chem_only[test_idx], z_bio_te])

        calibrator = Ridge(alpha=5.0, positive=True).fit(X_blend_tr, y_tr)
        pred_latent_bio[test_idx] = calibrator.predict(X_blend_te)

        # 4. Latent Bio + Quality-Tier Context Calibration
        # Weighting by quality tier in training fold:
        tier_weights = np.where(df.iloc[train_idx]['quality_tier'] == 'GOLD', 1.5, 0.8)
        calibrator_tier = Ridge(alpha=5.0, positive=True).fit(X_blend_tr, y_tr, sample_weight=tier_weights)
        pred_latent_calibrated[test_idx] = calibrator_tier.predict(X_blend_te)

    models = [
        ("Model_A_Chemistry_Only_Baseline", pred_chem_only),
        ("Model_B_Direct_Structural_Concat", pred_direct_concat),
        ("Model_C_Latent_Biological_Effect", pred_latent_bio),
        ("Model_D_Latent_Bio_Tier_Calibrated", pred_latent_calibrated)
    ]

    results = []
    base_mae = compute_metrics(y_true, pred_chem_only)['MAE']
    base_r2 = compute_metrics(y_true, pred_chem_only)['R2']

    for m_name, p_arr in models:
        m = compute_metrics(y_true, p_arr)
        dr2 = round(m['R2'] - base_r2, 4)
        dmae = round(m['MAE'] - base_mae, 4)
        print(f"  {m_name:36s} | R²: {m['R2']:+.4f} (Δ {dr2:+.4f}) | MAE: {m['MAE']:.4f} kcal/mol (Δ {dmae:+.4f}) | Pearson: {m['Pearson_r']:+.4f}")
        results.append({
            'model_architecture': m_name,
            'N': N,
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'R2': m['R2'],
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho'],
            'Delta_R2_vs_Chem': dr2,
            'Delta_MAE_vs_Chem': dmae
        })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_LATENT_BIO.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved latent biological effect results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
