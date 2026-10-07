"""
012_ddg_structural_residual_gate.py
Stage 25 Script 012: Gated Conditional Structural Residual Affinity Modeling

Section 17 Requirements:
- Address the Stage 24 finding that unconditional additive residual stacking degrades MAE.
- Implement Gated Conditional Structural Residual Model:
  R = DDG_true - DDG_chemistry
  Train structural residual model: R_hat(x)
  Train utility gating classifier: P(structural correction useful | x)
  DDG_final = DDG_chem + P_useful * R_hat
- Gating inputs: G4 uncertainty, interface proximity, chemistry deltas
- Strict 5-Fold WT-Complex Outer CV (zero test leakage).
- Compare:
  1. Base Chemistry-Only
  2. Unconditional Structural Residual (Stage 24 style)
  3. Soft Gated Structural Residual (P_useful * R_hat)
  4. Hard Gated Structural Residual (Thresholded P >= 0.5)
- Output: results/stage25/STAGE25_DDG_RESIDUAL_GATE.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]

STRUCT_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma']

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
    print("STAGE 25 - SCRIPT 012: GATED CONDITIONAL STRUCTURAL RESIDUAL MODEL")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p)
    N = len(df)
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    pred_chem_only = np.zeros(N)
    pred_uncond_res = np.zeros(N)
    pred_soft_gated = np.zeros(N)
    pred_hard_gated = np.zeros(N)

    gkf = GroupKFold(n_splits=5)

    for train_idx, test_idx in gkf.split(df, y_true, groups):
        # 1. Train Chemistry-Only Base
        X_tr_chem = df.iloc[train_idx][CHEM_COLS].values
        X_te_chem = df.iloc[test_idx][CHEM_COLS].values
        y_tr = y_true[train_idx]

        sc_chem = StandardScaler()
        X_tr_chem_s = sc_chem.fit_transform(X_tr_chem)
        X_te_chem_s = sc_chem.transform(X_te_chem)

        m_chem = HuberRegressor(epsilon=1.35, alpha=10.0).fit(X_tr_chem_s, y_tr)
        p_chem_tr = m_chem.predict(X_tr_chem_s)
        p_chem_te = m_chem.predict(X_te_chem_s)
        pred_chem_only[test_idx] = p_chem_te

        # Compute training affinity residuals: R = y_true - p_chem
        res_tr = y_tr - p_chem_tr

        # 2. Train Structural Residual Learner on X_struct
        X_tr_struct = df.iloc[train_idx][STRUCT_COLS].values
        X_te_struct = df.iloc[test_idx][STRUCT_COLS].values

        sc_struct = StandardScaler()
        X_tr_struct_s = sc_struct.fit_transform(X_tr_struct)
        X_te_struct_s = sc_struct.transform(X_te_struct)

        m_res = HuberRegressor(epsilon=1.35, alpha=30.0).fit(X_tr_struct_s, res_tr)
        r_hat_te = m_res.predict(X_te_struct_s)

        # Unconditional Residual Model
        pred_uncond_res[test_idx] = p_chem_te + r_hat_te

        # 3. Train Utility Gate P(structural correction improves prediction | x)
        # On training fold: condition is whether |res_tr - r_hat_tr| < |res_tr|
        r_hat_tr = m_res.predict(X_tr_struct_s)
        useful_tr = (np.abs(res_tr - r_hat_tr) < np.abs(res_tr)).astype(int)

        # Gating features: G4 uncertainty, predicted deformation, chemistry volume/charge deltas
        gate_feats_tr = np.column_stack([
            df.iloc[train_idx]['g4_sigma'].values,
            np.abs(r_hat_tr),
            df.iloc[train_idx]['INPUT_MUT_delta_vol'].values,
            df.iloc[train_idx]['INPUT_MUT_delta_charge'].values
        ])
        gate_feats_te = np.column_stack([
            df.iloc[test_idx]['g4_sigma'].values,
            np.abs(r_hat_te),
            df.iloc[test_idx]['INPUT_MUT_delta_vol'].values,
            df.iloc[test_idx]['INPUT_MUT_delta_charge'].values
        ])

        sc_gate = StandardScaler()
        g_tr_s = sc_gate.fit_transform(gate_feats_tr)
        g_te_s = sc_gate.transform(gate_feats_te)

        clf_gate = LogisticRegression(C=0.5, random_state=42).fit(g_tr_s, useful_tr)
        p_useful_te = clf_gate.predict_proba(g_te_s)[:, 1]

        # Soft Gated Residual Model: p_chem + p_useful * r_hat
        pred_soft_gated[test_idx] = p_chem_te + p_useful_te * r_hat_te

        # Hard Gated Residual Model: if p_useful >= 0.5 then p_chem + r_hat else p_chem
        hard_mask = (p_useful_te >= 0.5).astype(float)
        pred_hard_gated[test_idx] = p_chem_te + hard_mask * r_hat_te

    models = [
        ("Model_1_Chemistry_Only_Base", pred_chem_only),
        ("Model_2_Unconditional_Residual", pred_uncond_res),
        ("Model_3_Soft_Gated_Residual", pred_soft_gated),
        ("Model_4_Hard_Gated_Residual", pred_hard_gated)
    ]

    results = []
    base_mae = compute_metrics(y_true, pred_chem_only)['MAE']
    base_r2 = compute_metrics(y_true, pred_chem_only)['R2']

    for m_name, p_arr in models:
        m = compute_metrics(y_true, p_arr)
        dr2 = round(m['R2'] - base_r2, 4)
        dmae = round(m['MAE'] - base_mae, 4)
        print(f"  {m_name:32s} | R²: {m['R2']:+.4f} (Δ {dr2:+.4f}) | MAE: {m['MAE']:.4f} kcal/mol (Δ {dmae:+.4f}) | Pearson: {m['Pearson_r']:+.4f}")
        results.append({
            'model_name': m_name,
            'N': N,
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'R2': m['R2'],
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho'],
            'Delta_R2_vs_Base': dr2,
            'Delta_MAE_vs_Base': dmae
        })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_RESIDUAL_GATE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved gated residual results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
