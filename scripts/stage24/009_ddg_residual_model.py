"""
009_ddg_residual_model.py
Stage 24 Script 009: Structural Residual Affinity Modeling for ΔΔG Prediction

Section 12 Requirements:
- Use Chemistry-Only as the base affinity model
- For each outer fold of 5-Fold WT-Complex CV:
  1. Train chemistry model on training fold
  2. Generate inner training OOF chemistry predictions
  3. Compute training affinity residuals: residual_ddg = y_ddg - pred_chem
  4. Train structural residual model on (X_struct, residual_ddg)
  5. Final prediction: pred_final = pred_chem + pred_residual
- Candidate residual learners:
  * Ridge Residual Learner
  * Huber Robust Residual Learner
  * ElasticNet Regularized Residual Learner
  * Shallow Gradient-Boosted Residual Learner
- Strict nested outer-fold holdout preservation
- Output: results/stage24/STAGE24_DDG_RESIDUAL_MODEL.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]

STRUCT_COLS_G4 = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma']
STRUCT_COLS_V0 = ['v0_pred_deform', 'v0_pred_ca', 'v0_prob_loss', 'v0_prob_gain', 'v0_sigma']
STRUCT_COLS_ALL = STRUCT_COLS_G4 + STRUCT_COLS_V0 + ['r3_pred_deform', 'r3_sigma']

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
    print("STAGE 24 - SCRIPT 009: ΔΔG STRUCTURAL RESIDUAL MODELING")
    print("=" * 80)

    rep_path = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(rep_path)
    N = len(df)
    y_ddg = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    # Outer 5-Fold WT-Complex Split (Exact Stage 23 holdout)
    gkf_outer = GroupKFold(n_splits=5)
    outer_splits = list(gkf_outer.split(df, groups=groups))

    # Baseline Chemistry-Only predictions
    pred_chem_oof = np.zeros(N)

    # 1. First obtain pure Chemistry-Only OOF outer predictions
    for tr, te in outer_splits:
        sc_c = StandardScaler()
        X_tr_c = sc_c.fit_transform(df[CHEM_COLS].values[tr])
        X_te_c = sc_c.transform(df[CHEM_COLS].values[te])
        reg_c = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0)
        reg_c.fit(X_tr_c, y_ddg[tr])
        pred_chem_oof[te] = reg_c.predict(X_te_c)

    chem_base_mets = compute_metrics(y_ddg, pred_chem_oof)
    print(f"Chemistry-Only Baseline: MAE={chem_base_mets['MAE']:.4f}, RMSE={chem_base_mets['RMSE']:.4f}, R2={chem_base_mets['R2']:+.4f}, r={chem_base_mets['Pearson_r']:+.4f}")

    # 2. Test candidate structural residual models
    residual_candidates = {
        'Residual_Ridge_Alpha10': Ridge(alpha=10.0),
        'Residual_Ridge_Alpha50': Ridge(alpha=50.0),
        'Residual_Huber_Robust': HuberRegressor(max_iter=300, epsilon=1.35, alpha=10.0),
        'Residual_ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        'Residual_Shallow_GB': HistGradientBoostingRegressor(max_depth=2, max_iter=25, min_samples_leaf=10, random_state=42)
    }

    records = [{
        'model_architecture': 'Baseline_Chemistry_Only',
        'residual_learner': 'NONE',
        'structural_inputs': 'NONE',
        **chem_base_mets,
        'Delta_R2_vs_Chem': 0.0,
        'Delta_MAE_vs_Chem': 0.0
    }]

    for struct_set_name, struct_feats in [('G4_Features', STRUCT_COLS_G4), ('All_Structural_Features', STRUCT_COLS_ALL)]:
        print(f"\n--- Testing Structural Residual Learners with {struct_set_name} ---")
        X_struct = df[struct_feats].values

        for res_name, res_learner in residual_candidates.items():
            final_preds = np.zeros(N)

            for tr, te in outer_splits:
                # Nested inner training folds to obtain chemistry training residuals
                inner_gkf = GroupKFold(n_splits=min(4, len(np.unique(groups[tr]))))
                tr_chem_oof = np.zeros(len(tr))

                for in_tr, in_val in inner_gkf.split(df.iloc[tr], groups=groups[tr]):
                    sc_in = StandardScaler()
                    X_in_tr = sc_in.fit_transform(df[CHEM_COLS].values[tr[in_tr]])
                    X_in_val = sc_in.transform(df[CHEM_COLS].values[tr[in_val]])
                    reg_in = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0)
                    reg_in.fit(X_in_tr, y_ddg[tr[in_tr]])
                    tr_chem_oof[in_val] = reg_in.predict(X_in_val)

                # Compute pure training residual
                tr_residuals = y_ddg[tr] - tr_chem_oof

                # Fit chemistry model on full outer training partition
                sc_c = StandardScaler()
                X_tr_c = sc_c.fit_transform(df[CHEM_COLS].values[tr])
                X_te_c = sc_c.transform(df[CHEM_COLS].values[te])
                reg_c = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0)
                reg_c.fit(X_tr_c, y_ddg[tr])
                te_pred_chem = reg_c.predict(X_te_c)

                # Fit structural residual model on training residuals
                sc_s = StandardScaler()
                X_tr_s = sc_s.fit_transform(X_struct[tr])
                X_te_s = sc_s.transform(X_struct[te])

                res_learner.fit(X_tr_s, tr_residuals)
                te_pred_residual = res_learner.predict(X_te_s)

                # Final combined prediction = chemistry + structural residual
                final_preds[te] = te_pred_chem + te_pred_residual

            mets = compute_metrics(y_ddg, final_preds)
            d_r2 = round(mets['R2'] - chem_base_mets['R2'], 4)
            d_mae = round(mets['MAE'] - chem_base_mets['MAE'], 4)

            print(f"  {res_name:24s} | R2={mets['R2']:+.4f} (Δ={d_r2:+.4f}) | MAE={mets['MAE']:.4f} (Δ={d_mae:+.4f}) | r={mets['Pearson_r']:+.4f}")

            records.append({
                'model_architecture': 'Chem_Plus_Structural_Residual',
                'residual_learner': res_name,
                'structural_inputs': struct_set_name,
                **mets,
                'Delta_R2_vs_Chem': d_r2,
                'Delta_MAE_vs_Chem': d_mae
            })

    df_out = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE24_DDG_RESIDUAL_MODEL.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] DeltaDeltaG residual benchmark saved to {out_csv}")

if __name__ == "__main__":
    main()
