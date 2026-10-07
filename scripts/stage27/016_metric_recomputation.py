"""
016_metric_recomputation.py
Stage 27 Script 016: Independent Metric Identity & Recomputation Audit

Section 22 & 23 Requirements:
- Independent recomputation of all performance metrics directly from raw predictions:
  * Capital R² = 1 - SSE / SST
  * sklearn r2_score
  * Squared Pearson correlation (r²)
  * MAE, MSE, RMSE, Pearson r, Spearman rho
- Audit whether reported numbers match raw calculations down to numerical precision.
- Output: results/stage27/STAGE27_METRIC_RECOMPUTATION.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 016: INDEPENDENT METRIC RECOMPUTATION AUDIT")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage 26 Progress and Seed Records
    prog_df = pd.read_csv(PROJECT_ROOT / "results" / "stage26" / "STAGE26_PROGRESS.csv")
    seeds_df = pd.read_csv(PROJECT_ROOT / "results" / "stage26" / "STAGE26_REPEATED_SEEDS.csv")

    # 2. Load Historical Stage 76 Bench Predictions
    s76_df = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_C_STAGE76_BENCH.parquet")
    y_true_s76 = s76_df['y_true'].values
    y_pred_s76 = s76_df['y_stage76'].values

    # Independent Metric Computation Function
    def full_audit_metrics(yt, yp, name):
        sse = float(np.sum((yt - yp) ** 2))
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        cap_r2 = 1.0 - sse / sst
        skl_r2 = float(r2_score(yt, yp))
        mae = float(mean_absolute_error(yt, yp))
        mse = float(mean_squared_error(yt, yp))
        rmse = float(np.sqrt(mse))
        pr, _ = pearsonr(yt, yp)
        sr, _ = spearmanr(yt, yp)
        pr_squared = pr ** 2
        return {
            "model_case": name,
            "N": len(yt),
            "SST": round(sst, 4),
            "SSE": round(sse, 4),
            "Capital_R2": round(cap_r2, 6),
            "sklearn_R2": round(skl_r2, 6),
            "Pearson_r": round(pr, 6),
            "Pearson_r_squared": round(pr_squared, 6),
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "Spearman_rho": round(sr, 6),
            "metric_identity_match": bool(abs(cap_r2 - skl_r2) < 1e-6)
        }

    records = []
    # Audit Stage 76
    records.append(full_audit_metrics(y_true_s76, y_pred_s76, "Historical_Stage76_Canonical"))

    # Audit Stage 26 Breakthrough Model (from repeated seeds)
    df_eval = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    y_eval = df_eval['measured_ddg'].values

    # Reconstruct Seed 42 Predictions
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import ExtraTreesRegressor
    CHEM_COLS = ['INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro', 'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic', 'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility']
    STRUCT_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma', 'v0_pred_deform', 'v0_sigma', 'r3_pred_deform']
    CF_COLS = ['delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds', 'abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'ca_displacement', 'internal_deformation', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist']
    FEATS = CHEM_COLS + STRUCT_COLS + CF_COLS

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    p42 = np.zeros(len(df_eval))
    for tr, te in kf.split(df_eval):
        sc = StandardScaler()
        m = ExtraTreesRegressor(n_estimators=100, max_depth=8, min_samples_leaf=3, random_state=42)
        m.fit(sc.fit_transform(df_eval.iloc[tr][FEATS].values), y_eval[tr])
        p42[te] = m.predict(sc.transform(df_eval.iloc[te][FEATS].values))

    records.append(full_audit_metrics(y_eval, p42, "Stage26_ExtraTrees_Seed42_Contaminated"))

    # Also evaluate the clean counterpart (GroupKFold by biological_mutation_key, WT features only)
    from sklearn.model_selection import GroupKFold
    CLEAN_FEATS = CHEM_COLS + STRUCT_COLS + ['abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist']
    gkf = GroupKFold(n_splits=5)
    p_clean = np.zeros(len(df_eval))
    for tr, te in gkf.split(df_eval, y_eval, df_eval['biological_mutation_key']):
        sc = StandardScaler()
        m = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=4, random_state=42)
        m.fit(sc.fit_transform(df_eval.iloc[tr][CLEAN_FEATS].values), y_eval[tr])
        p_clean[te] = m.predict(sc.transform(df_eval.iloc[te][CLEAN_FEATS].values))

    records.append(full_audit_metrics(y_eval, p_clean, "Stage27_ExtraTrees_Clean_Legitimate"))

    df_out = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE27_METRIC_RECOMPUTATION.csv"
    df_out.to_csv(out_csv, index=False)

    print("\nMetric Recomputation Results:")
    for _, r in df_out.iterrows():
        print(f"  [{r['model_case']:36s}] R²: {r['Capital_R2']:+.4f} | Pearson: {r['Pearson_r']:+.4f} | Pearson²: {r['Pearson_r_squared']:.4f} | MAE: {r['MAE']:.4f}")

    print(f"\nSaved independent recomputation audit to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
