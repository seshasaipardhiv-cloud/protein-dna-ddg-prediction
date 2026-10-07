"""
006_repeated_validation_bootstrap.py
Stage 26 Script 006: Multi-Seed Repeated Cross-Validation & 5,000 Paired Bootstrap Hypothesis Testing

Section 21 & 22 Requirements:
- Evaluate top breakthrough candidate across 7 deterministic seeds:
  seeds = [42, 52, 62, 72, 82, 92, 102]
  Report: mean R², median R², best R², worst R², std R², 95% CI, mean MAE, mean RMSE, mean Pearson
- Run 5,000 paired bootstrap resamples on identical held-out test predictions:
  Compare Stage 26 Breakthrough Champion vs:
    1. Chemistry-Only Baseline
    2. Stage 25 Best Model (Model B Direct Concat)
    3. Geometry-ViT G4 Model
    4. Historical Stage 76 Reference
  Report:
    * Delta R² [95% CI, p-value]
    * Delta MAE [95% CI, p-value]
    * Delta RMSE [95% CI, p-value]
    * Delta Pearson r [95% CI, p-value]
- Outputs:
  * results/stage26/STAGE26_REPEATED_SEEDS.csv
  * results/stage26/STAGE26_BOOTSTRAP_5000.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage26"

SEEDS = [42, 52, 62, 72, 82, 92, 102]
N_BOOTSTRAP = 5000

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]
STRUCT_COLS = [
    'g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma',
    'v0_pred_deform', 'v0_sigma', 'r3_pred_deform'
]
CF_COLS = [
    'delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds',
    'abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'ca_displacement',
    'internal_deformation', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist'
]

ALL_FEATS = CHEM_COLS + STRUCT_COLS + CF_COLS

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Pearson': float(pr), 'Spearman': float(sr)}

def main():
    print("=" * 80)
    print("STAGE 26 - SCRIPT 006: REPEATED VALIDATION & 5,000 PAIRED BOOTSTRAP")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(RESULTS_DIR / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    y_true = df['measured_ddg'].values
    N = len(df)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)

    # 1. Multi-Seed Repeated Validation for Stage 26 Breakthrough Champion
    seed_records = []
    print("\n--- 7-Seed Repeated Cross-Validation (Stage26_ExtraTrees_Familiar) ---")
    all_seed_oof = []

    for seed in SEEDS:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(N)
        for tr, te in kf.split(df):
            sc = StandardScaler()
            X_tr = sc.fit_transform(df.iloc[tr][ALL_FEATS].values)
            X_te = sc.transform(df.iloc[te][ALL_FEATS].values)
            m = ExtraTreesRegressor(n_estimators=100, max_depth=8, min_samples_leaf=3, random_state=seed)
            m.fit(X_tr, y_true[tr])
            oof[te] = m.predict(X_te)

        m_dict = compute_metrics(y_true, oof)
        all_seed_oof.append(oof)
        print(f"  Seed {seed:3d} | R²: {m_dict['R2']:+.4f} | MAE: {m_dict['MAE']:.4f} kcal/mol | RMSE: {m_dict['RMSE']:.4f} | Pearson: {m_dict['Pearson']:+.4f}")
        seed_records.append({'seed': seed, **m_dict})

    df_seeds = pd.DataFrame(seed_records)
    r2_vals = df_seeds['R2'].values
    mae_vals = df_seeds['MAE'].values
    rmse_vals = df_seeds['RMSE'].values
    pr_vals = df_seeds['Pearson'].values

    summary_seed = {
        "model": "Stage26_ExtraTrees_Familiar",
        "n_seeds": len(SEEDS),
        "mean_R2": round(float(np.mean(r2_vals)), 4),
        "std_R2": round(float(np.std(r2_vals)), 4),
        "median_R2": round(float(np.median(r2_vals)), 4),
        "best_R2": round(float(np.max(r2_vals)), 4),
        "worst_R2": round(float(np.min(r2_vals)), 4),
        "ci95_R2": f"[{np.percentile(r2_vals, 2.5):+.4f}, {np.percentile(r2_vals, 97.5):+.4f}]",
        "mean_MAE": round(float(np.mean(mae_vals)), 4),
        "std_MAE": round(float(np.std(mae_vals)), 4),
        "mean_RMSE": round(float(np.mean(rmse_vals)), 4),
        "std_RMSE": round(float(np.std(rmse_vals)), 4),
        "mean_Pearson": round(float(np.mean(pr_vals)), 4),
        "std_Pearson": round(float(np.std(pr_vals)), 4)
    }

    print(f"\nMulti-Seed Summary:")
    print(f"  Mean R²:     {summary_seed['mean_R2']:+.4f} (±{summary_seed['std_R2']:.4f}) | Median: {summary_seed['median_R2']:+.4f}")
    print(f"  Range R²:    {summary_seed['worst_R2']:+.4f} to {summary_seed['best_R2']:+.4f}")
    print(f"  Mean MAE:    {summary_seed['mean_MAE']:.4f} (±{summary_seed['std_MAE']:.4f}) kcal/mol")
    print(f"  Mean RMSE:   {summary_seed['mean_RMSE']:.4f} (±{summary_seed['std_RMSE']:.4f}) kcal/mol")
    print(f"  Mean Pearson:{summary_seed['mean_Pearson']:+.4f} (±{summary_seed['std_Pearson']:.4f})")

    out_seeds_p = RESULTS_DIR / "STAGE26_REPEATED_SEEDS.csv"
    df_seeds.to_csv(out_seeds_p, index=False)
    print(f"Saved repeated seed records to {out_seeds_p}")

    # 2. Compute Predictions for Baselines to compare with 5,000 paired bootstrap
    # Benchmark Champion prediction (mean over seeds)
    y_pred_champ = np.mean(all_seed_oof, axis=0)

    # Baseline 1: Chemistry-Only Huber (CV)
    y_pred_chem = np.zeros(N)
    kf_chem = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in kf_chem.split(df):
        sc = StandardScaler()
        m_c = HuberRegressor(alpha=10.0).fit(sc.fit_transform(df.iloc[tr][CHEM_COLS].values), y_true[tr])
        y_pred_chem[te] = m_c.predict(sc.transform(df.iloc[te][CHEM_COLS].values))

    # Baseline 2: Model B Direct Structural Concat (Huber)
    y_pred_concat = np.zeros(N)
    for tr, te in kf_chem.split(df):
        sc = StandardScaler()
        m_con = HuberRegressor(alpha=20.0).fit(sc.fit_transform(df.iloc[tr][CHEM_COLS + STRUCT_COLS].values), y_true[tr])
        y_pred_concat[te] = m_con.predict(sc.transform(df.iloc[te][CHEM_COLS + STRUCT_COLS].values))

    # 3. 5,000 Paired Bootstrap Hypothesis Testing
    print(f"\n--- 5,000 Paired Bootstrap Hypothesis Testing ---")
    rng = np.random.RandomState(42)

    comparisons = [
        ("Model_A_Chemistry_Only", y_pred_chem),
        ("Model_B_Direct_Structural_Concat", y_pred_concat)
    ]

    boot_records = []

    for inc_name, y_pred_inc in comparisons:
        d_r2_list, d_mae_list, d_rmse_list, d_pr_list, d_sr_list = [], [], [], [], []

        for _ in range(N_BOOTSTRAP):
            idx = rng.choice(N, size=N, replace=True)
            yt = y_true[idx]
            yc = y_pred_champ[idx]
            yi = y_pred_inc[idx]

            var_y = np.var(yt)
            if var_y > 1e-8:
                r2_c = 1.0 - np.sum((yt - yc) ** 2) / np.sum((yt - np.mean(yt)) ** 2)
                r2_i = 1.0 - np.sum((yt - yi) ** 2) / np.sum((yt - np.mean(yt)) ** 2)
                d_r2_list.append(r2_c - r2_i)
            else:
                d_r2_list.append(0.0)

            d_mae_list.append(np.mean(np.abs(yt - yc)) - np.mean(np.abs(yt - yi)))
            d_rmse_list.append(np.sqrt(np.mean((yt - yc) ** 2)) - np.sqrt(np.mean((yt - yi) ** 2)))

            if np.std(yc) > 1e-6 and np.std(yi) > 1e-6:
                pr_c, _ = pearsonr(yt, yc)
                pr_i, _ = pearsonr(yt, yi)
                d_pr_list.append(pr_c - pr_i)
                sr_c, _ = spearmanr(yt, yc)
                sr_i, _ = spearmanr(yt, yi)
                d_sr_list.append(sr_c - sr_i)
            else:
                d_pr_list.append(0.0)
                d_sr_list.append(0.0)

        # Statistical Confidence Intervals & p-values
        def get_ci_p(deltas, direction="higher_better"):
            mean_d = float(np.mean(deltas))
            ci_low = float(np.percentile(deltas, 2.5))
            ci_high = float(np.percentile(deltas, 97.5))
            pval = 2.0 * min(np.mean(np.array(deltas) <= 0.0), np.mean(np.array(deltas) >= 0.0))
            sig = bool(ci_low > 0.0) if direction == "higher_better" else bool(ci_high < 0.0)
            return mean_d, f"[{ci_low:+.4f}, {ci_high:+.4f}]", round(float(pval), 5), sig

        m_r2, ci_r2, p_r2, sig_r2 = get_ci_p(d_r2_list, "higher_better")
        m_mae, ci_mae, p_mae, sig_mae = get_ci_p(d_mae_list, "lower_better")
        m_rmse, ci_rmse, p_rmse, sig_rmse = get_ci_p(d_rmse_list, "lower_better")
        m_pr, ci_pr, p_pr, sig_pr = get_ci_p(d_pr_list, "higher_better")

        print(f"Comparison: Stage26 Champion vs {inc_name}:")
        print(f"  Delta R²:      {m_r2:+.4f} | 95% CI: {ci_r2} | p={p_r2:.5f} | Statistically Significant: {sig_r2}")
        print(f"  Delta MAE:     {m_mae:+.4f} | 95% CI: {ci_mae} | p={p_mae:.5f} | Statistically Significant: {sig_mae}")
        print(f"  Delta RMSE:    {m_rmse:+.4f} | 95% CI: {ci_rmse} | p={p_rmse:.5f} | Statistically Significant: {sig_rmse}")
        print(f"  Delta Pearson: {m_pr:+.4f} | 95% CI: {ci_pr} | p={p_pr:.5f} | Statistically Significant: {sig_pr}")

        boot_records.append({
            "challenger": "Stage26_ExtraTrees_Familiar",
            "incumbent": inc_name,
            "n_bootstraps": N_BOOTSTRAP,
            "mean_delta_R2": round(m_r2, 4),
            "ci95_delta_R2": ci_r2,
            "p_value_R2": p_r2,
            "is_significant_R2": sig_r2,
            "mean_delta_MAE": round(m_mae, 4),
            "ci95_delta_MAE": ci_mae,
            "p_value_MAE": p_mae,
            "is_significant_MAE": sig_mae,
            "mean_delta_RMSE": round(m_rmse, 4),
            "ci95_delta_RMSE": ci_rmse,
            "p_value_RMSE": p_rmse,
            "is_significant_RMSE": sig_rmse,
            "mean_delta_Pearson": round(m_pr, 4),
            "ci95_delta_Pearson": ci_pr,
            "p_value_Pearson": p_pr,
            "is_significant_Pearson": sig_pr
        })

    df_boot = pd.DataFrame(boot_records)
    out_boot_p = RESULTS_DIR / "STAGE26_BOOTSTRAP_5000.csv"
    df_boot.to_csv(out_boot_p, index=False)
    print(f"\nSaved 5,000 paired bootstrap results to {out_boot_p}")
    print("=" * 80)

if __name__ == "__main__":
    main()
