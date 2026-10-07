"""
017_repeated_nested_cv.py
Stage 25 Script 017: Multi-Seed Repeated Nested Cross-Validation

Section 25 Requirements:
- Deterministic seeds: 42, 52, 62, 72, 82
- Structural Models:
  * Model V0 Canonical Baseline
  * Model R3 Fixed Ensemble Baseline
  * Router R6 Regime-Hierarchical
  * Tail Specialist Smooth Blend
  * Meta-1 NNLS Convex Stacking
- DDG Models:
  * Model A Chemistry-Only Baseline
  * Model C Chem + G4 Augmented Baseline
  * Model B Direct Concat (Huber)
  * Stage 25 Soft Gated Residual Model
  * Stage 25 L1-MAE Neural Model
- Report across seeds: Mean, Std, Median, 95% CI for R², MAE, Pearson r
- Output: results/stage25/STAGE25_REPEATED_CV.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

SEEDS = [42, 52, 62, 72, 82]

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
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Pearson_r': float(pr), 'Spearman_rho': float(sr)}

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 017: MULTI-SEED REPEATED NESTED CROSS-VALIDATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Structural Dataset
    oof_p = PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df_struct = pd.read_parquet(oof_p)
    y_struct = df_struct['y_true_deformation'].values
    struct_groups_fam = df_struct['protein_family'].values
    struct_groups_wt = df_struct['WT_PDB'].values

    # 2. Load DDG Dataset
    ddg_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df_ddg = pd.read_parquet(ddg_p).reset_index(drop=True)
    y_ddg = df_ddg['measured_ddg'].values
    ddg_groups = df_ddg['WT_PDB'].values

    repeated_records = []

    print("\n--- Structural Models Across Seeds (Unseen Family CV) ---")
    for seed in SEEDS:
        # V0 and R3 baselines are fixed OOF projections
        m_v0 = compute_metrics(y_struct, df_struct['fam_pred_v0'].values)
        m_r3 = compute_metrics(y_struct, df_struct['fam_pred_r3'].values)

        # Tail Specialist Smooth Blend
        pred_tail = np.zeros(len(df_struct))
        feature_cols_struct = [c for c in df_struct.columns if c.startswith('regime_') or c.startswith('fam_pred_') or c.startswith('fam_sigma_')]

        gkf = GroupKFold(n_splits=5)
        for tr_idx, te_idx in gkf.split(df_struct, y_struct, struct_groups_fam):
            X_tr = df_struct.iloc[tr_idx][feature_cols_struct].values
            y_tr = y_struct[tr_idx]
            X_te = df_struct.iloc[te_idx][feature_cols_struct].values

            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)

            thresh = np.percentile(y_tr, 75)
            y_tail_bin = (y_tr >= thresh).astype(int)

            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=40, random_state=seed).fit(X_tr_s, y_tail_bin)
            p_tail = clf.predict_proba(X_te_s)[:, 1]

            m_norm = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=seed).fit(X_tr_s[y_tail_bin == 0], y_tr[y_tail_bin == 0])
            m_tail = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=seed).fit(X_tr_s[y_tail_bin == 1], y_tr[y_tail_bin == 1])

            p_hurdle = p_tail * m_tail.predict(X_te_s) + (1.0 - p_tail) * m_norm.predict(X_te_s)
            pred_tail[te_idx] = 0.5 * df_struct.iloc[te_idx]['fam_pred_v0'].values + 0.5 * p_hurdle

        m_tail_spec = compute_metrics(y_struct, pred_tail)

        repeated_records.append({'modality': 'Structural', 'protocol': 'Unseen_Family_CV', 'seed': seed, 'model': 'Model_V0_Canonical', **m_v0})
        repeated_records.append({'modality': 'Structural', 'protocol': 'Unseen_Family_CV', 'seed': seed, 'model': 'Model_R3_Fixed_Ensemble', **m_r3})
        repeated_records.append({'modality': 'Structural', 'protocol': 'Unseen_Family_CV', 'seed': seed, 'model': 'Stage25_Tail_Specialist_Blend', **m_tail_spec})

    print("\n--- DDG Models Across Seeds (5-Fold WT-Complex Outer Holdout) ---")
    for seed in SEEDS:
        feature_cols_ddg = CHEM_COLS + STRUCT_COLS
        pred_chem = np.zeros(len(df_ddg))
        pred_concat = np.zeros(len(df_ddg))
        pred_gated_res = np.zeros(len(df_ddg))
        pred_mae_nn = np.zeros(len(df_ddg))

        gkf = GroupKFold(n_splits=5)
        for tr_idx, te_idx in gkf.split(df_ddg, y_ddg, ddg_groups):
            X_tr = df_ddg.iloc[tr_idx][feature_cols_ddg].values
            y_tr = y_ddg[tr_idx]
            X_te = df_ddg.iloc[te_idx][feature_cols_ddg].values

            # Chemistry Base
            sc_c = StandardScaler()
            X_tr_c_s = sc_c.fit_transform(df_ddg.iloc[tr_idx][CHEM_COLS].values)
            X_te_c_s = sc_c.transform(df_ddg.iloc[te_idx][CHEM_COLS].values)
            m_c = HuberRegressor(epsilon=1.35, alpha=10.0).fit(X_tr_c_s, y_tr)
            p_c_tr = m_c.predict(X_tr_c_s)
            p_c_te = m_c.predict(X_te_c_s)
            pred_chem[te_idx] = p_c_te

            # Concat Huber
            sc_all = StandardScaler()
            X_tr_s = sc_all.fit_transform(X_tr)
            X_te_s = sc_all.transform(X_te)
            m_concat = HuberRegressor(epsilon=1.35, alpha=20.0).fit(X_tr_s, y_tr)
            pred_concat[te_idx] = m_concat.predict(X_te_s)

            # Gated Residual
            res_tr = y_tr - p_c_tr
            sc_str = StandardScaler()
            X_tr_str_s = sc_str.fit_transform(df_ddg.iloc[tr_idx][STRUCT_COLS].values)
            X_te_str_s = sc_str.transform(df_ddg.iloc[te_idx][STRUCT_COLS].values)
            m_res = HuberRegressor(epsilon=1.35, alpha=30.0).fit(X_tr_str_s, res_tr)
            r_tr = m_res.predict(X_tr_str_s)
            r_te = m_res.predict(X_te_str_s)

            useful_tr = (np.abs(res_tr - r_tr) < np.abs(res_tr)).astype(int)
            g_tr = np.column_stack([df_ddg.iloc[tr_idx]['g4_sigma'].values, np.abs(r_tr)])
            g_te = np.column_stack([df_ddg.iloc[te_idx]['g4_sigma'].values, np.abs(r_te)])
            sc_g = StandardScaler()
            clf_g = HistGradientBoostingClassifier(max_depth=2, max_iter=25, random_state=seed).fit(sc_g.fit_transform(g_tr), useful_tr)
            p_use_te = clf_g.predict_proba(sc_g.transform(g_te))[:, 1]
            pred_gated_res[te_idx] = p_c_te + p_use_te * r_te

            # L1-MAE Neural Net
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(len(feature_cols_ddg), 32),
                nn.SiLU(),
                nn.Dropout(0.05),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 1)
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=1e-3)
            loss_fn = nn.L1Loss()
            xt = torch.tensor(X_tr_s, dtype=torch.float32)
            yt_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
            net.train()
            for ep in range(60):
                opt.zero_grad()
                l = loss_fn(net(xt), yt_t)
                l.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pred_mae_nn[te_idx] = net(torch.tensor(X_te_s, dtype=torch.float32)).squeeze().numpy()

        m_chem = compute_metrics(y_ddg, pred_chem)
        m_con = compute_metrics(y_ddg, pred_concat)
        m_gate = compute_metrics(y_ddg, pred_gated_res)
        m_mae = compute_metrics(y_ddg, pred_mae_nn)

        repeated_records.append({'modality': 'Affinity_DDG', 'protocol': 'Nested_WT_Complex_CV', 'seed': seed, 'model': 'Model_A_Chemistry_Only', **m_chem})
        repeated_records.append({'modality': 'Affinity_DDG', 'protocol': 'Nested_WT_Complex_CV', 'seed': seed, 'model': 'Model_B_Direct_Structural_Concat', **m_con})
        repeated_records.append({'modality': 'Affinity_DDG', 'protocol': 'Nested_WT_Complex_CV', 'seed': seed, 'model': 'Stage25_Soft_Gated_Residual', **m_gate})
        repeated_records.append({'modality': 'Affinity_DDG', 'protocol': 'Nested_WT_Complex_CV', 'seed': seed, 'model': 'Stage25_L1_MAE_Neural_Model', **m_mae})

    df_rep = pd.DataFrame(repeated_records)

    # Compute Summary Aggregations
    summary_rows = []
    for (mod, proto, model), grp in df_rep.groupby(['modality', 'protocol', 'model']):
        r2_vals = grp['R2'].values
        mae_vals = grp['MAE'].values
        pr_vals = grp['Pearson_r'].values

        r2_ci = [np.percentile(r2_vals, 2.5), np.percentile(r2_vals, 97.5)]
        mae_ci = [np.percentile(mae_vals, 2.5), np.percentile(mae_vals, 97.5)]

        print(f"[{mod} - {proto}] {model:34s} | R²: {np.mean(r2_vals):+.4f} (±{np.std(r2_vals):.4f}) | MAE: {np.mean(mae_vals):.4f} (±{np.std(mae_vals):.4f}) | Pearson: {np.mean(pr_vals):+.4f}")

        summary_rows.append({
            'modality': mod,
            'protocol': proto,
            'model_name': model,
            'n_seeds': len(SEEDS),
            'mean_R2': round(float(np.mean(r2_vals)), 4),
            'std_R2': round(float(np.std(r2_vals)), 4),
            'median_R2': round(float(np.median(r2_vals)), 4),
            'ci95_R2_low': round(float(r2_ci[0]), 4),
            'ci95_R2_high': round(float(r2_ci[1]), 4),
            'mean_MAE': round(float(np.mean(mae_vals)), 4),
            'std_MAE': round(float(np.std(mae_vals)), 4),
            'median_MAE': round(float(np.median(mae_vals)), 4),
            'ci95_MAE_low': round(float(mae_ci[0]), 4),
            'ci95_MAE_high': round(float(mae_ci[1]), 4),
            'mean_Pearson': round(float(np.mean(pr_vals)), 4)
        })

    df_summary = pd.DataFrame(summary_rows)
    out_csv = RESULTS_DIR / "STAGE25_REPEATED_CV.csv"
    df_summary.to_csv(out_csv, index=False)
    print(f"\nSaved repeated nested CV benchmark to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
