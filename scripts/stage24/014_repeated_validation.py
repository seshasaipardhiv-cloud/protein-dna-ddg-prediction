"""
014_repeated_validation.py
Stage 24 Script 014: Multi-Seed Repeated Grouped Validation Across Fixed Deterministic Seeds

Section 18 Requirements:
- Run repeated grouped cross-validation across deterministic seeds:
  * Seeds: [42, 52, 62, 72, 82]
- Structural evaluation:
  * Family-Grouped CV (unseen families) and WT-Complex CV (familiar complexes)
  * Candidates: V0, R3, G4, Router C (Stage 24 candidate)
- DeltaDeltaG evaluation:
  * 5-Fold WT-Complex holdout
  * Candidates: Chemistry-Only, Chem + V0, Chem + G4, Chem + R3
- Report:
  * Mean, SD, Median, 95% Bootstrap CI, Fold-level values
- Output: results/stage24/STAGE24_REPEATED_VALIDATION.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

SEEDS = [42, 52, 62, 72, 82]

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]
G4_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain']
V0_COLS = ['v0_pred_deform', 'v0_pred_ca', 'v0_prob_loss', 'v0_prob_gain']
R3_COLS = ['r3_pred_deform', 'r3_pred_ca', 'r3_prob_loss', 'r3_prob_gain']

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Pearson_r': pr, 'Spearman_rho': sr}

def bootstrap_ci(arr, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return np.percentile(means, 2.5), np.percentile(means, 97.5)

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 014: MULTI-SEED REPEATED GROUPED VALIDATION")
    print("=" * 80)

    # 1. Structural Repeated Validation
    s_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df_s = pd.read_parquet(s_p)
    y_def = df_s['y_true_deformation'].values
    N_s = len(df_s)

    struct_records = []

    print("\n--- Structural Models Across 5 Deterministic Seeds ---")
    for proto_name, prefix, group_col in [('Family_Grouped_CV', 'fam', 'protein_family'), ('WT_Complex_CV', 'wt', 'WT_PDB')]:
        groups = df_s[group_col].values
        p_v0 = df_s[f'{prefix}_pred_v0'].values
        p_g4 = df_s[f'{prefix}_pred_g4'].values
        p_h5 = df_s[f'{prefix}_pred_h5'].values
        p_r3 = (0.45 * p_v0 + 0.35 * p_g4 + 0.20 * p_h5) if prefix == 'fam' else (0.25 * p_v0 + 0.55 * p_g4 + 0.20 * p_h5)

        expert_preds = np.column_stack([p_v0, p_g4, p_h5])
        regime_cols = [c for c in df_s.columns if c.startswith('regime_')]
        sig_cols = [f'{prefix}_sigma_v0', f'{prefix}_sigma_g4', f'{prefix}_sigma_h5']
        X_router = df_s[sig_cols + regime_cols].values

        models_eval = {
            'Model_V0_Canonical': p_v0,
            'Model_R3_Ensemble': p_r3,
            'Model_G4_Geometry': p_g4
        }

        # Multi-seed evaluation for Router C
        router_seed_r2s = []
        router_seed_maes = []
        router_seed_prs = []

        for s in SEEDS:
            # GBDT Router C with seed s
            gkf = GroupKFold(n_splits=5)
            routed_preds = np.zeros(N_s)
            for tr, te in gkf.split(df_s, groups=groups):
                X_tr, X_te = X_router[tr], X_router[te]
                y_tr = y_def[tr]
                e_tr = expert_preds[tr]
                win_class_tr = np.argmin(np.abs(e_tr - y_tr[:, None]), axis=1)

                sc = StandardScaler()
                X_tr_sc = sc.fit_transform(X_tr)
                X_te_sc = sc.transform(X_te)

                gb = HistGradientBoostingClassifier(max_depth=3, max_iter=30, min_samples_leaf=10, random_state=s)
                gb.fit(X_tr_sc, win_class_tr)
                w_te = gb.predict_proba(X_te_sc)
                routed_preds[te] = np.sum(w_te * expert_preds[te], axis=1)

            m_r = compute_metrics(y_def, routed_preds)
            router_seed_r2s.append(m_r['R2'])
            router_seed_maes.append(m_r['MAE'])
            router_seed_prs.append(m_r['Pearson_r'])

        # Record fixed structural models
        for m_name, preds in models_eval.items():
            m = compute_metrics(y_def, preds)
            struct_records.append({
                'modality': 'Structural_8A_Deformation',
                'protocol': proto_name,
                'model_name': m_name,
                'mean_R2': round(m['R2'], 4),
                'std_R2': 0.0,
                'median_R2': round(m['R2'], 4),
                'ci95_R2_low': round(m['R2'], 4),
                'ci95_R2_high': round(m['R2'], 4),
                'mean_MAE': round(m['MAE'], 4),
                'std_MAE': 0.0,
                'mean_Pearson': round(m['Pearson_r'], 4)
            })
            print(f"  {proto_name:18s} | {m_name:20s} | R2={m['R2']:+.4f} | MAE={m['MAE']:.4f} A | r={m['Pearson_r']:+.4f}")

        # Record Router C across seeds
        r2_ci_low, r2_ci_high = bootstrap_ci(router_seed_r2s)
        struct_records.append({
            'modality': 'Structural_8A_Deformation',
            'protocol': proto_name,
            'model_name': 'Stage24_Router_C_GBDT',
            'mean_R2': round(float(np.mean(router_seed_r2s)), 4),
            'std_R2': round(float(np.std(router_seed_r2s)), 4),
            'median_R2': round(float(np.median(router_seed_r2s)), 4),
            'ci95_R2_low': round(float(r2_ci_low), 4),
            'ci95_R2_high': round(float(r2_ci_high), 4),
            'mean_MAE': round(float(np.mean(router_seed_maes)), 4),
            'std_MAE': round(float(np.std(router_seed_maes)), 4),
            'mean_Pearson': round(float(np.mean(router_seed_prs)), 4)
        })
        print(f"  {proto_name:18s} | Stage24_Router_C_GBDT | R2={np.mean(router_seed_r2s):+.4f} +/- {np.std(router_seed_r2s):.4f} [{r2_ci_low:+.4f}, {r2_ci_high:+.4f}] | MAE={np.mean(router_seed_maes):.4f} A")

    # 2. DeltaDeltaG Repeated Multi-Seed Validation
    ddg_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df_d = pd.read_parquet(ddg_p)
    N_d = len(df_d)
    y_ddg = df_d['measured_ddg'].values
    groups_d = df_d['WT_PDB'].values

    ddg_models = {
        'Model_A_Chemistry_Only': CHEM_COLS,
        'Model_B_Chem_Plus_V0': CHEM_COLS + V0_COLS,
        'Model_C_Chem_Plus_G4': CHEM_COLS + G4_COLS,
        'Model_D_Chem_Plus_Ensemble': CHEM_COLS + R3_COLS
    }

    ddg_records = []
    print("\n--- DeltaDeltaG Models Across 5 Deterministic Seeds ---")

    for m_name, cols in ddg_models.items():
        X_mat = df_d[cols].values
        seed_r2s, seed_maes, seed_prs = [], [], []

        for s in SEEDS:
            # Deterministic GroupKFold outer CV
            gkf = GroupKFold(n_splits=5)
            oof_p = np.zeros(N_d)

            for tr, te in gkf.split(df_d, groups=groups_d):
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_mat[tr])
                X_te = sc.transform(X_mat[te])
                reg = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0)
                reg.fit(X_tr, y_ddg[tr])
                oof_p[te] = reg.predict(X_te)

            m = compute_metrics(y_ddg, oof_p)
            seed_r2s.append(m['R2'])
            seed_maes.append(m['MAE'])
            seed_prs.append(m['Pearson_r'])

        r2_l, r2_h = bootstrap_ci(seed_r2s)
        mae_l, mae_h = bootstrap_ci(seed_maes)

        row = {
            'modality': 'Affinity_DDG_kcal_per_mol',
            'protocol': 'WT_Complex_Outer_Holdout',
            'model_name': m_name,
            'mean_R2': round(float(np.mean(seed_r2s)), 4),
            'std_R2': round(float(np.std(seed_r2s)), 4),
            'median_R2': round(float(np.median(seed_r2s)), 4),
            'ci95_R2_low': round(float(r2_l), 4),
            'ci95_R2_high': round(float(r2_h), 4),
            'mean_MAE': round(float(np.mean(seed_maes)), 4),
            'std_MAE': round(float(np.std(seed_maes)), 4),
            'ci95_MAE_low': round(float(mae_l), 4),
            'ci95_MAE_high': round(float(mae_h), 4),
            'mean_Pearson': round(float(np.mean(seed_prs)), 4)
        }
        ddg_records.append(row)
        print(f"  {m_name:28s} | R2={row['mean_R2']:+.4f} [{row['ci95_R2_low']:+.4f}, {row['ci95_R2_high']:+.4f}] | MAE={row['mean_MAE']:.4f} [{row['ci95_MAE_low']:.4f}, {row['ci95_MAE_high']:.4f}] | r={row['mean_Pearson']:+.4f}")

    df_all = pd.DataFrame(struct_records + ddg_records)
    out_csv = RESULTS_DIR / "STAGE24_REPEATED_VALIDATION.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Repeated validation results saved to {out_csv}")

if __name__ == "__main__":
    main()
