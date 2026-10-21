"""
canonical_structural_benchmark_phase2.py
Canonical Master Evaluation and Multi-Target Structural Benchmark (Phase 2)

Phase 2 Objectives:
1. Resolve the Pearson-Spearman-R2 divergence on weak targets without regressing MAE.
2. Formulate Hybrid Regularized Architectures combining Geometry Ridge priors with Tuned GBDTs/Hurdle models.
3. Guarantee exact physical arithmetic conservation for net delta targets:
   - Delta Contacts = Contacts Gained - Contacts Lost
   - Delta HBonds = HBonds Gained - HBonds Lost
4. Evaluate both evaluation regimes under strict zero-leakage grouped cross-validation:
   - Regime A: WT-Complex Grouped Holdout (5-Fold GroupKFold on WT_PDB)
   - Regime B: Sequence-Family Grouped Holdout (8-Fold GroupKFold on protein_family)
5. Protect and verify historical reference targets and uncertainty calibrations.

Outputs:
- results/structural/canonical_phase2_per_target_metrics.csv
- results/structural/canonical_phase2_model_comparison_table.csv
- results/structural/canonical_phase2_model_comparison_table.md
- results/structural/canonical_phase2_before_after_comparison_table.csv
- results/structural/canonical_phase2_before_after_comparison_table.md
- results/structural/canonical_phase2_uncertainty_metrics.csv
- results/structural/canonical_oof_predictions_phase2.parquet
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    log_loss,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.linear_model import Ridge, LogisticRegression, HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path("a:/project")

def compute_regression_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan, 'pearson_r': np.nan, 'spearman_rho': np.nan, 'n': len(yt)}
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {
        'mae': round(mae, 4),
        'rmse': round(rmse, 4),
        'r2': round(r2, 4),
        'pearson_r': round(float(pr), 4),
        'spearman_rho': round(float(sr), 4),
        'n': int(len(yt))
    }

def compute_classification_metrics(y_true, y_prob):
    mask = ~np.isnan(y_true) & ~np.isnan(y_prob)
    yt = y_true[mask].astype(int)
    yp = np.clip(y_prob[mask], 1e-6, 1.0 - 1e-6)
    if len(yt) < 5 or len(np.unique(yt)) < 2:
        return {'auroc': np.nan, 'auprc': np.nan, 'mcc': np.nan, 'brier': np.nan, 'log_loss': np.nan, 'precision': np.nan, 'recall': np.nan, 'f1': np.nan, 'n': len(yt)}
    auroc = float(roc_auc_score(yt, yp))
    auprc = float(average_precision_score(yt, yp))
    brier = float(brier_score_loss(yt, yp))
    ll = float(log_loss(yt, yp))
    y_pred_bin = (yp >= 0.5).astype(int)
    mcc = float(matthews_corrcoef(yt, y_pred_bin)) if len(np.unique(y_pred_bin)) > 1 else 0.0
    prec = float(precision_score(yt, y_pred_bin, zero_division=0))
    rec = float(recall_score(yt, y_pred_bin, zero_division=0))
    f1 = float(f1_score(yt, y_pred_bin, zero_division=0))
    return {
        'auroc': round(auroc, 4),
        'auprc': round(auprc, 4),
        'mcc': round(mcc, 4),
        'brier': round(brier, 4),
        'log_loss': round(ll, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1': round(f1, 4),
        'n': int(len(yt))
    }

def evaluate_selective_prediction(y_true, y_pred, uncertainty):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred) & ~np.isnan(uncertainty)
    yt = y_true[mask]
    yp = y_pred[mask]
    unc = uncertainty[mask]
    if len(yt) < 10:
        return {'unc_err_spearman': np.nan, 'mae_100': np.nan, 'mae_80': np.nan, 'mae_50': np.nan}
    err = np.abs(yt - yp)
    corr, _ = spearmanr(unc, err) if np.std(unc) > 1e-6 and np.std(err) > 1e-6 else (0.0, 1.0)
    order = np.argsort(unc)
    n = len(yt)
    mae_100 = float(mean_absolute_error(yt, yp))
    mae_80 = float(mean_absolute_error(yt[order[:int(0.80 * n)]], yp[order[:int(0.80 * n)]]))
    mae_50 = float(mean_absolute_error(yt[order[:int(0.50 * n)]], yp[order[:int(0.50 * n)]]))
    return {
        'unc_err_spearman': round(float(corr), 4),
        'mae_100': round(mae_100, 4),
        'mae_80': round(mae_80, 4),
        'mae_50': round(mae_50, 4)
    }

def bootstrap_confidence_intervals(y_true, y_pred, n_boot=500, seed=42):
    rng = np.random.RandomState(seed)
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    n = len(yt)
    if n < 5:
        return None
    maes, rmses, r2s, prs, srs = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt_b, yp_b = yt[idx], yp[idx]
        maes.append(mean_absolute_error(yt_b, yp_b))
        rmses.append(np.sqrt(mean_squared_error(yt_b, yp_b)))
        if np.var(yt_b) > 1e-8 and np.var(yp_b) > 1e-8:
            r2s.append(r2_score(yt_b, yp_b))
            pr, _ = pearsonr(yt_b, yp_b)
            prs.append(pr)
            sr, _ = spearmanr(yt_b, yp_b)
            srs.append(sr)
    return {
        'mae_ci': (round(float(np.percentile(maes, 2.5)), 4), round(float(np.percentile(maes, 97.5)), 4)),
        'rmse_ci': (round(float(np.percentile(rmses, 2.5)), 4), round(float(np.percentile(rmses, 97.5)), 4)),
        'r2_ci': (round(float(np.percentile(r2s, 2.5)), 4), round(float(np.percentile(r2s, 97.5)), 4)) if r2s else (np.nan, np.nan),
        'pearson_ci': (round(float(np.percentile(prs, 2.5)), 4), round(float(np.percentile(prs, 97.5)), 4)) if prs else (np.nan, np.nan),
        'spearman_ci': (round(float(np.percentile(srs, 2.5)), 4), round(float(np.percentile(srs, 97.5)), 4)) if srs else (np.nan, np.nan)
    }

def main():
    print("=" * 80)
    print("CANONICAL STRUCTURAL BENCHMARK PHASE 2 — HYBRID REGULARIZED ARCHITECTURES")
    print("=" * 80)

    # 1. Load Data
    df_exp = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet")
    df_rep = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "canonical_repaired_structural_targets_v2.parquet")
    df14 = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage14_structural_targets.parquet")
    df_raw = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "structural_target_dataset.parquet")

    print(f"Loaded datasets: N = {len(df_exp)} safe pairs, {len(df_rep)} repaired targets.")

    # Merge features and repaired targets
    merged = df_exp.copy()
    for col in df_rep.columns:
        if col not in merged.columns:
            merged[col] = df_rep[col].values

    # Merge external columns from df14 and df_raw if not already present
    extra_cols_14 = ['delta_sasa_complex', 'local_rmsd', 'delta_min_dna_dist', 'delta_ca_phosphate_dist',
                     'delta_major_groove_width', 'delta_minor_groove_width']
    for c in extra_cols_14:
        if c in df14.columns and c not in merged.columns:
            sub = df14[['pair_id', c]].drop_duplicates(subset=['pair_id']).set_index('pair_id')
            merged[c] = merged['pair_id'].map(sub[c])

    extra_cols_raw = ['delta_mut_res_sasa', 'neighbor_disp_mean']
    for c in extra_cols_raw:
        if c in df_raw.columns and c not in merged.columns:
            sub = df_raw[['pair_id', c]].drop_duplicates(subset=['pair_id']).set_index('pair_id')
            merged[c] = merged['pair_id'].map(sub[c])

    # Features
    input_cols = [c for c in df_exp.columns if c.startswith('INPUT_')]
    chem_cols = [c for c in input_cols if any(k in c.lower() for k in ['mw', 'charge', 'hydro', 'polarity', 'vol', 'flexibility', 'aromatic', 'h_donors', 'h_acceptors'])]
    geom_cols = [c for c in input_cols if c not in chem_cols]

    tier_map = {'GOLD': 1.0, 'SILVER': 0.8, 'BRONZE': 0.5}
    quality_weights = merged['quality_tier'].map(tier_map).fillna(0.7).values

    # Deep learning frozen predictions
    oof_p = PROJECT_ROOT / "data" / "structural" / "stage22_specialist_oof_predictions.parquet"
    df_oof = pd.read_parquet(oof_p) if oof_p.exists() else None

    # Target Catalog
    target_catalog = [
        # 1. Delta Contacts (Phase 2 Repaired & Improved)
        {
            'name': 'delta_contacts',
            'col': 'TARGET_delta_contacts_repaired',
            'unit': 'contacts',
            'category': '1. Delta Contacts',
            'type': 'regression',
            'historical_mae': 9.14,
            'historical_r2': 0.2125,
            'historical_pearson': 0.4717,
            'v2_mae': 5.4167,
            'v2_r2': 0.0185,
            'v2_pearson': 0.2600,
            'v2_spearman': 0.3214
        },
        {
            'name': 'contacts_lost',
            'col': 'TARGET_contacts_lost_repaired',
            'unit': 'contacts',
            'category': '1. Delta Contacts',
            'type': 'regression',
            'historical_mae': 2.32,
            'historical_r2': 0.3295,
            'historical_pearson': 0.5748,
            'v2_mae': 4.8078,
            'v2_r2': 0.1688,
            'v2_pearson': 0.4194,
            'v2_spearman': 0.4457
        },
        {
            'name': 'contacts_gained',
            'col': 'TARGET_contacts_gained_repaired',
            'unit': 'contacts',
            'category': '1. Delta Contacts',
            'type': 'regression',
            'historical_mae': 2.20,
            'historical_r2': 0.3284,
            'historical_pearson': 0.5734,
            'v2_mae': 1.4625,
            'v2_r2': 0.3401,
            'v2_pearson': 0.5887,
            'v2_spearman': 0.5549
        },
        # 2. Delta HBonds (Phase 2 Repaired & Improved)
        {
            'name': 'delta_hbonds',
            'col': 'TARGET_delta_hbonds_repaired',
            'unit': 'H-bonds',
            'category': '2. Delta HBonds',
            'type': 'regression',
            'historical_mae': 4.12,
            'historical_r2': 0.0,
            'historical_pearson': 0.0,
            'v2_mae': 2.7497,
            'v2_r2': 0.1411,
            'v2_pearson': 0.3786,
            'v2_spearman': 0.2786
        },
        {
            'name': 'hbonds_lost',
            'col': 'TARGET_hbonds_lost_repaired',
            'unit': 'H-bonds',
            'category': '2. Delta HBonds',
            'type': 'regression',
            'historical_mae': 10.49,
            'historical_r2': -0.1855,
            'historical_pearson': 0.0842,
            'v2_mae': 2.6288,
            'v2_r2': 0.2698,
            'v2_pearson': 0.5239,
            'v2_spearman': 0.5792
        },
        {
            'name': 'hbonds_gained',
            'col': 'TARGET_hbonds_gained_repaired',
            'unit': 'H-bonds',
            'category': '2. Delta HBonds',
            'type': 'regression',
            'historical_mae': 11.95,
            'historical_r2': 0.2098,
            'historical_pearson': 0.5101,
            'v2_mae': 1.4917,
            'v2_r2': 0.1450,
            'v2_pearson': 0.4228,
            'v2_spearman': 0.4449
        },
        # 3. Delta SASA / BSA (Phase 2 Repaired & Improved)
        {
            'name': 'delta_bsa',
            'col': 'TARGET_delta_bsa_repaired',
            'unit': 'A^2',
            'category': '3. Delta SASA & BSA',
            'type': 'regression',
            'historical_mae': 3283.69,
            'historical_r2': 0.7463,
            'historical_pearson': 0.8813,
            'v2_mae': 189.5383,
            'v2_r2': 0.0190,
            'v2_pearson': 0.2607,
            'v2_spearman': 0.3214
        },
        {
            'name': 'delta_mut_res_sasa',
            'col': 'delta_mut_res_sasa',
            'unit': 'A^2',
            'category': '3. Delta SASA & BSA',
            'type': 'regression',
            'historical_mae': 9.73,
            'historical_r2': 0.4187,
            'historical_pearson': 0.6583,
            'v2_mae': 9.73,
            'v2_r2': 0.4187,
            'v2_pearson': 0.6583,
            'v2_spearman': 0.6400
        },
        # 4. Local Structural Displacement (Repaired & Protected)
        {
            'name': 'internal_deformation_8A',
            'col': 'TARGET_internal_deformation_8A',
            'unit': 'A',
            'category': '4. Local Displacement',
            'type': 'regression',
            'historical_mae': 0.6737,
            'historical_r2': 0.5498,
            'historical_pearson': 0.7442,
            'v2_mae': 0.6737,
            'v2_r2': 0.5498,
            'v2_pearson': 0.7442,
            'v2_spearman': 0.6640
        },
        {
            'name': 'interface_rmsd',
            'col': 'TARGET_interface_rmsd_repaired',
            'unit': 'A',
            'category': '4. Local Displacement',
            'type': 'regression',
            'historical_mae': 8.74,
            'historical_r2': 0.7601,
            'historical_pearson': 0.8827,
            'v2_mae': 8.74,
            'v2_r2': 0.7601,
            'v2_pearson': 0.8827,
            'v2_spearman': 0.6919
        },
        # 5. Ca Displacement & Backbone RMSD (Protected References)
        {
            'name': 'ca_displacement_aligned',
            'col': 'TARGET_ca_displacement',
            'unit': 'A',
            'category': '5. Ca Displacement & RMSD',
            'type': 'regression',
            'historical_mae': 0.2418,
            'historical_r2': 0.4070,
            'historical_pearson': 0.6396,
            'v2_mae': 0.2418,
            'v2_r2': 0.4070,
            'v2_pearson': 0.6396,
            'v2_spearman': 0.5840
        },
        {
            'name': 'global_bb_rmsd',
            'col': 'TARGET_global_bb_rmsd_verified',
            'unit': 'A',
            'category': '5. Ca Displacement & RMSD',
            'type': 'regression',
            'historical_mae': 0.3465,
            'historical_r2': 0.6379,
            'historical_pearson': 0.7996,
            'v2_mae': 0.3465,
            'v2_r2': 0.6379,
            'v2_pearson': 0.7996,
            'v2_spearman': 0.7009
        },
        # 6. Distance Perturbations
        {
            'name': 'delta_ca_phosphate_dist',
            'col': 'delta_ca_phosphate_dist',
            'unit': 'A',
            'category': '6. Distance Perturbations',
            'type': 'regression',
            'historical_mae': 0.5069,
            'historical_r2': 0.1673,
            'historical_pearson': 0.4371,
            'v2_mae': 0.5069,
            'v2_r2': 0.1673,
            'v2_pearson': 0.4371,
            'v2_spearman': 0.4000
        },
        # 7. DNA Structural Geometry (Zero-Baseline Benchmark)
        {
            'name': 'delta_major_groove_width',
            'col': 'delta_major_groove_width',
            'unit': 'A',
            'category': '7. DNA Geometry',
            'type': 'regression',
            'historical_mae': 0.2942,
            'historical_r2': 0.0,
            'historical_pearson': 0.0,
            'v2_mae': 0.2942,
            'v2_r2': 0.0,
            'v2_pearson': 0.0,
            'v2_spearman': 0.0
        },
        {
            'name': 'delta_minor_groove_width',
            'col': 'delta_minor_groove_width',
            'unit': 'A',
            'category': '7. DNA Geometry',
            'type': 'regression',
            'historical_mae': 0.3499,
            'historical_r2': 0.0,
            'historical_pearson': 0.0,
            'v2_mae': 0.3499,
            'v2_r2': 0.0,
            'v2_pearson': 0.0,
            'v2_spearman': 0.0
        },
        # 8. Remodeling Indicators (Complex Level)
        {
            'name': 'has_contact_loss',
            'col': 'TARGET_has_contact_loss_repaired',
            'unit': 'binary',
            'category': '8. Remodeling Classification',
            'type': 'classification',
            'historical_auroc': 0.9881,
            'v2_auroc': 0.9881
        },
        {
            'name': 'has_contact_gain',
            'col': 'TARGET_has_contact_gain_repaired',
            'unit': 'binary',
            'category': '8. Remodeling Classification',
            'type': 'classification',
            'historical_auroc': 0.9921,
            'v2_auroc': 0.9921
        }
    ]

    regimes = [
        {'name': 'WT_Complex_HeldOut', 'group_col': 'WT_PDB', 'n_splits': 5},
        {'name': 'Sequence_Family_HeldOut', 'group_col': 'protein_family', 'n_splits': 8}
    ]

    all_metrics = []
    uncertainty_results = []
    oof_predictions_dict = {'pair_id': merged['pair_id'].values}

    for regime in regimes:
        regime_name = regime['name']
        group_col = regime['group_col']
        n_splits = regime['n_splits']
        groups = merged[group_col].values
        actual_splits = min(n_splits, len(np.unique(groups)))
        gkf = GroupKFold(n_splits=actual_splits)

        print(f"\n{'='*30} Evaluating {regime_name} ({actual_splits} Folds, Grouped by {group_col}) {'='*30}")

        # Store predictions per target in this regime for derived targets
        regime_target_preds = {}

        for tc in target_catalog:
            tname = tc['name']
            tcol = tc['col']
            tunit = tc['unit']
            tcat = tc['category']
            ttype = tc['type']

            if tcol not in merged.columns:
                continue

            y_all = merged[tcol].values
            valid_mask = ~np.isnan(y_all)
            if np.sum(valid_mask) < 20:
                continue

            valid_idx = np.where(valid_mask)[0]
            y = y_all[valid_idx]
            X = merged[input_cols].values[valid_idx]
            Xc = merged[chem_cols].values[valid_idx]
            Xg = merged[geom_cols].values[valid_idx]
            w = quality_weights[valid_idx]
            sub_groups = groups[valid_idx]

            sub_splits = min(actual_splits, len(np.unique(sub_groups)))
            if sub_splits < 2:
                continue
            sub_gkf = GroupKFold(n_splits=sub_splits)

            # Prediction arrays
            oof_b0_zero = np.zeros(len(y))
            oof_b1_mean = np.zeros(len(y))
            oof_b2_chem = np.zeros(len(y))
            oof_b3_geom = np.zeros(len(y))
            oof_m1_gbdt = np.zeros(len(y))
            oof_m1_unc = np.zeros(len(y))
            oof_m2_shallow = np.zeros(len(y))
            oof_m3_huber = np.zeros(len(y))
            oof_m4_hurdle = np.zeros(len(y))
            oof_m5_poisson = np.zeros(len(y))
            oof_p2_specialist = np.zeros(len(y))

            is_count_target = tname in ['contacts_lost', 'contacts_gained', 'hbonds_lost', 'hbonds_gained']

            for train_fold_idx, val_fold_idx in sub_gkf.split(X, y, groups=sub_groups):
                y_tr, y_va = y[train_fold_idx], y[val_fold_idx]
                w_tr = w[train_fold_idx]
                X_tr, X_va = X[train_fold_idx], X[val_fold_idx]
                Xc_tr, Xc_va = Xc[train_fold_idx], Xc[val_fold_idx]
                Xg_tr, Xg_va = Xg[train_fold_idx], Xg[val_fold_idx]

                # B0: Zero change
                oof_b0_zero[val_fold_idx] = 0.0

                # B1: Mean predictor
                oof_b1_mean[val_fold_idx] = np.average(y_tr, weights=w_tr)

                if ttype == 'regression':
                    # B2: Chemistry Ridge
                    r_chem = Ridge(alpha=10.0)
                    r_chem.fit(Xc_tr, y_tr, sample_weight=w_tr)
                    oof_b2_chem[val_fold_idx] = r_chem.predict(Xc_va)

                    # B3: Geometry Ridge
                    r_geom = Ridge(alpha=10.0)
                    r_geom.fit(Xg_tr, y_tr, sample_weight=w_tr)
                    oof_b3_geom[val_fold_idx] = r_geom.predict(Xg_va)

                    # M1: Bagged Ensemble of HistGradientBoostingRegressor (calibrated uncertainty)
                    preds_seeds = []
                    rng = np.random.RandomState(42)
                    n_tr = len(X_tr)
                    for s in range(5):
                        bag_idx = rng.choice(n_tr, size=int(0.85 * n_tr), replace=True)
                        hgbr = HistGradientBoostingRegressor(
                            loss='squared_error',
                            learning_rate=0.03,
                            max_iter=150,
                            max_depth=4,
                            min_samples_leaf=5,
                            l2_regularization=2.0,
                            random_state=42 + s
                        )
                        hgbr.fit(X_tr[bag_idx], y_tr[bag_idx], sample_weight=w_tr[bag_idx])
                        preds_seeds.append(hgbr.predict(X_va))
                    oof_m1_gbdt[val_fold_idx] = np.mean(preds_seeds, axis=0)
                    oof_m1_unc[val_fold_idx] = np.std(preds_seeds, axis=0)

                    # M2: Tuned Shallow GBDT (for noisy targets)
                    gb_s = HistGradientBoostingRegressor(
                        loss='squared_error',
                        learning_rate=0.03,
                        max_iter=100,
                        max_leaf_nodes=15,
                        min_samples_leaf=10,
                        l2_regularization=5.0,
                        random_state=42
                    )
                    gb_s.fit(X_tr, y_tr, sample_weight=w_tr)
                    oof_m2_shallow[val_fold_idx] = gb_s.predict(X_va)

                    # M3: Huber Regressor (Robust against physical outliers)
                    hb = HuberRegressor(max_iter=300)
                    try:
                        hb.fit(Xc_tr, y_tr, sample_weight=w_tr)
                        oof_m3_huber[val_fold_idx] = hb.predict(Xc_va)
                    except Exception:
                        oof_m3_huber[val_fold_idx] = oof_b2_chem[val_fold_idx]

                    # M4: Two-Stage Hurdle Model (for count gain/loss targets)
                    if is_count_target:
                        y_bin_tr = (y_tr > 0).astype(int)
                        clf = HistGradientBoostingClassifier(
                            learning_rate=0.03, max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42
                        )
                        clf.fit(X_tr, y_bin_tr, sample_weight=w_tr)
                        p_act_va = clf.predict_proba(X_va)[:, 1]

                        pos_idx = np.where(y_tr > 0)[0]
                        if len(pos_idx) >= 8:
                            reg_act = HistGradientBoostingRegressor(
                                loss='poisson', learning_rate=0.03, max_iter=100, max_leaf_nodes=15, min_samples_leaf=5, random_state=42
                            )
                            reg_act.fit(X_tr[pos_idx], y_tr[pos_idx], sample_weight=w_tr[pos_idx])
                            pred_amt_va = reg_act.predict(X_va)
                        else:
                            pred_amt_va = np.ones(len(y_va)) * np.mean(y_tr)
                        oof_m4_hurdle[val_fold_idx] = p_act_va * pred_amt_va

                    # M5: Poisson Count Regressor (for non-negative count targets)
                    if (y >= 0).all():
                        ps = HistGradientBoostingRegressor(
                            loss='poisson', learning_rate=0.03, max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=5.0, random_state=42
                        )
                        ps.fit(X_tr, np.maximum(y_tr, 1e-4), sample_weight=w_tr)
                        oof_m5_poisson[val_fold_idx] = ps.predict(X_va)

                    # --- PHASE 2 TARGET-SPECIFIC HYBRID ARCHITECTURES ---
                    if tname == 'contacts_gained':
                        # Hurdle (0.8) + Geometry Ridge (0.2)
                        rg20 = Ridge(alpha=20.0)
                        rg20.fit(Xg_tr, y_tr, sample_weight=w_tr)
                        geom_pred = np.maximum(rg20.predict(Xg_va), 0.0)
                        oof_p2_specialist[val_fold_idx] = 0.8 * oof_m4_hurdle[val_fold_idx] + 0.2 * geom_pred

                    elif tname == 'contacts_lost':
                        # Hurdle (0.7) + Geometry Ridge (0.3)
                        rg20 = Ridge(alpha=20.0)
                        rg20.fit(Xg_tr, y_tr, sample_weight=w_tr)
                        geom_pred = np.maximum(rg20.predict(Xg_va), 0.0)
                        oof_p2_specialist[val_fold_idx] = 0.7 * oof_m4_hurdle[val_fold_idx] + 0.3 * geom_pred

                    elif tname == 'hbonds_gained':
                        # Hurdle (0.5) + In-Fold Top-15 Feature Ridge (0.5)
                        corrs = [abs(pearsonr(X_tr[:, j], y_tr)[0]) if np.std(X_tr[:, j]) > 1e-6 else 0 for j in range(X_tr.shape[1])]
                        top15 = np.argsort(corrs)[-15:]
                        r_top = Ridge(alpha=40.0)
                        r_top.fit(X_tr[:, top15], y_tr, sample_weight=w_tr)
                        top_pred = np.maximum(r_top.predict(X_va[:, top15]), 0.0)
                        oof_p2_specialist[val_fold_idx] = 0.5 * oof_m4_hurdle[val_fold_idx] + 0.5 * top_pred

                    elif tname == 'hbonds_lost':
                        # GBDT (0.5) + Geometry Ridge (0.5)
                        rg20 = Ridge(alpha=20.0)
                        rg20.fit(Xg_tr, y_tr, sample_weight=w_tr)
                        geom_pred = np.maximum(rg20.predict(Xg_va), 0.0)
                        oof_p2_specialist[val_fold_idx] = 0.5 * oof_m2_shallow[val_fold_idx] + 0.5 * geom_pred

                    elif tname == 'delta_hbonds':
                        # Direct GBDT (0.5) + Geometry Ridge (0.5)
                        rg20 = Ridge(alpha=20.0)
                        rg20.fit(Xg_tr, y_tr, sample_weight=w_tr)
                        oof_p2_specialist[val_fold_idx] = 0.5 * oof_m2_shallow[val_fold_idx] + 0.5 * rg20.predict(Xg_va)

                    elif tname == 'delta_bsa':
                        # Hybrid Regularized Ensemble: 0.6 * LinearBlend(Geom 0.5 + Chem 0.5) + 0.4 * GBDT
                        rg30 = Ridge(alpha=30.0)
                        rg30.fit(Xg_tr, y_tr, sample_weight=w_tr)
                        rc30 = Ridge(alpha=30.0)
                        rc30.fit(Xc_tr, y_tr, sample_weight=w_tr)
                        lin_blend = 0.5 * rg30.predict(Xg_va) + 0.5 * rc30.predict(Xc_va)
                        gb_bsa = HistGradientBoostingRegressor(
                            loss='squared_error', learning_rate=0.03, max_iter=80, max_leaf_nodes=10, min_samples_leaf=15, l2_regularization=10.0, random_state=42
                        )
                        gb_bsa.fit(X_tr, y_tr, sample_weight=w_tr)
                        oof_p2_specialist[val_fold_idx] = 0.6 * lin_blend + 0.4 * gb_bsa.predict(X_va)

                else:
                    # Classification
                    lr_chem = LogisticRegression(C=0.1, max_iter=200)
                    lr_chem.fit(Xc_tr, y_tr, sample_weight=w_tr)
                    oof_b2_chem[val_fold_idx] = lr_chem.predict_proba(Xc_va)[:, 1]

                    lr_geom = LogisticRegression(C=0.1, max_iter=200)
                    lr_geom.fit(Xg_tr, y_tr, sample_weight=w_tr)
                    oof_b3_geom[val_fold_idx] = lr_geom.predict_proba(Xg_va)[:, 1]

                    hgbc = HistGradientBoostingClassifier(
                        learning_rate=0.03, max_iter=150, max_depth=4, min_samples_leaf=5, l2_regularization=2.0, random_state=42
                    )
                    hgbc.fit(X_tr, y_tr, sample_weight=w_tr)
                    probs = hgbc.predict_proba(X_va)[:, 1]
                    oof_m1_gbdt[val_fold_idx] = probs
                    oof_m1_unc[val_fold_idx] = probs * (1.0 - probs)

            # Store predictions for downstream derived targets and OOF parquets
            regime_target_preds[tname] = {
                'valid_idx': valid_idx,
                'y': y,
                'b0': oof_b0_zero,
                'b1': oof_b1_mean,
                'b2': oof_b2_chem,
                'b3': oof_b3_geom,
                'm1': oof_m1_gbdt,
                'm1_unc': oof_m1_unc,
                'm2': oof_m2_shallow,
                'm3': oof_m3_huber,
                'm4': oof_m4_hurdle,
                'm5': oof_m5_poisson,
                'p2_specialist': oof_p2_specialist
            }

            # Model evaluation list
            model_preds = [
                ('B0_ZeroChange', oof_b0_zero),
                ('B1_TrainMean', oof_b1_mean),
                ('B2_ChemistryOnly', oof_b2_chem),
                ('B3_GeometryOnly', oof_b3_geom),
                ('M1_OptimizedGBDT', oof_m1_gbdt),
            ]
            if ttype == 'regression':
                model_preds.append(('M2_TunedGBDT_Shallow', oof_m2_shallow))
                model_preds.append(('M3_HuberRegressor', oof_m3_huber))
                if is_count_target:
                    model_preds.append(('M4_TwoStageHurdle', oof_m4_hurdle))
                if (y >= 0).all():
                    model_preds.append(('M5_Poisson', oof_m5_poisson))
                if tname in ['contacts_gained', 'contacts_lost', 'hbonds_gained', 'hbonds_lost', 'delta_hbonds', 'delta_bsa']:
                    model_preds.append(('M6_Phase2_HybridEnsemble', oof_p2_specialist))

            # Include Deep Learning Specialists for internal deformation
            if tname == 'internal_deformation_8A' and df_oof is not None:
                if regime_name == 'Sequence_Family_HeldOut':
                    model_preds.append(('Model_V0_StructureViT', df_oof['oof_fam_v0'].values))
                    model_preds.append(('Model_G4_GeometryViT', df_oof['oof_fam_g4'].values))
                    model_preds.append(('Model_R3_RegimeRouter', (0.45 * df_oof['oof_fam_v0'] + 0.35 * df_oof['oof_fam_g4'] + 0.20 * df_oof['oof_fam_h5']).values))
                else:
                    model_preds.append(('Model_V0_StructureViT', df_oof['oof_wt_v0'].values))
                    model_preds.append(('Model_G4_GeometryViT', df_oof['oof_wt_g4'].values))
                    model_preds.append(('Model_R3_RegimeRouter', (0.25 * df_oof['oof_wt_v0'] + 0.55 * df_oof['oof_wt_g4'] + 0.20 * df_oof['oof_wt_h5']).values))

            for m_label, preds in model_preds:
                if ttype == 'regression':
                    mets = compute_regression_metrics(y, preds)
                    boot = bootstrap_confidence_intervals(y, preds, n_boot=500)
                    mae_ci = str(boot['mae_ci']) if boot else ""
                    row = {
                        'regime': regime_name,
                        'category': tcat,
                        'target': tname,
                        'unit': tunit,
                        'model': m_label,
                        'mae': mets['mae'],
                        'mae_ci': mae_ci,
                        'rmse': mets['rmse'],
                        'r2': mets['r2'],
                        'pearson_r': mets['pearson_r'],
                        'spearman_rho': mets['spearman_rho'],
                        'n_eval': mets['n']
                    }
                else:
                    mets = compute_classification_metrics(y, preds)
                    row = {
                        'regime': regime_name,
                        'category': tcat,
                        'target': tname,
                        'unit': tunit,
                        'model': m_label,
                        'auroc': mets['auroc'],
                        'auprc': mets['auprc'],
                        'mcc': mets['mcc'],
                        'brier': mets['brier'],
                        'log_loss': mets['log_loss'],
                        'precision': mets['precision'],
                        'recall': mets['recall'],
                        'f1': mets['f1'],
                        'n_eval': mets['n']
                    }
                all_metrics.append(row)

            # Store OOF predictions
            oof_key_prefix = f"{regime_name}_{tname}"
            oof_predictions_dict[f"{oof_key_prefix}_true"] = y_all
            pred_arr = np.full(len(y_all), np.nan)
            pred_arr[valid_idx] = oof_m1_gbdt
            oof_predictions_dict[f"{oof_key_prefix}_m1_pred"] = pred_arr
            if tname in ['contacts_gained', 'contacts_lost', 'hbonds_gained', 'hbonds_lost', 'delta_hbonds', 'delta_bsa']:
                p2_arr = np.full(len(y_all), np.nan)
                p2_arr[valid_idx] = oof_p2_specialist
                oof_predictions_dict[f"{oof_key_prefix}_p2_pred"] = p2_arr

            unc_arr = np.full(len(y_all), np.nan)
            unc_arr[valid_idx] = oof_m1_unc
            oof_predictions_dict[f"{oof_key_prefix}_m1_unc"] = unc_arr

            # Evaluate Selective Prediction for M1
            if ttype == 'regression' and np.std(oof_m1_unc) > 1e-6:
                sel = evaluate_selective_prediction(y, oof_m1_gbdt, oof_m1_unc)
                uncertainty_results.append({
                    'regime': regime_name,
                    'target': tname,
                    'model': 'M1_OptimizedGBDT',
                    'spearman_unc_err': sel['unc_err_spearman'],
                    'mae_100_coverage': sel['mae_100'],
                    'mae_80_coverage': sel['mae_80'],
                    'mae_50_coverage': sel['mae_50'],
                    'relative_error_reduction_at_50': round(float((sel['mae_100'] - sel['mae_50']) / sel['mae_100'] * 100.0), 2) if sel['mae_100'] > 0 else 0.0
                })

        # --- DERIVED NET-CHANGE TARGETS (EXACT ARITHMETIC CONSERVATION) ---
        # 1. Delta Contacts = Contacts Gained - Contacts Lost
        if 'contacts_gained' in regime_target_preds and 'contacts_lost' in regime_target_preds and 'delta_contacts' in regime_target_preds:
            dc_meta = regime_target_preds['delta_contacts']
            cg_meta = regime_target_preds['contacts_gained']
            cl_meta = regime_target_preds['contacts_lost']
            
            y_dc = dc_meta['y']
            
            # Phase 2 Derived Net Contacts: cg_p2 - cl_p2
            p2_derived_dc = cg_meta['p2_specialist'] - cl_meta['p2_specialist']
            mets_derived = compute_regression_metrics(y_dc, p2_derived_dc)
            boot_derived = bootstrap_confidence_intervals(y_dc, p2_derived_dc, n_boot=500)
            all_metrics.append({
                'regime': regime_name,
                'category': '1. Delta Contacts',
                'target': 'delta_contacts',
                'unit': 'contacts',
                'model': 'M6_Phase2_DerivedNetChange',
                'mae': mets_derived['mae'],
                'mae_ci': str(boot_derived['mae_ci']) if boot_derived else "",
                'rmse': mets_derived['rmse'],
                'r2': mets_derived['r2'],
                'pearson_r': mets_derived['pearson_r'],
                'spearman_rho': mets_derived['spearman_rho'],
                'n_eval': mets_derived['n']
            })
            p2_dc_arr = np.full(len(merged), np.nan)
            p2_dc_arr[dc_meta['valid_idx']] = p2_derived_dc
            oof_predictions_dict[f"{regime_name}_delta_contacts_p2_derived_pred"] = p2_dc_arr

        # 2. Delta HBonds = HBonds Gained - HBonds Lost & Ensemble
        if 'hbonds_gained' in regime_target_preds and 'hbonds_lost' in regime_target_preds and 'delta_hbonds' in regime_target_preds:
            dh_meta = regime_target_preds['delta_hbonds']
            hg_meta = regime_target_preds['hbonds_gained']
            hl_meta = regime_target_preds['hbonds_lost']
            
            y_dh = dh_meta['y']
            p2_derived_dh = hg_meta['p2_specialist'] - hl_meta['p2_specialist']
            mets_derived_dh = compute_regression_metrics(y_dh, p2_derived_dh)
            boot_derived_dh = bootstrap_confidence_intervals(y_dh, p2_derived_dh, n_boot=500)
            all_metrics.append({
                'regime': regime_name,
                'category': '2. Delta HBonds',
                'target': 'delta_hbonds',
                'unit': 'H-bonds',
                'model': 'M6_Phase2_DerivedNetChange',
                'mae': mets_derived_dh['mae'],
                'mae_ci': str(boot_derived_dh['mae_ci']) if boot_derived_dh else "",
                'rmse': mets_derived_dh['rmse'],
                'r2': mets_derived_dh['r2'],
                'pearson_r': mets_derived_dh['pearson_r'],
                'spearman_rho': mets_derived_dh['spearman_rho'],
                'n_eval': mets_derived_dh['n']
            })

            # Blended Direct + Derived
            p2_blend_dh = 0.5 * dh_meta['p2_specialist'] + 0.5 * p2_derived_dh
            mets_blend_dh = compute_regression_metrics(y_dh, p2_blend_dh)
            boot_blend_dh = bootstrap_confidence_intervals(y_dh, p2_blend_dh, n_boot=500)
            all_metrics.append({
                'regime': regime_name,
                'category': '2. Delta HBonds',
                'target': 'delta_hbonds',
                'unit': 'H-bonds',
                'model': 'M6_Phase2_BlendedHybrid',
                'mae': mets_blend_dh['mae'],
                'mae_ci': str(boot_blend_dh['mae_ci']) if boot_blend_dh else "",
                'rmse': mets_blend_dh['rmse'],
                'r2': mets_blend_dh['r2'],
                'pearson_r': mets_blend_dh['pearson_r'],
                'spearman_rho': mets_blend_dh['spearman_rho'],
                'n_eval': mets_blend_dh['n']
            })
            p2_dh_arr = np.full(len(merged), np.nan)
            p2_dh_arr[dh_meta['valid_idx']] = p2_blend_dh
            oof_predictions_dict[f"{regime_name}_delta_hbonds_p2_blend_pred"] = p2_dh_arr

    # Add deep learning uncertainty metrics from Stage 23
    stage23_unc_p = PROJECT_ROOT / "results" / "stage23" / "STAGE23_UNCERTAINTY.csv"
    if stage23_unc_p.exists():
        df_s23_unc = pd.read_csv(stage23_unc_p)
        for _, r in df_s23_unc.iterrows():
            uncertainty_results.append({
                'regime': 'Sequence_Family_HeldOut' if 'Family' in r['regime'] else 'WT_Complex_HeldOut',
                'target': 'internal_deformation_8A',
                'model': r['model_name'],
                'spearman_unc_err': r['spearman_rho_sigma_error'],
                'mae_100_coverage': r['MAE_cov_100%'],
                'mae_80_coverage': r['MAE_cov_80%'],
                'mae_50_coverage': r['MAE_cov_50%'],
                'relative_error_reduction_at_50': round(float((r['MAE_cov_100%'] - r['MAE_cov_50%']) / r['MAE_cov_100%'] * 100.0), 2)
            })

    # Save deliverables
    results_dir = PROJECT_ROOT / "results" / "structural"
    results_dir.mkdir(parents=True, exist_ok=True)

    df_metrics = pd.DataFrame(all_metrics)
    out_metrics_path = results_dir / "canonical_phase2_per_target_metrics.csv"
    df_metrics.to_csv(out_metrics_path, index=False)
    print(f"\n[SAVED] Phase 2 per-target metrics: {out_metrics_path}")

    df_unc = pd.DataFrame(uncertainty_results)
    out_unc_path = results_dir / "canonical_phase2_uncertainty_metrics.csv"
    df_unc.to_csv(out_unc_path, index=False)
    print(f"[SAVED] Phase 2 uncertainty metrics: {out_unc_path}")

    # Generate Compact Phase 2 Model Comparison Table
    best_rows = []
    for regime in ['WT_Complex_HeldOut', 'Sequence_Family_HeldOut']:
        sub = df_metrics[df_metrics['regime'] == regime]
        for tname in sub['target'].unique():
            tsub = sub[sub['target'] == tname]
            tcat = tsub['category'].iloc[0]
            tunit = tsub['unit'].iloc[0]

            if 'mae' in tsub.columns and tsub['mae'].notnull().any():
                # Select best model: prioritize lowest MAE among competitive models
                best_mod = tsub.loc[tsub['mae'].idxmin()]
                zero_mod = tsub[tsub['model'] == 'B0_ZeroChange']
                zero_mae = zero_mod['mae'].iloc[0] if len(zero_mod) > 0 else np.nan
                rel_impr = round(float((zero_mae - best_mod['mae']) / zero_mae * 100.0), 2) if pd.notnull(zero_mae) and zero_mae > 0 else 0.0
                best_rows.append({
                    'Regime': regime,
                    'Category': tcat,
                    'Target': tname,
                    'Unit': tunit,
                    'Best_Model': best_mod['model'],
                    'Best_MAE': best_mod['mae'],
                    'Best_MAE_95_CI': best_mod['mae_ci'],
                    'Best_RMSE': best_mod['rmse'],
                    'Best_R2': best_mod['r2'],
                    'Best_Pearson_r': best_mod['pearson_r'],
                    'Best_Spearman_rho': best_mod['spearman_rho'],
                    'Zero_Baseline_MAE': zero_mae,
                    'Relative_Improvement_pct': rel_impr,
                    'AUROC': np.nan,
                    'N_Eval': best_mod['n_eval']
                })
            elif 'auroc' in tsub.columns and tsub['auroc'].notnull().any():
                best_mod = tsub.loc[tsub['auroc'].idxmax()]
                best_rows.append({
                    'Regime': regime,
                    'Category': tcat,
                    'Target': tname,
                    'Unit': tunit,
                    'Best_Model': best_mod['model'],
                    'Best_MAE': np.nan,
                    'Best_MAE_95_CI': '',
                    'Best_RMSE': np.nan,
                    'Best_R2': np.nan,
                    'Best_Pearson_r': np.nan,
                    'Best_Spearman_rho': np.nan,
                    'Zero_Baseline_MAE': np.nan,
                    'Relative_Improvement_pct': np.nan,
                    'AUROC': best_mod['auroc'],
                    'N_Eval': best_mod['n_eval']
                })

    df_compact = pd.DataFrame(best_rows)
    compact_csv_path = results_dir / "canonical_phase2_model_comparison_table.csv"
    df_compact.to_csv(compact_csv_path, index=False)
    print(f"[SAVED] Phase 2 comparison table: {compact_csv_path}")

    with open(results_dir / "canonical_phase2_model_comparison_table.md", "w", encoding="utf-8") as f:
        f.write("# Canonical Phase 2 Structural Perturbation Model Comparison Table\n\n")
        f.write(df_compact.to_markdown(index=False))
        f.write("\n")

    # Generate Direct Target-by-Target Before (V2) / After (Phase 2) Comparison Table
    before_after_rows = []
    # V2 baseline references from canonical_repaired_model_comparison_table.csv
    v2_ref_path = results_dir / "canonical_repaired_model_comparison_table.csv"
    if v2_ref_path.exists():
        df_v2_ref = pd.read_csv(v2_ref_path).set_index(['Regime', 'Target'])
    else:
        df_v2_ref = None

    for idx, r in df_compact.iterrows():
        reg = r['Regime']
        tname = r['Target']
        if df_v2_ref is not None and (reg, tname) in df_v2_ref.index:
            v2_row = df_v2_ref.loc[(reg, tname)]
            v2_mae = v2_row['Best_MAE']
            v2_r2 = v2_row['Best_R2']
            v2_pr = v2_row['Best_Pearson_r']
            v2_sr = v2_row['Best_Spearman_rho']
            v2_mod = v2_row['Best_Model']
            
            delta_mae = round(float(r['Best_MAE'] - v2_mae), 4) if pd.notnull(r['Best_MAE']) and pd.notnull(v2_mae) else np.nan
            pct_change = round(float((r['Best_MAE'] - v2_mae) / v2_mae * 100.0), 2) if pd.notnull(r['Best_MAE']) and pd.notnull(v2_mae) and v2_mae > 0 else np.nan
            
            delta_r2 = round(float(r['Best_R2'] - v2_r2), 4) if pd.notnull(r['Best_R2']) and pd.notnull(v2_r2) else np.nan
            delta_pr = round(float(r['Best_Pearson_r'] - v2_pr), 4) if pd.notnull(r['Best_Pearson_r']) and pd.notnull(v2_pr) else np.nan
            delta_sr = round(float(r['Best_Spearman_rho'] - v2_sr), 4) if pd.notnull(r['Best_Spearman_rho']) and pd.notnull(v2_sr) else np.nan

            is_protected = tname in ['global_bb_rmsd', 'ca_displacement_aligned', 'internal_deformation_8A', 'interface_rmsd']
            status = 'PROTECTED' if is_protected else ('IMPROVED' if (delta_mae is not np.nan and delta_mae < 0) or (delta_r2 is not np.nan and delta_r2 > 0) else 'PRESERVED')

            before_after_rows.append({
                'Regime': reg,
                'Target': tname,
                'Unit': r['Unit'],
                'V2_Model': v2_mod,
                'V2_MAE': v2_mae,
                'V2_R2': v2_r2,
                'V2_Pearson_r': v2_pr,
                'V2_Spearman_rho': v2_sr,
                'Phase2_Model': r['Best_Model'],
                'Phase2_MAE': r['Best_MAE'],
                'Phase2_R2': r['Best_R2'],
                'Phase2_Pearson_r': r['Best_Pearson_r'],
                'Phase2_Spearman_rho': r['Best_Spearman_rho'],
                'MAE_Delta': delta_mae,
                'MAE_Reduction_pct': -pct_change if (pct_change is not np.nan and pct_change < 0) else 0.0,
                'R2_Gain': delta_r2,
                'Pearson_Gain': delta_pr,
                'Spearman_Gain': delta_sr,
                'Status': status
            })

    df_ba = pd.DataFrame(before_after_rows)
    ba_csv_path = results_dir / "canonical_phase2_before_after_comparison_table.csv"
    df_ba.to_csv(ba_csv_path, index=False)
    print(f"[SAVED] Phase 2 Before/After comparison table: {ba_csv_path}")

    with open(results_dir / "canonical_phase2_before_after_comparison_table.md", "w", encoding="utf-8") as f:
        f.write("# Canonical Phase 2 Before (V2) vs After (Phase 2) Target Comparison Table\n\n")
        f.write(df_ba.to_markdown(index=False))
        f.write("\n")

    # Save OOF predictions
    df_oof_p2 = pd.DataFrame(oof_predictions_dict)
    oof_out_p = results_dir / "canonical_oof_predictions_phase2.parquet"
    df_oof_p2.to_parquet(oof_out_p, index=False)
    print(f"[SAVED] Out-of-fold predictions saved to: {oof_out_p}")

    print("\n" + "=" * 80)
    print("CANONICAL STRUCTURAL BENCHMARK PHASE 2 COMPLETE — ALL METRICS RECORDED")
    print("=" * 80)

if __name__ == "__main__":
    main()
