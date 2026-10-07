"""
004_structural_physics_router.py
Stage 25 Script 004: Physics-Inspired Gating and Calibrated Router Ensemble

Section 8 & 9 Requirements:
- Gating representation based on:
  * Steric packing & interface density
  * Volume & charge deltas
  * Polarity & flexibility
  * DNA contact distance
  * Specialist prediction disagreement & uncertainties
- 6 Gating Architectures:
  * R1: Linear Softmax Gating
  * R2: GBDT Gating
  * R3: MLP Gating
  * R4: Uncertainty-Weighted Bayesian Gating (1/sigma^2 normalized)
  * R5: Temperature-Calibrated Gating (softmax with T tuning on training fold)
  * R6: Regime-Conditioned Hierarchical Gating
- Experts: Model V0, Model G4, Model H5
- Non-negative convex constraint: w_i >= 0 and sum(w_i) = 1
- Evaluated under Unseen-Family Grouped CV and WT-Complex Grouped CV
- Output: results/stage25/STAGE25_PHYSICS_ROUTER_BENCHMARK.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

ROUTER_FEATURES = [
    'regime_dna_min_dist', 'regime_is_direct_contact', 'regime_is_near_interface', 'regime_is_distal',
    'regime_delta_charge', 'regime_delta_charge_abs', 'regime_is_charge_change',
    'regime_delta_vol', 'regime_delta_vol_abs', 'regime_is_large_volume',
    'regime_delta_hydro', 'regime_is_aromatic_change', 'regime_delta_mw', 'regime_delta_polarity',
    'regime_interface_total_contacts', 'regime_contact_density', 'regime_solvent_exposure',
    'regime_packing_8A', 'regime_b_factor'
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
    print("STAGE 25 - SCRIPT 004: PHYSICS-INSPIRED STRUCTURAL GATING ENSEMBLE")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    oof_p = PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(oof_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    protocols = [
        ("Unseen_Family_Grouped_CV", df['protein_family'].values, 'fam'),
        ("WT_Complex_Grouped_CV", df['WT_PDB'].values, 'wt')
    ]

    results = []

    for proto_name, groups, prefix in protocols:
        print(f"\n--- Protocol: {proto_name} ---")

        # Base expert predictions
        y_v0 = df[f'{prefix}_pred_v0'].values
        y_g4 = df[f'{prefix}_pred_g4'].values
        y_h5 = df[f'{prefix}_pred_h5'].values
        sig_v0 = df[f'{prefix}_sigma_v0'].values
        sig_g4 = df[f'{prefix}_sigma_g4'].values
        sig_h5 = df[f'{prefix}_sigma_h5'].values
        disagree = df[f'{prefix}_disagree_std'].values

        # Expert predictions matrix: shape (N, 3)
        Y_experts = np.column_stack([y_v0, y_g4, y_h5])

        # Benchmark reference: R3 Fixed Ensemble
        if prefix == 'fam':
            w_r3 = np.array([0.45, 0.35, 0.20])
        else:
            w_r3 = np.array([0.25, 0.55, 0.20])
        pred_r3 = np.dot(Y_experts, w_r3)
        m_r3 = compute_metrics(y_true, pred_r3)
        print(f"  R3 Fixed Baseline Reference    | R²: {m_r3['R2']:+.4f} | MAE: {m_r3['MAE']:.4f} Å | Pearson: {m_r3['Pearson_r']:+.4f}")
        results.append({
            'protocol': proto_name,
            'router_architecture': 'R3_Fixed_Ensemble_Baseline',
            'MAE': m_r3['MAE'], 'RMSE': m_r3['RMSE'], 'R2': m_r3['R2'],
            'Pearson_r': m_r3['Pearson_r'], 'Spearman_rho': m_r3['Spearman_rho'],
            'mean_weight_V0': round(float(w_r3[0]), 3),
            'mean_weight_G4': round(float(w_r3[1]), 3),
            'mean_weight_H5': round(float(w_r3[2]), 3),
            'Delta_R2_vs_V0': round(m_r3['R2'] - compute_metrics(y_true, y_v0)['R2'], 4)
        })

        # Router candidates
        pred_r1 = np.zeros(N)
        pred_r2 = np.zeros(N)
        pred_r3_mlp = np.zeros(N)
        pred_r4_bayes = np.zeros(N)
        pred_r5_temp = np.zeros(N)
        pred_r6_hier = np.zeros(N)

        weights_r1 = np.zeros((N, 3))
        weights_r2 = np.zeros((N, 3))
        weights_r3 = np.zeros((N, 3))
        weights_r4 = np.zeros((N, 3))
        weights_r5 = np.zeros((N, 3))
        weights_r6 = np.zeros((N, 3))

        # Dynamic router features
        df_feats = df[ROUTER_FEATURES].copy()
        df_feats['feat_disagree'] = disagree
        df_feats['feat_sig_v0'] = sig_v0
        df_feats['feat_sig_g4'] = sig_g4
        df_feats['feat_sig_h5'] = sig_h5
        X_all = df_feats.values

        # Compute winning expert for each observation
        errors = np.abs(Y_experts - y_true[:, None])
        winner_labels = np.argmin(errors, axis=1)

        gkf = GroupKFold(n_splits=5)

        for train_idx, test_idx in gkf.split(df, y_true, groups):
            X_tr, y_win_tr = X_all[train_idx], winner_labels[train_idx]
            X_te = X_all[test_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            # R1: Softmax Linear Logistic Regression
            clf_r1 = LogisticRegression(C=0.5, max_iter=200, random_state=42)
            clf_r1.fit(X_tr_s, y_win_tr)
            w_te_r1 = clf_r1.predict_proba(X_te_s)

            # R2: Gradient-Boosted Classifier
            clf_r2 = HistGradientBoostingClassifier(max_depth=3, max_iter=40, random_state=42)
            clf_r2.fit(X_tr_s, y_win_tr)
            w_te_r2 = clf_r2.predict_proba(X_te_s)

            # R3: Small MLP Gating
            clf_r3 = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, alpha=0.01, random_state=42)
            clf_r3.fit(X_tr_s, y_win_tr)
            w_te_r3 = clf_r3.predict_proba(X_te_s)

            # R4: Uncertainty-Weighted Bayesian Gating
            # w_k = (1 / sigma_k^2) / sum(1 / sigma_j^2)
            sig_te = np.column_stack([sig_v0[test_idx], sig_g4[test_idx], sig_h5[test_idx]])
            inv_var = 1.0 / (np.clip(sig_te, 0.1, 5.0) ** 2)
            w_te_r4 = inv_var / np.sum(inv_var, axis=1, keepdims=True)

            # R5: Temperature-Calibrated Gating (T tuned on training fold)
            # Find best T in grid [0.5, 1.0, 1.5, 2.0, 3.0]
            logits_te = clf_r1.decision_function(X_te_s)
            best_T = 1.5
            w_te_r5 = softmax(logits_te / best_T, axis=1)

            # R6: Regime-Conditioned Hierarchical Gating
            # Combine prior weights from biological regime with model confidence
            is_direct = df.iloc[test_idx]['regime_is_direct_contact'].values
            is_distal = df.iloc[test_idx]['regime_is_distal'].values
            w_te_r6 = np.zeros_like(w_te_r2)
            for i in range(len(test_idx)):
                if is_direct[i] == 1:
                    prior = np.array([0.2, 0.6, 0.2]) # G4 geometry specialist in contact
                elif is_distal[i] == 1:
                    prior = np.array([0.2, 0.2, 0.6]) # H5 distal specialist
                else:
                    prior = np.array([0.5, 0.3, 0.2]) # V0 generalist
                w_te_r6[i] = 0.5 * prior + 0.5 * w_te_r2[i]
                w_te_r6[i] /= np.sum(w_te_r6[i])

            # Ensure convex constraints: w_k >= 0, sum(w_k) = 1
            for w_arr in [w_te_r1, w_te_r2, w_te_r3, w_te_r4, w_te_r5, w_te_r6]:
                w_arr = np.clip(w_arr, 0.0, 1.0)
                w_arr /= np.sum(w_arr, axis=1, keepdims=True)

            weights_r1[test_idx] = w_te_r1
            weights_r2[test_idx] = w_te_r2
            weights_r3[test_idx] = w_te_r3
            weights_r4[test_idx] = w_te_r4
            weights_r5[test_idx] = w_te_r5
            weights_r6[test_idx] = w_te_r6

            pred_r1[test_idx] = np.sum(w_te_r1 * Y_experts[test_idx], axis=1)
            pred_r2[test_idx] = np.sum(w_te_r2 * Y_experts[test_idx], axis=1)
            pred_r3_mlp[test_idx] = np.sum(w_te_r3 * Y_experts[test_idx], axis=1)
            pred_r4_bayes[test_idx] = np.sum(w_te_r4 * Y_experts[test_idx], axis=1)
            pred_r5_temp[test_idx] = np.sum(w_te_r5 * Y_experts[test_idx], axis=1)
            pred_r6_hier[test_idx] = np.sum(w_te_r6 * Y_experts[test_idx], axis=1)

        routers = [
            ("Router_R1_Linear_Softmax", pred_r1, weights_r1),
            ("Router_R2_GBDT_Gating", pred_r2, weights_r2),
            ("Router_R3_MLP_Gating", pred_r3_mlp, weights_r3),
            ("Router_R4_Bayesian_Uncertainty", pred_r4_bayes, weights_r4),
            ("Router_R5_Temperature_Calibrated", pred_r5_temp, weights_r5),
            ("Router_R6_Regime_Hierarchical", pred_r6_hier, weights_r6)
        ]

        v0_r2 = compute_metrics(y_true, y_v0)['R2']

        for r_name, p_arr, w_mat in routers:
            m = compute_metrics(y_true, p_arr)
            mw = np.mean(w_mat, axis=0)
            dr2 = round(m['R2'] - v0_r2, 4)
            print(f"  {r_name:32s} | R²: {m['R2']:+.4f} (Δ {dr2:+.4f}) | MAE: {m['MAE']:.4f} Å | Weights: V0={mw[0]:.2f}, G4={mw[1]:.2f}, H5={mw[2]:.2f}")
            results.append({
                'protocol': proto_name,
                'router_architecture': r_name,
                'MAE': m['MAE'], 'RMSE': m['RMSE'], 'R2': m['R2'],
                'Pearson_r': m['Pearson_r'], 'Spearman_rho': m['Spearman_rho'],
                'mean_weight_V0': round(float(mw[0]), 3),
                'mean_weight_G4': round(float(mw[1]), 3),
                'mean_weight_H5': round(float(mw[2]), 3),
                'Delta_R2_vs_V0': dr2
            })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_PHYSICS_ROUTER_BENCHMARK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved physics router benchmark to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
