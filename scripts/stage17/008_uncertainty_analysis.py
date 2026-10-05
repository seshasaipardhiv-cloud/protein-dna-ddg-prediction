"""
008_uncertainty_analysis.py
Stage 17 Uncertainty Quantification & Selective Prediction Analysis

Quantifies epistemic and aleatoric uncertainty for continuous targets:
1. Primary: Internal Deformation (8.0 A neighborhood)
2. Aligned C-alpha Displacement (Kabsch)
3. Delta Contacts (Residue-Pair)

Ensemble uncertainty method:
- 10-member bagged ensemble with perturbed feature subsampling and random seeds.
- Prediction: ensemble mean mu(x)
- Epistemic Uncertainty: ensemble standard deviation sigma(x)

Evaluates:
- Error vs Uncertainty correlation (Spearman rho between absolute error and uncertainty)
- Empirical interval coverage (nominal 68% and 95% coverage)
- Selective MAE across uncertainty thresholds:
    - Full cohort (100%)
    - Top 50% most confident (lowest 50% sigma)
    - Top 25% most confident (lowest 25% sigma)

Outputs:
- results/stage17/STAGE17_UNCERTAINTY_METRICS.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

def evaluate_uncertainty(y_true, oof_preds_mat, target_name):
    """
    oof_preds_mat: shape (N, n_ensemble)
    """
    mu = np.mean(oof_preds_mat, axis=1)
    sigma = np.std(oof_preds_mat, axis=1)
    abs_err = np.abs(y_true - mu)
    
    # 1. Error vs uncertainty correlation
    rho_err_unc, p_rho = spearmanr(abs_err, sigma) if np.std(sigma) > 1e-6 else (0.0, 1.0)
    
    # 2. Coverage
    cov_1sigma = float(np.mean(abs_err <= sigma))
    cov_2sigma = float(np.mean(abs_err <= 1.96 * sigma))
    
    # 3. Selective MAE
    mae_all = float(mean_absolute_error(y_true, mu))
    
    # Top 50%
    q50 = np.percentile(sigma, 50)
    idx_50 = (sigma <= q50)
    mae_50 = float(mean_absolute_error(y_true[idx_50], mu[idx_50]))
    
    # Top 25%
    q25 = np.percentile(sigma, 25)
    idx_25 = (sigma <= q25)
    mae_25 = float(mean_absolute_error(y_true[idx_25], mu[idx_25]))
    
    return {
        'Target': target_name,
        'N_Obs': len(y_true),
        'Mean_Uncertainty': float(np.mean(sigma)),
        'Error_vs_Uncertainty_Spearman_rho': float(rho_err_unc),
        'Error_vs_Uncertainty_p_val': float(p_rho),
        'Coverage_68pct_Nominal': cov_1sigma,
        'Coverage_95pct_Nominal': cov_2sigma,
        'Full_Cohort_MAE': mae_all,
        'Selective_MAE_50pct_Confident': mae_50,
        'Selective_MAE_25pct_Confident': mae_25,
        'Selective_Gain_50pct': (mae_all - mae_50) / mae_all if mae_all > 1e-6 else 0.0,
        'Selective_Gain_25pct': (mae_all - mae_25) / mae_all if mae_all > 1e-6 else 0.0
    }

def main():
    print("=" * 80)
    print("STAGE 17 - SCRIPT 008: UNCERTAINTY QUANTIFICATION & SELECTIVE MAE")
    print("=" * 80)

    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    features_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")

    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_feat = pd.read_parquet(features_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")

    dev_df = df_rep.join(df_feat[[c for c in df_feat.columns if c.startswith("INPUT_")]])
    dev_df = dev_df.join(df_splits[['split_a_complex_fold']])
    dev_df = dev_df[dev_df['is_dev_pool']].copy().reset_index()

    feat_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    fold_col = dev_df['split_a_complex_fold'].values
    folds = sorted([f for f in np.unique(fold_col) if f >= 0])

    targets = [
        ('internal_deformation_repaired', 'Internal Deformation (8A)'),
        ('ca_displacement_repaired', 'Ca Displacement (Kabsch)'),
        ('delta_contacts_repaired', 'Delta Contacts (Residue-Pair)')
    ]

    n_ensemble = 10
    results = []

    for tgt_col, tgt_desc in targets:
        y = dev_df[tgt_col].values
        valid_idx = ~np.isnan(y)
        y_valid = y[valid_idx]
        dev_sub = dev_df[valid_idx].copy().reset_index(drop=True)
        X = dev_sub[feat_cols].values
        f_sub = fold_col[valid_idx]

        oof_ensemble = np.zeros((len(dev_sub), n_ensemble))

        print(f"\nEvaluating ensemble uncertainty for: {tgt_desc} ...")
        for m_idx in range(n_ensemble):
            seed = 42 + m_idx * 17
            for f in folds:
                tr = (f_sub != f)
                te = (f_sub == f)
                # Feature subsampling
                rng = np.random.RandomState(int(seed + f))
                sub_feats = rng.choice(X.shape[1], size=int(X.shape[1] * 0.85), replace=False)
                
                model = HistGradientBoostingRegressor(
                    max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=seed
                )
                model.fit(X[tr][:, sub_feats], y_valid[tr])
                oof_ensemble[te, m_idx] = model.predict(X[te][:, sub_feats])

        m_res = evaluate_uncertainty(y_valid, oof_ensemble, tgt_desc)
        results.append(m_res)
        print(f"  Full MAE: {m_res['Full_Cohort_MAE']:.3f} -> 50% confident: {m_res['Selective_MAE_50pct_Confident']:.3f} -> 25% confident: {m_res['Selective_MAE_25pct_Confident']:.3f}")
        print(f"  Error vs Uncertainty correlation: rho = {m_res['Error_vs_Uncertainty_Spearman_rho']:+.3f} (p = {m_res['Error_vs_Uncertainty_p_val']:.3e})")
        print(f"  Nominal 68% Coverage: {m_res['Coverage_68pct_Nominal']*100:.1f}% | 95% Coverage: {m_res['Coverage_95pct_Nominal']*100:.1f}%")

    df_res = pd.DataFrame(results)
    out_csv = Path("results/stage17/STAGE17_UNCERTAINTY_METRICS.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved uncertainty metrics to {out_csv}")

if __name__ == '__main__':
    main()
