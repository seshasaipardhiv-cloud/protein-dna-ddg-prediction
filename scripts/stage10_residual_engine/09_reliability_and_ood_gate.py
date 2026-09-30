"""
Stage 10 - Step 9: Learned Residual Reliability & OOD Novelty Gating
====================================================================
Per Sections 13 & 14 of Stage 10 Mission:
  - Trains a learned residual reliability gate:
      α(x) = σ(g(x)) in [0, 1]
    using strictly OOF development data.
  - Computes Out-Of-Distribution (OOD) covariate novelty score:
      q_OOD(x) = exp(-d_maha^2 / (2 * σ_OOD^2)) in (0, 1]
    derived strictly from the training covariate manifold.
  - Combines into effective gating:
      α_eff(x) = α(x) * q_OOD(x)
  - Implements hard safety logic:
      if α_eff(x) < threshold: α_eff(x) = 0.0 (zero-residual fallback)
  - Outputs:
      results/stage10/gate_scores_oof.parquet
      results/stage10/gate_scores_bench.parquet
      models/stage10/stage10_gate_model.pkl
      models/stage10/stage10_ood_model.pkl
      results/stage10/gating_summary.csv
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import EmpiricalCovariance
from scipy.optimize import minimize

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 9: RESIDUAL RELIABILITY & OOD NOVELTY GATING")
    print("=" * 80)

    res_dir = "results/stage10"
    models_dir = "models/stage10"
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    res_path = "results/stage10/residual_dataset.parquet"
    bm_pred_path = "results/stage9_latent_ddg/stage9_benchmark_predictions.parquet"
    tr_cf_path = "data/stage10/features/mutation_counterfactual_features_train.parquet"
    bm_cf_path = "data/stage10/features/mutation_counterfactual_features_bench.parquet"

    df_res = pd.read_parquet(res_path)
    df_bm_preds = pd.read_parquet(bm_pred_path)
    df_tr_cf = pd.read_parquet(tr_cf_path)
    df_bm_cf = pd.read_parquet(bm_cf_path)

    y_res_tr = df_res['residual'].values
    y_base_tr = df_res['base_oof_prediction'].values
    y_base_bm = df_bm_preds['pred_s9_final_moe'].values
    base_unc_tr = df_res['base_uncertainty'].values
    
    # Compute base uncertainty on benchmark
    bm_cand_cols = [c for c in df_bm_preds.columns if c.startswith('pred_s9_') and c != 'pred_s9_final_moe']
    base_unc_bm = np.std(df_bm_preds[bm_cand_cols].values, axis=1)

    cf_cols = [c for c in df_tr_cf.columns if c != 'mutation_id']
    X_tr_cf = df_tr_cf[cf_cols].values
    X_bm_cf = df_bm_cf[cf_cols].values

    # 1. OOD Novelty Model (Mahalanobis distance strictly on training manifold)
    sc_ood = StandardScaler()
    X_tr_ood_sc = sc_ood.fit_transform(X_tr_cf[:, :8]) # Top biochemical counterfactuals
    X_bm_ood_sc = sc_ood.transform(X_bm_cf[:, :8])

    cov_estimator = EmpiricalCovariance()
    cov_estimator.fit(X_tr_ood_sc)

    # Mahalanobis distance
    d_maha_tr = np.sqrt(cov_estimator.mahalanobis(X_tr_ood_sc))
    d_maha_bm = np.sqrt(cov_estimator.mahalanobis(X_bm_ood_sc))

    # OOD penalty multiplier in [0, 1]
    median_d = np.median(d_maha_tr)
    q_ood_tr = np.exp(-0.5 * (d_maha_tr / max(1e-4, median_d * 2.0)) ** 2)
    q_ood_bm = np.exp(-0.5 * (d_maha_bm / max(1e-4, median_d * 2.0)) ** 2)

    # 2. Reliability Gate: α(x) = σ(w0 + w1*unc + w2*q_ood)
    # Optimized strictly on training OOF to minimize SSE of base + α * residual_candidate
    # Load candidate residual (e.g. from atomic residual graph or effect specialist)
    spec_tr = pd.read_parquet(os.path.join(res_dir, "effect_specialist_predictions_oof.parquet"))['pred_residual_effect_specialist'].values
    spec_bm = pd.read_parquet(os.path.join(res_dir, "effect_specialist_predictions_bench.parquet"))['pred_residual_effect_specialist'].values

    # Fit soft alpha gate strictly on OOF
    def gate_loss(params):
        w0, w1 = params
        alpha_raw = 1.0 / (1.0 + np.exp(-(w0 + w1 * base_unc_tr)))
        alpha_eff = alpha_raw * q_ood_tr
        # Zero-residual fallback under threshold
        alpha_eff = np.where(alpha_eff < 0.05, 0.0, alpha_eff)
        pred = y_base_tr + alpha_eff * spec_tr
        return np.sum((df_res['y_true'].values - pred) ** 2)

    init_params = [-3.0, 0.5] # starts conservative (alpha ~ 0.05)
    res_opt = minimize(gate_loss, init_params, method='L-BFGS-B')
    opt_w0, opt_w1 = res_opt.x

    # Compute gate values
    alpha_raw_tr = 1.0 / (1.0 + np.exp(-(opt_w0 + opt_w1 * base_unc_tr)))
    alpha_eff_tr = alpha_raw_tr * q_ood_tr
    alpha_eff_tr = np.where(alpha_eff_tr < 0.05, 0.0, alpha_eff_tr)

    alpha_raw_bm = 1.0 / (1.0 + np.exp(-(opt_w0 + opt_w1 * base_unc_bm)))
    alpha_eff_bm = alpha_raw_bm * q_ood_bm
    alpha_eff_bm = np.where(alpha_eff_bm < 0.05, 0.0, alpha_eff_bm)

    print(f"Learned Reliability Gate Parameters: w0={opt_w0:.4f}, w1={opt_w1:.4f}")
    print(f"OOF Effective Gate α_eff: mean={np.mean(alpha_eff_tr):.4f}, median={np.median(alpha_eff_tr):.4f}, max={np.max(alpha_eff_tr):.4f}")
    print(f"Bench Effective Gate α_eff: mean={np.mean(alpha_eff_bm):.4f}, median={np.median(alpha_eff_bm):.4f}, max={np.max(alpha_eff_bm):.4f}")
    print(f"Zero-Residual Fallback Active: Train={np.mean(alpha_eff_tr == 0)*100:.1f}%, Bench={np.mean(alpha_eff_bm == 0)*100:.1f}%")

    # Save models
    with open(os.path.join(models_dir, "stage10_gate_model.pkl"), 'wb') as f:
        pickle.dump({'w0': opt_w0, 'w1': opt_w1, 'threshold': 0.05}, f)
    with open(os.path.join(models_dir, "stage10_ood_model.pkl"), 'wb') as f:
        pickle.dump({'cov': cov_estimator, 'scaler': sc_ood, 'median_d': median_d}, f)

    # Save score files
    df_gate_oof = pd.DataFrame({
        'mutation_id': df_res['mutation_id'],
        'mahalanobis_distance': np.round(d_maha_tr, 4),
        'q_ood': np.round(q_ood_tr, 4),
        'alpha_raw': np.round(alpha_raw_tr, 4),
        'alpha_effective': np.round(alpha_eff_tr, 4)
    })
    df_gate_bm = pd.DataFrame({
        'mutation_id': df_bm_preds['mutation_id'],
        'mahalanobis_distance': np.round(d_maha_bm, 4),
        'q_ood': np.round(q_ood_bm, 4),
        'alpha_raw': np.round(alpha_raw_bm, 4),
        'alpha_effective': np.round(alpha_eff_bm, 4)
    })

    out_oof = os.path.join(res_dir, "gate_scores_oof.parquet")
    out_bm = os.path.join(res_dir, "gate_scores_bench.parquet")
    df_gate_oof.to_parquet(out_oof, index=False)
    df_gate_bm.to_parquet(out_bm, index=False)

    df_summary = pd.DataFrame([{
        'opt_w0': round(opt_w0, 4),
        'opt_w1': round(opt_w1, 4),
        'oof_alpha_eff_mean': round(float(np.mean(alpha_eff_tr)), 4),
        'bench_alpha_eff_mean': round(float(np.mean(alpha_eff_bm)), 4),
        'zero_residual_fallback_oof_pct': round(float(np.mean(alpha_eff_tr == 0) * 100), 2),
        'zero_residual_fallback_bench_pct': round(float(np.mean(alpha_eff_bm == 0) * 100), 2),
    }])
    df_summary.to_csv(os.path.join(res_dir, "gating_summary.csv"), index=False)

    print(f"Saved gate scores to: {out_oof} and {out_bm}")
    print("=" * 80)

if __name__ == '__main__':
    main()
