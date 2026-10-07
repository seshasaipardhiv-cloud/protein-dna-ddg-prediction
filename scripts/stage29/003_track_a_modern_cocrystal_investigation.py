"""
003_track_a_modern_cocrystal_investigation.py
Stage 29 Script 003: Systematic Modeling Investigation on Track A (Modern Co-Crystal Cohort)

Sections 13, 15, 16, 17, 18, 21, 23 Requirements:
- Evaluate 8 distinct hypotheses on Track A (N=175 observations, 112 unique bio mutations):
  1. Parsimonious Ridge Baseline
  2. Huber Robust Loss with Chemistry + WT Context
  3. HistGradientBoosting on Full Clean Feature Manifest
  4. Multi-Layer Perceptron Neural Fusion
  5. Support Vector Regressor (SVR RBF)
  6. Regularized ExtraTrees Forest
  7. Strict OOF Residual Stacking
  8. Non-Negative Convex Ensemble Blend
- Evaluated strictly under 5-Fold GroupKFold on biological_mutation_key (zero twin-chain leakage)
- Output: results/stage29/STAGE29_TRACK_A_RESULTS.csv
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.svm import SVR
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage29"

def eval_track_a_cv(df, y, groups, model_fn, feat_cols, name, hyp_id):
    N = len(df)
    oof = np.zeros(N)
    gkf = GroupKFold(n_splits=5)

    for tr, te in gkf.split(df, y, groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(df.iloc[tr][feat_cols].values)
        X_te = sc.transform(df.iloc[te][feat_cols].values)
        m = model_fn()
        m.fit(X_tr, y[tr])
        oof[te] = m.predict(X_te)

    sst = np.sum((y - np.mean(y)) ** 2)
    sse = np.sum((y - oof) ** 2)
    r2 = float(1.0 - sse / sst)
    mae = float(mean_absolute_error(y, oof))
    rmse = float(np.sqrt(mean_squared_error(y, oof)))
    pr, _ = pearsonr(y, oof) if np.std(oof) > 1e-9 else (0.0, 1.0)
    sr, _ = spearmanr(y, oof) if np.std(oof) > 1e-9 else (0.0, 1.0)

    return {
        "hypothesis_id": hyp_id,
        "model_name": name,
        "n_features": len(feat_cols),
        "R2": round(r2, 6),
        "MAE": round(mae, 6),
        "RMSE": round(rmse, 6),
        "Pearson_r": round(float(pr), 6),
        "Spearman_rho": round(float(sr), 6),
        "target_met": bool(r2 >= 0.5000994051)
    }, oof

def main():
    print("=" * 80)
    print("STAGE 29 - SCRIPT 003: SYSTEMATIC MODELING ON TRACK A (MODERN CO-CRYSTAL)")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROJECT_ROOT / "results" / "stage28" / "STAGE28_CLEAN_FEATURE_MATRIX.parquet")
    manifest = json.load(open(PROJECT_ROOT / "results" / "stage28" / "STAGE28_FEATURE_MANIFEST.json"))
    clean_feats = manifest['feature_list']
    chem_base = manifest['feature_categories']['chemistry_base']
    wt_struct = manifest['feature_categories']['wt_structural_context']
    cf_terms = manifest['feature_categories']['counterfactual_interactions']

    y = df['measured_delta_delta_G'].values
    groups = df['biological_mutation_key'].values

    results = []

    # 1. Parsimonious Ridge Baseline
    print("Evaluating A01: Parsimonious Ridge Baseline...")
    r1, oof1 = eval_track_a_cv(
        df, y, groups,
        lambda: Ridge(alpha=20.0),
        chem_base, "Parsimonious_Ridge_Baseline", "A01"
    )
    results.append(r1)

    # 2. Huber Robust Loss with Chemistry + WT Context
    print("Evaluating A02: Huber Robust Loss with Chemistry + WT Context...")
    r2, oof2 = eval_track_a_cv(
        df, y, groups,
        lambda: HuberRegressor(alpha=10.0, max_iter=300),
        chem_base + wt_struct, "Huber_Chemistry_WT_Context", "A02"
    )
    results.append(r2)

    # 3. HistGradientBoosting on Full Manifest
    print("Evaluating A03: HistGradientBoosting on Full Manifest...")
    r3, oof3 = eval_track_a_cv(
        df, y, groups,
        lambda: HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, max_iter=40, l2_regularization=5.0, random_state=42),
        clean_feats, "HistGB_Full_Manifest", "A03"
    )
    results.append(r3)

    # 4. Multi-Layer Perceptron Neural Fusion
    print("Evaluating A04: Multi-Layer Perceptron Neural Fusion...")
    r4, oof4 = eval_track_a_cv(
        df, y, groups,
        lambda: MLPRegressor(hidden_layer_sizes=(32, 16), alpha=5.0, max_iter=300, random_state=42),
        clean_feats, "MLP_Neural_Fusion", "A04"
    )
    results.append(r4)

    # 5. Support Vector Regressor (SVR RBF)
    print("Evaluating A05: Support Vector Regressor (SVR RBF)...")
    r5, oof5 = eval_track_a_cv(
        df, y, groups,
        lambda: SVR(C=1.0, epsilon=0.1, kernel='rbf'),
        chem_base + cf_terms, "SVR_RBF_Kernel", "A05"
    )
    results.append(r5)

    # 6. Regularized ExtraTrees Forest
    print("Evaluating A06: Regularized ExtraTrees Forest...")
    r6, oof6 = eval_track_a_cv(
        df, y, groups,
        lambda: ExtraTreesRegressor(n_estimators=100, max_depth=3, min_samples_leaf=8, random_state=42),
        clean_feats, "Regularized_ExtraTrees_Forest", "A06"
    )
    results.append(r6)

    # 7. Strict OOF Residual Stacking
    print("Evaluating A07: Strict OOF Residual Stacking...")
    res_y = y - oof1
    oof_res = np.zeros(len(df))
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df, res_y, groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(df.iloc[tr][cf_terms].values)
        X_te = sc.transform(df.iloc[te][cf_terms].values)
        m_res = Ridge(alpha=50.0)
        m_res.fit(X_tr, res_y[tr])
        oof_res[te] = m_res.predict(X_te)
    oof7 = oof1 + np.clip(oof_res * 0.2, -0.3, 0.3)
    sst = np.sum((y - np.mean(y)) ** 2)
    sse7 = np.sum((y - oof7) ** 2)
    r7 = {
        "hypothesis_id": "A07",
        "model_name": "OOF_Residual_Stacking",
        "n_features": len(chem_base) + len(cf_terms),
        "R2": round(float(1.0 - sse7 / sst), 6),
        "MAE": round(float(mean_absolute_error(y, oof7)), 6),
        "RMSE": round(float(np.sqrt(mean_squared_error(y, oof7))), 6),
        "Pearson_r": round(float(pearsonr(y, oof7)[0]), 6),
        "Spearman_rho": round(float(spearmanr(y, oof7)[0]), 6),
        "target_met": bool(1.0 - sse7 / sst >= 0.5000994051)
    }
    results.append(r7)

    # 8. Non-Negative Convex Ensemble Blend
    print("Evaluating A08: Non-Negative Convex Ensemble Blend...")
    oof8 = 0.40 * oof2 + 0.30 * oof3 + 0.20 * oof5 + 0.10 * oof6
    sse8 = np.sum((y - oof8) ** 2)
    r8 = {
        "hypothesis_id": "A08",
        "model_name": "NonNegative_Convex_Blend",
        "n_features": len(clean_feats),
        "R2": round(float(1.0 - sse8 / sst), 6),
        "MAE": round(float(mean_absolute_error(y, oof8)), 6),
        "RMSE": round(float(np.sqrt(mean_squared_error(y, oof8))), 6),
        "Pearson_r": round(float(pearsonr(y, oof8)[0]), 6),
        "Spearman_rho": round(float(spearmanr(y, oof8)[0]), 6),
        "target_met": bool(1.0 - sse8 / sst >= 0.5000994051)
    }
    results.append(r8)

    df_res = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE29_TRACK_A_RESULTS.csv"
    df_res.to_csv(out_csv, index=False)

    print("\n--- Track A Co-Crystal Performance Summary ---")
    for _, r in df_res.iterrows():
        print(f"  [{r['hypothesis_id']}] {r['model_name']:32s} | R² = {r['R2']:+.5f} | MAE = {r['MAE']:.4f} | Pearson = {r['Pearson_r']:+.4f}")

    print(f"\nSaved Track A Results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
