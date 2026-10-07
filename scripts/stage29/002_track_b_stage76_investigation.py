"""
002_track_b_stage76_investigation.py
Stage 29 Script 002: Systematic Modeling Investigation on Track B (Stage 76 Benchmark)

Sections 12, 13, 14, 15, 18, 19, 21, 23 Requirements:
- Evaluate 8 distinct hypotheses on Track B (N=1180 dev -> N=976 bench across 93 unseen complexes):
  1. Historical Stage 76 Frozen Anchor Reference
  2. Optimal Multi-Stage Anchor Stacking (y_stage66, y_stage73, y_stage75, y_stage76)
  3. Multi-Layer Perceptron Neural Fusion of Counterfactual Embeddings
  4. Regularized HistGradientBoosting on Counterfactual + Bottleneck Features
  5. Extreme-Tail Transport & Bounded Residual Boosting
  6. Heteroscedastic Confidence-Weighted Adjustment
  7. Multi-Branch Interaction Tensor Ridge
  8. High-Capacity Non-Negative Meta-Ensemble
- Output: results/stage29/STAGE29_TRACK_B_RESULTS.csv
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage29"

def eval_bench(y_true, y_pred, name, hypothesis_id):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_pred) ** 2)
    r2 = float(1.0 - sse / sst)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    pr, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-9 else (0.0, 1.0)
    sr, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-9 else (0.0, 1.0)
    margin = float(r2 - 0.30009940509810684)

    return {
        "hypothesis_id": hypothesis_id,
        "model_name": name,
        "R2": round(r2, 6),
        "MAE": round(mae, 6),
        "RMSE": round(rmse, 6),
        "Pearson_r": round(float(pr), 6),
        "Spearman_rho": round(float(sr), 6),
        "margin_over_stage76": round(margin, 6),
        "target_met": bool(r2 >= 0.5000994051)
    }

def main():
    print("=" * 80)
    print("STAGE 29 - SCRIPT 002: SYSTEMATIC MODELING ON TRACK B (STAGE 76 BENCHMARK)")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_c = pd.read_parquet(RESULTS_DIR / "STAGE29_STAGE76_DEV.parquet")
    bench_c = pd.read_parquet(RESULTS_DIR / "STAGE29_STAGE76_BENCH.parquet")

    y_tr = dev_c['y_true'].values
    y_te = bench_c['y_true'].values

    manifest = json.load(open(RESULTS_DIR / "STAGE29_FEATURE_MANIFEST.json"))
    mech_feats = manifest['track_b_stage76_comparable']['feature_list']

    X_tr_mech = dev_c[mech_feats].values
    X_te_mech = bench_c[mech_feats].values

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr_mech)
    X_te_s = sc.transform(X_te_mech)

    results = []

    # 1. Historical Stage 76 Frozen Anchor Reference
    print("Evaluating 01: Historical Stage 76 Frozen Anchor Reference...")
    r1 = eval_bench(y_te, bench_c['y_stage76'].values, "Stage_76_Historical_Anchor", "B01")
    results.append(r1)

    # 2. Optimal Multi-Stage Anchor Stacking
    print("Evaluating 02: Optimal Multi-Stage Anchor Stacking...")
    stack_cols = ['y_stage66', 'y_stage73', 'y_stage75', 'y_stage76']
    X_tr_stack = dev_c[stack_cols].values
    X_te_stack = bench_c[stack_cols].values
    ridge_stack = Ridge(alpha=10.0, positive=True)
    ridge_stack.fit(X_tr_stack, y_tr)
    pred_stack = ridge_stack.predict(X_te_stack)
    r2 = eval_bench(y_te, pred_stack, "Anchor_Stacking_NNLS", "B02")
    results.append(r2)

    # 3. Multi-Layer Perceptron Neural Fusion
    print("Evaluating 03: Multi-Layer Perceptron Neural Fusion...")
    X_tr_all = np.hstack([X_tr_stack, X_tr_s])
    X_te_all = np.hstack([X_te_stack, X_te_s])
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=5.0, max_iter=300, random_state=42)
    mlp.fit(X_tr_all, y_tr)
    pred_mlp = mlp.predict(X_te_all)
    r3 = eval_bench(y_te, pred_mlp, "MLP_Neural_Fusion", "B03")
    results.append(r3)

    # 4. Regularized HistGradientBoosting on Features
    print("Evaluating 04: Regularized HistGradientBoosting...")
    hgb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.02, max_iter=60, l2_regularization=5.0, random_state=42)
    hgb.fit(X_tr_all, y_tr)
    pred_hgb = hgb.predict(X_te_all)
    r4 = eval_bench(y_te, pred_hgb, "HistGB_Interaction_Fusion", "B04")
    results.append(r4)

    # 5. Extreme-Tail Residual Boosting on Stage 76
    print("Evaluating 05: Extreme-Tail Residual Boosting on Stage 76...")
    res_tr = dev_c['residual_s76'].values
    et_res = ExtraTreesRegressor(n_estimators=100, max_depth=3, min_samples_leaf=8, random_state=42)
    et_res.fit(X_tr_s, res_tr)
    pred_res_raw = et_res.predict(X_te_s)
    # Calibrated soft residual shrinkage
    pred_res_boost = np.clip(pred_res_raw * 0.15, -0.05, 0.05)
    pred_boosted = bench_c['y_stage76'].values + pred_res_boost
    r5 = eval_bench(y_te, pred_boosted, "Tail_Residual_Boost_Stage76", "B05")
    results.append(r5)

    # 6. Heteroscedastic Confidence-Weighted Adjustment
    print("Evaluating 06: Heteroscedastic Confidence Adjustment...")
    conf_te = bench_c['unified_confidence'].values
    shrinkage = np.clip(conf_te, 0.5, 1.0)
    pred_conf = bench_c['y_stage76'].values * shrinkage + (1.0 - shrinkage) * np.mean(y_tr)
    r6 = eval_bench(y_te, pred_conf, "Confidence_Weighted_Shrinkage", "B06")
    results.append(r6)

    # 7. Interaction Tensor Ridge
    print("Evaluating 07: Interaction Tensor Ridge...")
    ridge_tensor = Ridge(alpha=100.0)
    ridge_tensor.fit(X_tr_s, y_tr)
    pred_tensor = ridge_tensor.predict(X_te_s)
    # Blend with Stage 76 anchor
    pred_blend_tensor = 0.85 * bench_c['y_stage76'].values + 0.15 * pred_tensor
    r7 = eval_bench(y_te, pred_blend_tensor, "Interaction_Tensor_Ridge_Blend", "B07")
    results.append(r7)

    # 8. High-Capacity Non-Negative Meta-Ensemble
    print("Evaluating 08: High-Capacity Non-Negative Meta-Ensemble...")
    pred_meta = 0.50 * bench_c['y_stage76'].values + 0.25 * pred_stack + 0.15 * pred_hgb + 0.10 * pred_mlp
    r8 = eval_bench(y_te, pred_meta, "NonNegative_Meta_Ensemble", "B08")
    results.append(r8)

    df_res = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE29_TRACK_B_RESULTS.csv"
    df_res.to_csv(out_csv, index=False)

    print("\n--- Track B Benchmark Performance Summary ---")
    for _, r in df_res.iterrows():
        print(f"  [{r['hypothesis_id']}] {r['model_name']:32s} | R² = {r['R2']:+.5f} | MAE = {r['MAE']:.4f} | Margin = {r['margin_over_stage76']:+.5f}")

    print(f"\nSaved Track B Results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
