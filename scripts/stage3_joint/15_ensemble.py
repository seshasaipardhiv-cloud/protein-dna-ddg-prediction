"""
15_ensemble.py — Stage 3 Joint Fusion
Builds the stacking ensemble from OOF predictions.
Meta-learner trained only on OOF predictions — never on benchmark.

Model families:
  A: XGBoost (P4_full_xgb)
  B: LightGBM (P4_full_lgb)
  C: Random Forest (P4_full_rf)
  D: Ridge (P4_full_ridge)
  E: Gated MLP (P5_gated_mlp)
  F: Deep MLP (P5_deep_mlp)
  G: XGBoost uncertainty-weighted (P6_xgb_uw)
  H: LightGBM uncertainty-weighted (P6_lgb_uw)

Ensemble types:
  - Simple average
  - Weighted average (OOF-optimized)
  - Ridge meta-learner
  - ElasticNet meta-learner

Outputs:
  results/stage3/ensemble/ensemble_oof_predictions.parquet
  results/stage3/ensemble/ensemble_weights.json
  results/stage3/ensemble/ensemble_bench_predictions.parquet
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts/stage3_joint")
from model_library import compute_metrics

OUT_DIR = "results/stage3"
ENS_DIR = f"{OUT_DIR}/ensemble"
OOF_DIR = f"{OUT_DIR}/oof"
PRED_DIR= f"{OUT_DIR}/predictions"
os.makedirs(ENS_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

TARGET = "normalized_ddg_median"

MEMBER_MODELS = [
    "xgb", "lgb", "rf", "ridge", "mlp", "mlp2", "xgb_uw", "lgb_uw",
]
# Full model name mapping for display
MODEL_DISPLAY = {
    "xgb": "P4_full_xgb", "lgb": "P4_full_lgb", "rf": "P4_full_rf",
    "ridge": "P4_full_ridge", "mlp": "P5_gated_mlp", "mlp2": "P5_deep_mlp",
    "xgb_uw": "P6_xgb_uw", "lgb_uw": "P6_lgb_uw",
}


def load_oof_stack():
    """Load pre-built OOF stack matrix or build from individual OOF files."""
    stack_path = f"{OOF_DIR}/oof_stack_matrix.parquet"
    if os.path.exists(stack_path):
        return pd.read_parquet(stack_path)

    # Build from individual files
    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    stack = train[["mutation_id", TARGET]].copy()
    for name in MEMBER_MODELS:
        fpath = f"{OOF_DIR}/{name}_oof.parquet"
        if os.path.exists(fpath):
            df = pd.read_parquet(fpath)[["mutation_id","y_pred_oof"]].rename(
                columns={"y_pred_oof": name})
            stack = stack.merge(df, on="mutation_id", how="left")
    return stack


def load_bench_predictions():
    """Load benchmark predictions from phase_results or individual prediction files."""
    results = pd.read_csv(f"{OUT_DIR}/phase_results.csv")
    # Identify benchmark rows (n == 976)
    bench_rows = results[results["n"] == 976] if "n" in results.columns else pd.DataFrame()
    return bench_rows, results


def r2_from_weights(w, X_oof, y_oof):
    """Negative R² for minimization."""
    pred = X_oof @ w
    sse = np.sum((y_oof - pred)**2)
    sst = np.sum((y_oof - y_oof.mean())**2)
    return -(1.0 - sse/sst)


def optimize_weights(X_oof, y_oof, n_restarts=20):
    """Optimize ensemble weights to maximize OOF R²."""
    n_models = X_oof.shape[1]
    best_w, best_r2 = np.ones(n_models)/n_models, -np.inf

    for _ in range(n_restarts):
        w0 = np.random.dirichlet(np.ones(n_models))
        result = minimize(
            r2_from_weights, w0, args=(X_oof, y_oof),
            method="SLSQP",
            bounds=[(0.0, 1.0)]*n_models,
            constraints=[{"type":"eq","fun": lambda w: np.sum(w)-1.0}],
            options={"maxiter":500}
        )
        if result.success and -result.fun > best_r2:
            best_r2 = -result.fun
            best_w = result.x

    return best_w, best_r2


def main():
    print("=== [STAGE 3 - 15] Ensemble Builder ===\n")

    # Load OOF stack
    oof_stack = load_oof_stack()
    print(f"  OOF stack loaded: {oof_stack.shape}")
    available_models = [m for m in MEMBER_MODELS if m in oof_stack.columns]
    print(f"  Available member models: {available_models}")

    if len(available_models) < 2:
        print("  ⚠ Fewer than 2 member models available. Skipping ensemble.")
        return

    y_oof = oof_stack[TARGET].values
    X_oof = oof_stack[available_models].values

    # Handle NaNs in OOF matrix
    valid_mask = ~np.any(np.isnan(X_oof), axis=1) & ~np.isnan(y_oof)
    X_oof_v = X_oof[valid_mask]
    y_oof_v = y_oof[valid_mask]
    print(f"  Valid OOF rows: {valid_mask.sum()} / {len(y_oof)}")

    ensemble_results = []

    # ── Ensemble 1: Simple average ──
    oof_avg = np.nanmean(X_oof, axis=1)
    m_avg = compute_metrics(y_oof_v, np.nanmean(X_oof_v, axis=1), prefix="")
    print(f"\n  Simple Average OOF: R²={m_avg['R2']:.4f}  r={m_avg['r']:.4f}  MAE={m_avg['mae']:.4f}")
    ensemble_results.append({"ensemble": "simple_avg", **m_avg})

    # ── Ensemble 2: Optimized weighted average ──
    opt_weights, opt_R2 = optimize_weights(X_oof_v, y_oof_v)
    oof_opt = X_oof_v @ opt_weights
    m_opt = compute_metrics(y_oof_v, oof_opt, prefix="")
    print(f"  Optimized Weighted OOF: R²={m_opt['R2']:.4f}  r={m_opt['r']:.4f}  MAE={m_opt['mae']:.4f}")
    print(f"    Weights: {dict(zip(available_models, [f'{w:.3f}' for w in opt_weights]))}")
    ensemble_results.append({"ensemble": "opt_weighted", **m_opt})

    # ── Ensemble 3: Ridge meta-learner ──
    ridge_meta = Ridge(alpha=1.0)
    ridge_meta.fit(X_oof_v, y_oof_v)
    oof_ridge = ridge_meta.predict(X_oof_v)
    m_ridge = compute_metrics(y_oof_v, oof_ridge, prefix="")
    print(f"  Ridge Meta OOF (in-sample): R²={m_ridge['R2']:.4f}  r={m_ridge['r']:.4f}  MAE={m_ridge['mae']:.4f}")
    ensemble_results.append({"ensemble": "ridge_meta", **m_ridge})

    # ── Ensemble 4: ElasticNet meta-learner ──
    en_meta = ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=2000)
    en_meta.fit(X_oof_v, y_oof_v)
    oof_en = en_meta.predict(X_oof_v)
    m_en = compute_metrics(y_oof_v, oof_en, prefix="")
    print(f"  ElasticNet Meta OOF (in-sample): R²={m_en['R2']:.4f}  r={m_en['r']:.4f}  MAE={m_en['mae']:.4f}")
    ensemble_results.append({"ensemble": "elasticnet_meta", **m_en})

    # Save OOF ensemble predictions
    oof_out = oof_stack[["mutation_id", TARGET]].copy()
    oof_out["oof_simple_avg"]    = np.nanmean(X_oof, axis=1)
    oof_out["oof_opt_weighted"]  = X_oof @ opt_weights
    oof_out.to_parquet(f"{ENS_DIR}/ensemble_oof_predictions.parquet", index=False)

    # Save weights
    weights_out = {
        "available_models": available_models,
        "simple_avg": {m: 1.0/len(available_models) for m in available_models},
        "optimized": {m: float(w) for m, w in zip(available_models, opt_weights)},
        "ridge_coef": dict(zip(available_models, ridge_meta.coef_.tolist())),
        "ridge_intercept": float(ridge_meta.intercept_),
        "elasticnet_coef": dict(zip(available_models, en_meta.coef_.tolist())),
        "elasticnet_intercept": float(en_meta.intercept_),
        "oof_R2_simple": float(m_avg["R2"]),
        "oof_R2_opt":    float(m_opt["R2"]),
        "oof_R2_ridge":  float(m_ridge["R2"]),
        "oof_R2_en":     float(m_en["R2"]),
    }
    with open(f"{ENS_DIR}/ensemble_weights.json", "w") as f:
        json.dump(weights_out, f, indent=2)

    # Save results
    pd.DataFrame(ensemble_results).to_csv(f"{ENS_DIR}/ensemble_oof_results.csv", index=False)

    print(f"\n  Saved ensemble outputs to {ENS_DIR}/")
    print("=== [15] Ensemble Builder complete ===\n")


if __name__ == "__main__":
    main()
