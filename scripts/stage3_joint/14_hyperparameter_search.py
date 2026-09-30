"""
14_hyperparameter_search.py — Stage 3 Joint Fusion
Bayesian hyperparameter search using Optuna.
Objective: grouped validation R² (never benchmark R²).
Benchmark evaluated only once for the winning configuration.

Outputs:
  results/stage3/hparam_search/optuna_study.pkl
  results/stage3/hparam_search/best_params.json
  results/stage3/hparam_search/hparam_trials.csv
  results/stage3/hparam_search/best_bench_predictions.npy
"""

import os, sys, json, warnings, time
import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, HuberRegressor, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, "scripts/stage3_joint")
from model_library import compute_metrics

SEED = 42
np.random.seed(SEED)

OUT_DIR    = "results/stage3"
HPARAM_DIR = f"{OUT_DIR}/hparam_search"
OOF_DIR    = f"{OUT_DIR}/oof"
os.makedirs(HPARAM_DIR, exist_ok=True)

TARGET = "normalized_ddg_median"
N_TRIALS = 60      # Bayesian trials per model family
N_FOLDS  = 5


def load_data():
    train  = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    bench  = pd.read_parquet(f"{OUT_DIR}/benchmark_manifest.parquet")
    splits = pd.read_parquet(f"{OUT_DIR}/split_folds.parquet")
    with open(f"{OUT_DIR}/feature_registry.json") as f:
        registry = json.load(f)
    return train, bench, splits, registry


def get_features(train, bench, registry):
    """Get all unified features present in training data, no leakage."""
    leak = {TARGET,"normalized_ddg_mean","normalized_ddg_std","normalized_ddg_mad",
            "normalized_ddg_range","experimental_dg_kcal_mol","is_benchmark"}
    cols = [c for c in registry["unified_all_features"] if c in train.columns and c not in leak]
    return cols


def oof_r2(train_df, splits_df, feat_cols, model_fn, n_folds=5):
    """Fast OOF R² computation for Optuna objective."""
    y_all = train_df[TARGET].values
    X_all = train_df[feat_cols].values
    weights = train_df["sample_weight"].values if "sample_weight" in train_df.columns else np.ones(len(train_df))

    oof = np.full(len(train_df), np.nan)

    for fold in range(n_folds):
        tr_ids = set(splits_df[(splits_df.fold==fold)&(splits_df.split=="train")]["mutation_id"])
        va_ids = set(splits_df[(splits_df.fold==fold)&(splits_df.split=="val")]["mutation_id"])
        tr_m   = train_df["mutation_id"].isin(tr_ids).values
        va_m   = train_df["mutation_id"].isin(va_ids).values

        imp    = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(imp.fit_transform(X_all[tr_m]))
        X_va   = scaler.transform(imp.transform(X_all[va_m]))
        y_tr, w_tr = y_all[tr_m], weights[tr_m]

        model = model_fn()
        try:
            model.fit(X_tr, y_tr, sample_weight=w_tr)
        except TypeError:
            model.fit(X_tr, y_tr)

        oof[va_m] = model.predict(X_va)

    valid = ~np.isnan(oof)
    sse = np.sum((y_all[valid] - oof[valid])**2)
    sst = np.sum((y_all[valid] - y_all[valid].mean())**2)
    return 1.0 - sse/sst if sst > 0 else -np.inf


def main():
    print("=== [STAGE 3 - 14] Hyperparameter Search (Optuna) ===\n")
    t0 = time.time()

    train_df, bench_df, splits_df, registry = load_data()
    feat_cols = get_features(train_df, bench_df, registry)
    y_bench   = bench_df[TARGET].values
    print(f"  Training set: {len(train_df)}, Features: {len(feat_cols)}")

    X_all_np  = train_df[feat_cols].values
    X_bench_np= bench_df[feat_cols].values
    y_all_np  = train_df[TARGET].values
    weights_np= train_df["sample_weight"].values if "sample_weight" in train_df.columns else np.ones(len(train_df))

    all_trials = []
    best_overall = {"R2": -np.inf, "model_family": None, "params": {}}

    # ── XGBoost Optuna study ──
    print("\n  [XGBoost] Searching 60 trials...")
    def xgb_objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 300, 2000),
            "max_depth":       trial.suggest_int("max_depth", 3, 9),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight":trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": SEED, "n_jobs": -1, "verbosity": 0,
        }
        return oof_r2(train_df, splits_df, feat_cols,
                      lambda: xgb.XGBRegressor(**params))

    xgb_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
    xgb_study.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=False)
    best_xgb_R2 = xgb_study.best_value
    best_xgb_p  = xgb_study.best_params
    print(f"  XGBoost best OOF R²: {best_xgb_R2:.4f}  params: {best_xgb_p}")
    all_trials.append({"family": "xgb", "oof_R2": best_xgb_R2, **best_xgb_p})

    if best_xgb_R2 > best_overall["R2"]:
        best_overall = {"R2": best_xgb_R2, "model_family": "xgb", "params": best_xgb_p}

    # ── LightGBM Optuna study ──
    print("\n  [LightGBM] Searching 60 trials...")
    def lgb_objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 300, 2000),
            "max_depth":       trial.suggest_int("max_depth", 3, 9),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_samples":trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": SEED, "n_jobs": -1, "verbose": -1,
        }
        return oof_r2(train_df, splits_df, feat_cols,
                      lambda: lgb.LGBMRegressor(**params))

    lgb_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
    lgb_study.optimize(lgb_objective, n_trials=N_TRIALS, show_progress_bar=False)
    best_lgb_R2 = lgb_study.best_value
    best_lgb_p  = lgb_study.best_params
    print(f"  LightGBM best OOF R²: {best_lgb_R2:.4f}  params: {best_lgb_p}")
    all_trials.append({"family": "lgb", "oof_R2": best_lgb_R2, **best_lgb_p})

    if best_lgb_R2 > best_overall["R2"]:
        best_overall = {"R2": best_lgb_R2, "model_family": "lgb", "params": best_lgb_p}

    # ── Random Forest Optuna study ──
    print("\n  [RandomForest] Searching 40 trials...")
    def rf_objective(trial):
        params = {
            "n_estimators":   trial.suggest_int("n_estimators", 200, 1000),
            "max_depth":      trial.suggest_int("max_depth", 4, 20),
            "max_features":   trial.suggest_float("max_features", 0.2, 1.0),
            "min_samples_leaf":trial.suggest_int("min_samples_leaf", 1, 10),
            "random_state": SEED, "n_jobs": -1,
        }
        return oof_r2(train_df, splits_df, feat_cols,
                      lambda: RandomForestRegressor(**params))

    rf_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
    rf_study.optimize(rf_objective, n_trials=40, show_progress_bar=False)
    best_rf_R2 = rf_study.best_value
    best_rf_p  = rf_study.best_params
    print(f"  RF best OOF R²: {best_rf_R2:.4f}  params: {best_rf_p}")
    all_trials.append({"family": "rf", "oof_R2": best_rf_R2, **best_rf_p})

    if best_rf_R2 > best_overall["R2"]:
        best_overall = {"R2": best_rf_R2, "model_family": "rf", "params": best_rf_p}

    # ── Best model: retrain on full 850, evaluate frozen benchmark ──
    print(f"\n  ── Best model family: {best_overall['model_family']}  OOF R²={best_overall['R2']:.4f} ──")
    print("  Retraining on full 850 training mutations...")

    fam   = best_overall["model_family"]
    params= best_overall["params"]

    # Preprocess
    imp    = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(imp.fit_transform(X_all_np))
    X_be_s = scaler.transform(imp.transform(X_bench_np))

    if fam == "xgb":
        best_model = xgb.XGBRegressor(**{**params, "random_state": SEED, "n_jobs": -1, "verbosity": 0})
    elif fam == "lgb":
        best_model = lgb.LGBMRegressor(**{**params, "random_state": SEED, "n_jobs": -1, "verbose": -1})
    else:
        best_model = RandomForestRegressor(**{**params, "random_state": SEED, "n_jobs": -1})

    try:
        best_model.fit(X_tr_s, y_all_np, sample_weight=weights_np)
    except TypeError:
        best_model.fit(X_tr_s, y_all_np)

    bench_preds = best_model.predict(X_be_s)
    m_bench = compute_metrics(y_bench, bench_preds, prefix="")
    print(f"\n  ★ BEST MODEL BENCHMARK [{fam}]:")
    print(f"    R²={m_bench['R2']:.4f}  r={m_bench['r']:.4f}  "
          f"r²={m_bench['r2']:.4f}  MAE={m_bench['mae']:.4f}  RMSE={m_bench['rmse']:.4f}")

    # Also compare best xgb + lgb + rf together in an ensemble
    best_preds = {}
    best_oof_preds = {}
    for fam_name, study, fam_id in [
        ("xgb", xgb_study, "xgb"), ("lgb", lgb_study, "lgb"), ("rf", rf_study, "rf")
    ]:
        p = study.best_params.copy()
        if fam_id == "xgb":
            m = xgb.XGBRegressor(**{**p, "random_state": SEED, "n_jobs": -1, "verbosity": 0})
        elif fam_id == "lgb":
            m = lgb.LGBMRegressor(**{**p, "random_state": SEED, "n_jobs": -1, "verbose": -1})
        else:
            m = RandomForestRegressor(**{**p, "random_state": SEED, "n_jobs": -1})
        try:
            m.fit(X_tr_s, y_all_np, sample_weight=weights_np)
        except TypeError:
            m.fit(X_tr_s, y_all_np)
        best_preds[fam_id] = m.predict(X_be_s)

    # Ensemble of 3 best-tuned models
    tuned_ens = np.mean(list(best_preds.values()), axis=0)
    m_ens = compute_metrics(y_bench, tuned_ens, prefix="")
    print(f"\n  ★ TUNED ENSEMBLE (xgb+lgb+rf):")
    print(f"    R²={m_ens['R2']:.4f}  r={m_ens['r']:.4f}  "
          f"r²={m_ens['r2']:.4f}  MAE={m_ens['mae']:.4f}  RMSE={m_ens['rmse']:.4f}")

    # Save
    np.save(f"{HPARAM_DIR}/best_bench_predictions.npy", bench_preds)
    np.save(f"{HPARAM_DIR}/tuned_ensemble_bench_predictions.npy", tuned_ens)

    best_overall["bench_R2"]   = float(m_bench["R2"])
    best_overall["bench_r"]    = float(m_bench["r"])
    best_overall["bench_mae"]  = float(m_bench["mae"])
    best_overall["bench_rmse"] = float(m_bench["rmse"])
    best_overall["tuned_ensemble_R2"]  = float(m_ens["R2"])
    best_overall["tuned_ensemble_r"]   = float(m_ens["r"])
    best_overall["tuned_ensemble_mae"] = float(m_ens["mae"])

    with open(f"{HPARAM_DIR}/best_params.json", "w") as f:
        json.dump(best_overall, f, indent=2, default=float)

    pd.DataFrame(all_trials).to_csv(f"{HPARAM_DIR}/hparam_trials.csv", index=False)

    elapsed = time.time() - t0
    print(f"\n=== [14] Hyperparameter Search complete ({elapsed/60:.1f} min) ===\n")


if __name__ == "__main__":
    main()
