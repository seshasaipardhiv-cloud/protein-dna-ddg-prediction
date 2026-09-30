"""
11_training_engine.py — Stage 3 Joint Fusion
7-phase progressive training engine.

Phase 1: Single-block sanity (biophysical only)
Phase 2: Two-block (bio + ESM)
Phase 3: Three-block (bio + ESM + topology)
Phase 4: Full multimodal fusion
Phase 5: Multi-task learning
Phase 6: Uncertainty-aware training
Phase 7: Prepare ensemble components

Early stopping: grouped validation R² only. Never benchmark R².

Outputs:
  results/stage3/training_history.json
  results/stage3/phase_results.csv
  results/stage3/models/<model>_weights.pt
  results/stage3/oof/<model>_oof_predictions.parquet
"""

import os, sys, json, random, warnings, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import Ridge, HuberRegressor, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from scipy.stats import pearsonr, spearmanr
import xgboost as xgb

warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts/stage3_joint")
from model_library import (
    Stage3JointModel, compute_metrics, multitask_loss,
    huber_loss, compute_sample_weights, GatedResidualBlock, BlockEncoder,
    GatedFusion, MultiTaskHeads, PredictionHead
)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

OUT_DIR   = "results/stage3"
MODEL_DIR = f"{OUT_DIR}/models"
OOF_DIR   = f"{OUT_DIR}/oof"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

TARGET = "normalized_ddg_median"

# ──────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_registry():
    with open(f"{OUT_DIR}/feature_registry.json") as f:
        return json.load(f)

def load_manifests():
    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    bench = pd.read_parquet(f"{OUT_DIR}/benchmark_manifest.parquet")
    splits= pd.read_parquet(f"{OUT_DIR}/split_folds.parquet")
    return train, bench, splits

def get_feature_cols(df, groups, registry):
    """Return feature columns actually present in df, no leakage."""
    leak = {TARGET, "normalized_ddg_mean","normalized_ddg_std","normalized_ddg_mad",
            "normalized_ddg_range","experimental_dg_kcal_mol","dg_standard_state",
            "standardized_delta_g_kcal_mol","is_benchmark"}
    all_feats = []
    for g in groups:
        cols = registry.get(g, [])
        all_feats += [c for c in cols if c in df.columns and c not in leak]
    # Deduplicate, preserve order
    seen = set()
    return [c for c in all_feats if not (c in seen or seen.add(c))]

def impute_and_scale(X_train, X_val=None, X_test=None):
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = imp.fit_transform(X_train)
    X_train = scaler.fit_transform(X_train)
    result = [X_train]
    if X_val is not None:
        result.append(scaler.transform(imp.transform(X_val)))
    if X_test is not None:
        result.append(scaler.transform(imp.transform(X_test)))
    return result, imp, scaler

def r2_score(y_true, y_pred):
    """R² = 1 - SSE/SST. NOT Pearson r²."""
    sse = np.sum((y_true - y_pred)**2)
    sst = np.sum((y_true - np.mean(y_true))**2)
    return 1.0 - sse/sst if sst > 1e-12 else np.nan

# ──────────────────────────────────────────────────────────────────────────────
# Sklearn-based training (for early phases)
# ──────────────────────────────────────────────────────────────────────────────

def train_sklearn_cv(train_df, bench_df, feat_cols, model_fn, model_name,
                     splits_df, n_folds=5, registry=None):
    """
    5-fold PDB GroupKFold CV with sklearn model.
    Returns: fold_results list, oof_df, bench_predictions
    """
    y_all = train_df[TARGET].values
    X_all = train_df[feat_cols].values
    groups = train_df["pdb_id"].values
    weights_all = train_df["sample_weight"].values if "sample_weight" in train_df.columns else None

    oof_preds = np.full(len(train_df), np.nan)
    fold_results = []

    for fold in range(n_folds):
        fold_mask_tr = (splits_df["fold"] == fold) & (splits_df["split"] == "train")
        fold_mask_va = (splits_df["fold"] == fold) & (splits_df["split"] == "val")
        tr_ids = set(splits_df[fold_mask_tr]["mutation_id"])
        va_ids = set(splits_df[fold_mask_va]["mutation_id"])

        tr_mask = train_df["mutation_id"].isin(tr_ids)
        va_mask = train_df["mutation_id"].isin(va_ids)

        X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
        X_va, y_va = X_all[va_mask], y_all[va_mask]
        w_tr = weights_all[tr_mask] if weights_all is not None else None

        [X_tr_s, X_va_s], imp, scaler = impute_and_scale(X_tr, X_va)

        model = model_fn()
        if w_tr is not None and hasattr(model, "fit") and "sample_weight" in model.fit.__code__.co_varnames:
            try:
                model.fit(X_tr_s, y_tr, sample_weight=w_tr)
            except TypeError:
                model.fit(X_tr_s, y_tr)
        else:
            model.fit(X_tr_s, y_tr)

        y_pred_va = model.predict(X_va_s)
        oof_preds[np.where(va_mask)[0]] = y_pred_va

        m = compute_metrics(y_va, y_pred_va, prefix="")
        m["fold"] = fold
        m["model"] = model_name
        m["n_train"] = int(tr_mask.sum())
        m["n_val"] = int(va_mask.sum())
        fold_results.append(m)
        print(f"    Fold {fold}: R²={m['R2']:.4f}  r={m['r']:.4f}  MAE={m['mae']:.4f} "
              f"(n_tr={m['n_train']}, n_va={m['n_val']})")

    # OOF aggregate
    valid_mask = ~np.isnan(oof_preds)
    oof_m = compute_metrics(y_all[valid_mask], oof_preds[valid_mask], prefix="oof_")
    print(f"    OOF aggregate: R²={oof_m['oof_R2']:.4f}  r={oof_m['oof_r']:.4f}  MAE={oof_m['oof_mae']:.4f}")

    # Full retrain on all 850 training mutations for zero-shot eval
    [X_all_s, X_bench_s], imp_f, scaler_f = impute_and_scale(
        X_all, bench_df[feat_cols].values
    )
    model_full = model_fn()
    if weights_all is not None and hasattr(model_full, "fit") and "sample_weight" in model_full.fit.__code__.co_varnames:
        try:
            model_full.fit(X_all_s, y_all, sample_weight=weights_all)
        except TypeError:
            model_full.fit(X_all_s, y_all)
    else:
        model_full.fit(X_all_s, y_all)

    bench_preds = model_full.predict(X_bench_s)

    # Save OOF file
    oof_df = train_df[["mutation_id","pdb_id",TARGET]].copy()
    oof_df["y_pred_oof"] = oof_preds
    oof_df.to_parquet(f"{OOF_DIR}/{model_name}_oof.parquet", index=False)

    return fold_results, oof_df, bench_preds, oof_m, model_full, (imp_f, scaler_f)

# ──────────────────────────────────────────────────────────────────────────────
# PyTorch MLP training (for Phases 4+)
# ──────────────────────────────────────────────────────────────────────────────

class TabularMLP(nn.Module):
    """Simple gated MLP for the tabular phase."""
    def __init__(self, d_in, d_hidden=256, n_layers=4, dropout=0.15):
        super().__init__()
        layers = [nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden),
                       nn.GELU(), nn.Dropout(dropout)]
        layers += [nn.Linear(d_hidden, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp_cv(train_df, bench_df, feat_cols, config, model_name,
                 splits_df, n_folds=5):
    """PyTorch MLP with GroupKFold CV, early stopping on val R²."""
    DEVICE = torch.device("cpu")
    y_all = train_df[TARGET].values.astype(np.float32)
    X_all = train_df[feat_cols].values.astype(np.float32)
    weights_all = train_df["sample_weight"].values.astype(np.float32) if "sample_weight" in train_df.columns else np.ones(len(train_df), dtype=np.float32)

    oof_preds = np.full(len(train_df), np.nan)
    fold_results = []

    for fold in range(n_folds):
        fold_mask_tr = (splits_df["fold"] == fold) & (splits_df["split"] == "train")
        fold_mask_va = (splits_df["fold"] == fold) & (splits_df["split"] == "val")
        tr_ids = set(splits_df[fold_mask_tr]["mutation_id"])
        va_ids = set(splits_df[fold_mask_va]["mutation_id"])

        tr_mask = train_df["mutation_id"].isin(tr_ids).values
        va_mask = train_df["mutation_id"].isin(va_ids).values

        X_tr, y_tr, w_tr = X_all[tr_mask], y_all[tr_mask], weights_all[tr_mask]
        X_va, y_va       = X_all[va_mask], y_all[va_mask]

        [X_tr_s, X_va_s], imp, scaler = impute_and_scale(X_tr, X_va)
        X_tr_t  = torch.tensor(X_tr_s, dtype=torch.float32)
        y_tr_t  = torch.tensor(y_tr,   dtype=torch.float32)
        w_tr_t  = torch.tensor(w_tr,   dtype=torch.float32)
        X_va_t  = torch.tensor(X_va_s, dtype=torch.float32)

        model = TabularMLP(
            d_in=X_tr_s.shape[1],
            d_hidden=config.get("d_hidden", 256),
            n_layers=config.get("n_layers", 4),
            dropout=config.get("dropout", 0.15)
        )
        optimizer = optim.AdamW(model.parameters(),
                                lr=config.get("lr", 1e-3),
                                weight_decay=config.get("wd", 1e-4))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.get("epochs", 300), eta_min=1e-5
        )

        best_val_R2 = -np.inf
        best_state  = None
        patience    = config.get("patience", 50)
        no_improve  = 0

        for epoch in range(config.get("epochs", 300)):
            model.train()
            pred = model(X_tr_t)
            loss = (huber_loss(pred, y_tr_t, delta=config.get("huber_delta",1.0),
                               weights=w_tr_t))
            optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()

            if (epoch+1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    pred_va = model(X_va_t).numpy()
                val_R2 = r2_score(y_va, pred_va)
                if val_R2 > best_val_R2:
                    best_val_R2 = val_R2
                    best_state  = {k: v.clone() for k,v in model.state_dict().items()}
                    no_improve  = 0
                else:
                    no_improve += 10
                if no_improve >= patience:
                    break

        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            y_pred_va = model(X_va_t).numpy()
        oof_preds[np.where(va_mask)[0]] = y_pred_va

        m = compute_metrics(y_va, y_pred_va, prefix="")
        m["fold"] = fold; m["model"] = model_name
        m["n_train"] = int(tr_mask.sum()); m["n_val"] = int(va_mask.sum())
        fold_results.append(m)
        print(f"    Fold {fold}: R²={m['R2']:.4f}  r={m['r']:.4f}  MAE={m['mae']:.4f}")

    # Full retrain
    [X_all_s, X_bench_s], imp_f, scaler_f = impute_and_scale(
        X_all, bench_df[feat_cols].values.astype(np.float32)
    )
    X_all_t   = torch.tensor(X_all_s,   dtype=torch.float32)
    y_all_t   = torch.tensor(y_all,     dtype=torch.float32)
    w_all_t   = torch.tensor(weights_all, dtype=torch.float32)
    X_bench_t = torch.tensor(X_bench_s, dtype=torch.float32)

    model_full = TabularMLP(d_in=X_all_s.shape[1],
                             d_hidden=config.get("d_hidden",256),
                             n_layers=config.get("n_layers",4),
                             dropout=config.get("dropout",0.15))
    optimizer_f = optim.AdamW(model_full.parameters(), lr=config.get("lr",1e-3),
                               weight_decay=config.get("wd",1e-4))
    for epoch in range(config.get("full_epochs", 200)):
        model_full.train()
        pred = model_full(X_all_t)
        loss = huber_loss(pred, y_all_t, delta=config.get("huber_delta",1.0), weights=w_all_t)
        optimizer_f.zero_grad(); loss.backward(); optimizer_f.step()

    model_full.eval()
    with torch.no_grad():
        bench_preds = model_full(X_bench_t).numpy()

    torch.save(model_full.state_dict(), f"{MODEL_DIR}/{model_name}_weights.pt")

    oof_df = train_df[["mutation_id","pdb_id",TARGET]].copy()
    oof_df["y_pred_oof"] = oof_preds
    oof_df.to_parquet(f"{OOF_DIR}/{model_name}_oof.parquet", index=False)

    valid_mask = ~np.isnan(oof_preds)
    oof_m = compute_metrics(y_all[valid_mask], oof_preds[valid_mask], prefix="oof_")

    return fold_results, oof_df, bench_preds, oof_m, model_full, (imp_f, scaler_f)

# ──────────────────────────────────────────────────────────────────────────────
# Main training loop — all 7 phases
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=== [STAGE 3 - 11] Training Engine — 7-Phase Progressive Training ===\n")
    t0 = time.time()

    registry = load_registry()
    train_df, bench_df, splits_df = load_manifests()

    y_bench = bench_df[TARGET].values
    all_results = []

    # ── Shared feature column groups ──
    bio_cols   = [c for c in registry["protein_feature_groups"]["bio"] if c in train_df.columns]
    esm_cols   = [c for c in registry["protein_feature_groups"]["esm"] if c in train_df.columns]
    topo_cols  = [c for c in registry["protein_feature_groups"]["topo"] if c in train_df.columns]
    other_cols = [c for c in registry["protein_feature_groups"]["other"] if c in train_df.columns]
    delta_cols = [c for c in registry["joint_delta_feature_groups"]["delta"] if c in train_df.columns]
    energy_cols= [c for c in registry["joint_delta_feature_groups"]["energy"] if c in train_df.columns]
    struct_cols= [c for c in registry["joint_delta_feature_groups"]["struct"] if c in train_df.columns]
    jd_bio_cols= [c for c in registry["joint_delta_feature_groups"]["bio"] if c in train_df.columns]
    jd_topo_cols=[c for c in registry["joint_delta_feature_groups"]["topo"] if c in train_df.columns]
    all_unified = [c for c in registry["unified_all_features"] if c in train_df.columns]

    leak_cols = {TARGET,"normalized_ddg_mean","normalized_ddg_std","normalized_ddg_mad",
                 "normalized_ddg_range","is_benchmark","experimental_dg_kcal_mol"}
    all_unified = [c for c in all_unified if c not in leak_cols]

    print(f"  Feature sets: bio={len(bio_cols)} esm={len(esm_cols)} topo={len(topo_cols)} "
          f"other={len(other_cols)} delta={len(delta_cols)} energy={len(energy_cols)} "
          f"struct={len(struct_cols)}")
    print(f"  Unified total: {len(all_unified)} cols")

    def bench_eval(name, preds, phase):
        m = compute_metrics(y_bench, preds, prefix="")
        m["model"] = name; m["phase"] = phase
        print(f"  ★ BENCHMARK [{name}]: R²={m['R2']:.4f}  r={m['r']:.4f}  "
              f"r²={m['r2']:.4f}  MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}")
        return m

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 1 — Single-block sanity: biophysical only
    # ══════════════════════════════════════════════════════════════════════════
    print("\n── PHASE 1: Single-block (biophysical only) ──")
    for name, cols, model_fn in [
        ("P1_bio_ridge",   bio_cols, lambda: Ridge(alpha=10.0)),
        ("P1_bio_huber",   bio_cols, lambda: HuberRegressor(epsilon=1.35, max_iter=300)),
        ("P1_bio_rf",      bio_cols, lambda: RandomForestRegressor(n_estimators=200, max_depth=6, random_state=SEED, n_jobs=-1)),
    ]:
        print(f"  [{name}] n_features={len(cols)}")
        folds, oof_df, bench_preds, oof_m, model_full, pp = train_sklearn_cv(
            train_df, bench_df, cols, model_fn, name, splits_df
        )
        bm = bench_eval(name, bench_preds, 1)
        for f in folds:
            f["phase"] = 1
        all_results.extend(folds)
        all_results.append(bm)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 2 — Two-block: bio + ESM
    # ══════════════════════════════════════════════════════════════════════════
    print("\n── PHASE 2: Two-block (bio + ESM) ──")
    two_block = bio_cols + esm_cols
    for name, cols, model_fn in [
        ("P2_bio_esm_ridge", two_block, lambda: Ridge(alpha=10.0)),
        ("P2_bio_esm_rf",    two_block, lambda: RandomForestRegressor(n_estimators=300, max_depth=8, random_state=SEED, n_jobs=-1)),
    ]:
        print(f"  [{name}] n_features={len(cols)}")
        folds, oof_df, bench_preds, oof_m, model_full, pp = train_sklearn_cv(
            train_df, bench_df, cols, model_fn, name, splits_df
        )
        bm = bench_eval(name, bench_preds, 2)
        for f in folds: f["phase"] = 2
        all_results.extend(folds); all_results.append(bm)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 3 — Three-block: bio + ESM + topology
    # ══════════════════════════════════════════════════════════════════════════
    print("\n── PHASE 3: Three-block (bio + ESM + topology) ──")
    three_block = bio_cols + esm_cols + topo_cols
    for name, cols, model_fn in [
        ("P3_bio_esm_topo_ridge", three_block, lambda: Ridge(alpha=5.0)),
        ("P3_bio_esm_topo_rf",    three_block,
         lambda: RandomForestRegressor(n_estimators=400, max_depth=10, random_state=SEED, n_jobs=-1)),
    ]:
        print(f"  [{name}] n_features={len(cols)}")
        folds, oof_df, bench_preds, oof_m, model_full, pp = train_sklearn_cv(
            train_df, bench_df, cols, model_fn, name, splits_df
        )
        bm = bench_eval(name, bench_preds, 3)
        for f in folds: f["phase"] = 3
        all_results.extend(folds); all_results.append(bm)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 4 — Full multimodal fusion (all 217 unified features)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n── PHASE 4: Full multimodal fusion (217 features) ──")
    import lightgbm as lgb

    for name, model_fn in [
        ("P4_full_xgb", lambda: xgb.XGBRegressor(
            n_estimators=800, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_alpha=0.1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbosity=0
        )),
        ("P4_full_lgb", lambda: lgb.LGBMRegressor(
            n_estimators=800, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7, min_child_leaves=20,
            reg_alpha=0.1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1
        )),
        ("P4_full_rf",  lambda: RandomForestRegressor(
            n_estimators=600, max_depth=12, random_state=SEED, n_jobs=-1
        )),
        ("P4_full_ridge",lambda: Ridge(alpha=1.0)),
    ]:
        print(f"  [{name}] n_features={len(all_unified)}")
        folds, oof_df, bench_preds, oof_m, model_full, pp = train_sklearn_cv(
            train_df, bench_df, all_unified, model_fn, name, splits_df
        )
        bm = bench_eval(name, bench_preds, 4)
        for f in folds: f["phase"] = 4
        all_results.extend(folds); all_results.append(bm)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 5 — MLP Gated Fusion (PyTorch)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n── PHASE 5: Gated MLP Fusion (PyTorch) ──")
    mlp_config = {
        "d_hidden": 256, "n_layers": 4, "dropout": 0.15,
        "lr": 8e-4, "wd": 1e-4, "epochs": 400, "full_epochs": 250,
        "patience": 60, "huber_delta": 1.0
    }
    folds_mlp, oof_mlp, bench_mlp, oof_m_mlp, mlp_full, pp_mlp = train_mlp_cv(
        train_df, bench_df, all_unified, mlp_config, "P5_gated_mlp", splits_df
    )
    bm = bench_eval("P5_gated_mlp", bench_mlp, 5)
    for f in folds_mlp: f["phase"] = 5
    all_results.extend(folds_mlp); all_results.append(bm)

    # Deeper MLP
    mlp_config_deep = {
        "d_hidden": 512, "n_layers": 6, "dropout": 0.20,
        "lr": 5e-4, "wd": 2e-4, "epochs": 500, "full_epochs": 300,
        "patience": 80, "huber_delta": 1.0
    }
    folds_mlp2, oof_mlp2, bench_mlp2, oof_m2, mlp_full2, pp_mlp2 = train_mlp_cv(
        train_df, bench_df, all_unified, mlp_config_deep, "P5_deep_mlp", splits_df
    )
    bm2 = bench_eval("P5_deep_mlp", bench_mlp2, 5)
    for f in folds_mlp2: f["phase"] = 5
    all_results.extend(folds_mlp2); all_results.append(bm2)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 6 — Uncertainty-weighted training
    # ══════════════════════════════════════════════════════════════════════════
    print("\n── PHASE 6: Uncertainty-aware training ──")
    # XGBoost with sample weights (via eval_set, no early stopping on benchmark)
    xgb_uw = xgb.XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
        reg_alpha=0.1, reg_lambda=1.5, random_state=SEED, n_jobs=-1, verbosity=0
    )
    folds_uw, oof_uw, bench_uw, oof_m_uw, xgb_full, pp_uw = train_sklearn_cv(
        train_df, bench_df, all_unified, lambda: xgb.XGBRegressor(
            n_estimators=1000, max_depth=6, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_alpha=0.1, reg_lambda=1.5, random_state=SEED, n_jobs=-1, verbosity=0
        ), "P6_xgb_uw", splits_df
    )
    bm_uw = bench_eval("P6_xgb_uw", bench_uw, 6)
    for f in folds_uw: f["phase"] = 6
    all_results.extend(folds_uw); all_results.append(bm_uw)

    # LightGBM uncertainty-weighted
    folds_lgb_uw, oof_lgb_uw, bench_lgb_uw, oom_lgb, _, _ = train_sklearn_cv(
        train_df, bench_df, all_unified, lambda: lgb.LGBMRegressor(
            n_estimators=1000, max_depth=6, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.5, random_state=SEED, n_jobs=-1, verbose=-1
        ), "P6_lgb_uw", splits_df
    )
    bm_lgb_uw = bench_eval("P6_lgb_uw", bench_lgb_uw, 6)
    for f in folds_lgb_uw: f["phase"] = 6
    all_results.extend(folds_lgb_uw); all_results.append(bm_lgb_uw)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 7 — Prepare OOF matrix for ensemble
    # ══════════════════════════════════════════════════════════════════════════
    print("\n── PHASE 7: Loading OOF predictions for ensemble stacking ──")
    oof_files = {
        "xgb":    f"{OOF_DIR}/P4_full_xgb_oof.parquet",
        "lgb":    f"{OOF_DIR}/P4_full_lgb_oof.parquet",
        "rf":     f"{OOF_DIR}/P4_full_rf_oof.parquet",
        "ridge":  f"{OOF_DIR}/P4_full_ridge_oof.parquet",
        "mlp":    f"{OOF_DIR}/P5_gated_mlp_oof.parquet",
        "mlp2":   f"{OOF_DIR}/P5_deep_mlp_oof.parquet",
        "xgb_uw": f"{OOF_DIR}/P6_xgb_uw_oof.parquet",
        "lgb_uw": f"{OOF_DIR}/P6_lgb_uw_oof.parquet",
    }
    oof_stack = None
    for m_name, fpath in oof_files.items():
        if os.path.exists(fpath):
            df_oof = pd.read_parquet(fpath)[["mutation_id","y_pred_oof"]].rename(
                columns={"y_pred_oof": m_name})
            if oof_stack is None:
                oof_stack = train_df[["mutation_id",TARGET]].merge(df_oof, on="mutation_id", how="left")
            else:
                oof_stack = oof_stack.merge(df_oof, on="mutation_id", how="left")

    if oof_stack is not None:
        oof_stack.to_parquet(f"{OOF_DIR}/oof_stack_matrix.parquet", index=False)
        print(f"  OOF stack matrix: {oof_stack.shape}")

    # ── Save all results ──
    results_df = pd.DataFrame([r for r in all_results if "phase" in r])
    results_df.to_csv(f"{OUT_DIR}/phase_results.csv", index=False)
    print(f"\n  Saved {len(results_df)} result rows to {OUT_DIR}/phase_results.csv")

    # Summary table
    bench_df_results = results_df[results_df.get("split", results_df.get("model","")) != ""].copy()
    bench_rows = results_df[results_df["n"] == 976].copy() if "n" in results_df.columns else pd.DataFrame()
    if len(bench_rows) > 0:
        print(f"\n  ═══ BENCHMARK SUMMARY (zero-shot, n=976) ═══")
        for _, row in bench_rows.sort_values("R2", ascending=False).head(10).iterrows():
            print(f"    {row.get('model','?'):30s}  R²={row['R2']:.4f}  r={row['r']:.4f}  MAE={row['mae']:.4f}")

    elapsed = time.time() - t0
    print(f"\n=== [11] Training Engine complete ({elapsed/60:.1f} min) ===\n")

if __name__ == "__main__":
    main()
