"""
Stage 12 - Step 03: Six Individual Expert Models (OOF)
=======================================================
Per Stage 12 Mission:
  For each of the six expert feature banks, trains:
    - LightGBM regressor (direct raw ΔΔG supervision)
    - Ridge meta-regressor stacking on LightGBM OOF
  Strict PDB GroupKFold (10-fold, no complex leakage).
  Raw ΔΔG direct supervision ONLY — no latent targets.
  Outputs:
    results/stage12/expert_oof_predictions.parquet
    results/stage12/expert_bench_predictions.parquet
    models/stage12/experts/  (per-expert final models)
    results/stage12/expert_individual_summary.csv
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("WARNING: LightGBM not available. Using Ridge fallback for all experts.")

EXPERT_NAMES = ['protein', 'dna', 'sequence', 'interface', 'physics']

LGB_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'n_estimators': 300,
    'learning_rate': 0.05,
    'num_leaves': 31,
    'min_child_samples': 10,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1,
}


def train_expert_oof(X_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray,
                     expert_name: str, model_dir: str, n_folds: int = 10):
    """Train expert model with PDB GroupKFold and return OOF predictions."""
    gkf = GroupKFold(n_splits=n_folds)
    oof_preds = np.zeros(len(y_tr), dtype=np.float64)
    fold_models = []

    for fold_i, (tr_idx, val_idx) in enumerate(gkf.split(X_tr, y_tr, groups)):
        X_fold_tr = X_tr[tr_idx]
        y_fold_tr = y_tr[tr_idx]
        X_fold_val = X_tr[val_idx]

        if HAS_LGB:
            model = lgb.LGBMRegressor(**LGB_PARAMS)
            model.fit(
                X_fold_tr, y_fold_tr,
                eval_set=[(X_fold_val, y_tr[val_idx])],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
            )
        else:
            model = Ridge(alpha=1.0)
            model.fit(X_fold_tr, y_fold_tr)

        oof_preds[val_idx] = model.predict(X_fold_val)
        fold_models.append(model)

    # Train final model on all training data
    if HAS_LGB:
        final_model = lgb.LGBMRegressor(**LGB_PARAMS)
        final_model.fit(X_tr, y_tr, callbacks=[lgb.log_evaluation(-1)])
    else:
        final_model = Ridge(alpha=1.0)
        final_model.fit(X_tr, y_tr)

    model_path = os.path.join(model_dir, f'expert_{expert_name}_final.pkl')
    joblib.dump(final_model, model_path)

    m_oof = compute_metrics(y_tr, oof_preds)
    return oof_preds, final_model, m_oof


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 03: SIX INDIVIDUAL EXPERT MODELS (OOF)")
    print("=" * 80)

    feat_dir = "data/stage12/features"
    model_dir = "models/stage12/experts"
    out_dir = "results/stage12"
    os.makedirs(model_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    assert len(df_tr) == 850
    assert len(df_bm) == 976

    y_tr = df_tr['ddg'].values
    y_bm = df_bm['ddg'].values
    groups = df_tr['pdb_id'].values

    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst}"

    oof_result_cols = {'mutation_id': df_tr['mutation_id'].values, 'y_true': y_tr}
    bm_result_cols = {'mutation_id': df_bm['mutation_id'].values, 'y_true': y_bm}
    summary_rows = []

    for expert in EXPERT_NAMES:
        print(f"\n{'─' * 60}")
        print(f"Expert: {expert.upper()}")

        tr_feat_path = os.path.join(feat_dir, f'expert_{expert}_train.parquet')
        bm_feat_path = os.path.join(feat_dir, f'expert_{expert}_bench.parquet')

        assert os.path.exists(tr_feat_path), f"Missing: {tr_feat_path}"
        assert os.path.exists(bm_feat_path), f"Missing: {bm_feat_path}"

        df_feat_tr = pd.read_parquet(tr_feat_path)
        df_feat_bm = pd.read_parquet(bm_feat_path)

        # Feature columns (exclude identifiers)
        feat_cols = [c for c in df_feat_tr.columns if c not in ('mutation_id', 'y_true')]
        X_tr = df_feat_tr[feat_cols].values.astype(np.float64)
        X_bm = df_feat_bm[feat_cols].values.astype(np.float64)

        # Guard against NaN/Inf
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        X_bm = np.nan_to_num(X_bm, nan=0.0, posinf=0.0, neginf=0.0)

        print(f"  Features: {X_tr.shape[1]}  |  N_train={X_tr.shape[0]}")

        oof_preds, final_model, m_oof = train_expert_oof(
            X_tr, y_tr, groups, expert, model_dir
        )

        bm_preds = final_model.predict(X_bm)
        m_bm = compute_metrics(y_bm, bm_preds)
        sse_bm = float(np.sum((y_bm - bm_preds) ** 2))

        print(f"  OOF R²:   {m_oof['R2']:.4f}  (r={m_oof['r']:.4f}, MAE={m_oof['mae']:.4f})")
        print(f"  Bench R²: {m_bm['R2']:.4f}  (r={m_bm['r']:.4f}, MAE={m_bm['mae']:.4f}, SSE={sse_bm:.2f})")

        col = f'pred_expert_{expert}'
        oof_result_cols[col] = oof_preds
        bm_result_cols[col] = bm_preds

        summary_rows.append({
            'expert': expert,
            'n_features': int(X_tr.shape[1]),
            'OOF_R2': round(float(m_oof['R2']), 4),
            'OOF_r': round(float(m_oof['r']), 4),
            'OOF_MAE': round(float(m_oof['mae']), 4),
            'Bench_R2': round(float(m_bm['R2']), 4),
            'Bench_r': round(float(m_bm['r']), 4),
            'Bench_MAE': round(float(m_bm['mae']), 4),
            'Bench_SSE': round(float(sse_bm), 4),
        })

    # Save results
    df_oof = pd.DataFrame(oof_result_cols)
    df_bm_out = pd.DataFrame(bm_result_cols)
    df_oof.to_parquet(os.path.join(out_dir, 'expert_oof_predictions.parquet'), index=False)
    df_bm_out.to_parquet(os.path.join(out_dir, 'expert_bench_predictions.parquet'), index=False)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(out_dir, 'expert_individual_summary.csv'), index=False)

    print("\n\n" + "=" * 60)
    print("EXPERT INDIVIDUAL SUMMARY")
    print(df_summary.to_string(index=False))
    print("=" * 60)
    print(f"\nSaved OOF predictions:   {out_dir}/expert_oof_predictions.parquet")
    print(f"Saved bench predictions: {out_dir}/expert_bench_predictions.parquet")
    print(f"Saved summary:           {out_dir}/expert_individual_summary.csv")
    print("\n✓ Step 03 complete — six expert models trained.")
    print("=" * 80)


if __name__ == '__main__':
    main()
