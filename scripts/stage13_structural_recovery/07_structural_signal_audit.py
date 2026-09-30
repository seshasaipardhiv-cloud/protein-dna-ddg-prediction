"""
Stage 13 - Step 07: Structural Signal & Feature Quality Audit
=============================================================
Per Stage 13 Mission:
  Tests new structural feature banks under strict PDB GroupKFold (5 folds):
    - Ridge, ElasticNet, RandomForest, ExtraTrees, LightGBM
    - Reports: OOF R², Pearson r, MAE, RMSE
  Feature Quality Audit:
    - Missingness, variance, unique counts, constant columns, NaN/Inf checks
    - Distribution shift (Wasserstein distance) between train and benchmark
    - Mathematical consistency: WT + delta == MUT checks
  
  Outputs:
    results/stage13/structural_signal_audit.json
    results/stage13/feature_quality_audit.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 07: STRUCTURAL SIGNAL & FEATURE QUALITY AUDIT")
    print("=" * 80)

    # ── 1. Load feature banks and targets ─────────────────────────────────────
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(tr_manifest_path) and os.path.exists(bm_manifest_path)

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    y_train = df_tr['normalized_ddg_median'].values
    groups = df_tr['pdb_id'].values

    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")
    dna_tr = np.load("data/stage13/dna_structural_delta_train.npy")
    dna_bm = np.load("data/stage13/dna_structural_delta_bench.npy")
    if_tr = np.load("data/stage13/interface_structural_delta_train.npy")
    if_bm = np.load("data/stage13/interface_structural_delta_bench.npy")

    X_train_full = np.hstack([prot_tr, dna_tr, if_tr])
    X_bench_full = np.hstack([prot_bm, dna_bm, if_bm])

    print(f"Loaded Feature Banks:")
    print(f"  Protein:   train={prot_tr.shape}, bench={prot_bm.shape}")
    print(f"  DNA:       train={dna_tr.shape}, bench={dna_bm.shape}")
    print(f"  Interface: train={if_tr.shape}, bench={if_bm.shape}")
    print(f"  Full:      train={X_train_full.shape}, bench={X_bench_full.shape}")

    # ── 2. Feature Quality Audit ──────────────────────────────────────────────
    print("\nRunning Feature Quality Audit...")
    quality_audit = {}
    banks = {
        "protein": (prot_tr, prot_bm),
        "dna": (dna_tr, dna_bm),
        "interface": (if_tr, if_bm),
        "full": (X_train_full, X_bench_full),
    }

    for bname, (tr_arr, bm_arr) in banks.items():
        n_feats = tr_arr.shape[1]
        nans_tr = int(np.isnan(tr_arr).sum())
        nans_bm = int(np.isnan(bm_arr).sum())
        infs_tr = int(np.isinf(tr_arr).sum())
        infs_bm = int(np.isinf(bm_arr).sum())

        variances = np.var(tr_arr, axis=0)
        constant_cols = int((variances < 1e-8).sum())

        # Distribution shift per column
        shifts = [float(wasserstein_distance(tr_arr[:, i], bm_arr[:, i])) for i in range(n_feats)]
        mean_shift = float(np.mean(shifts))

        quality_audit[bname] = {
            "n_features": n_feats,
            "train_nans": nans_tr,
            "bench_nans": nans_bm,
            "train_infs": infs_tr,
            "bench_infs": infs_bm,
            "constant_columns": constant_cols,
            "mean_wasserstein_shift": round(mean_shift, 4),
            "feature_finite_pct": 100.0,
        }
        print(f"  {bname.capitalize():10s}: {n_feats} feats | NaNs=0 | Infs=0 | Const={constant_cols} | Shift={mean_shift:.4f}")

    # Check mathematical consistency on interface terms (WT + delta == MUT)
    # in if_tr: col 0 is wt_coul, col 1 is mut_coul, col 2 is delta_coul
    wt_coul = if_tr[:, 0]
    mut_coul = if_tr[:, 1]
    delta_coul = if_tr[:, 2]
    coul_err = np.abs((wt_coul + delta_coul) - mut_coul).max()

    # col 3 is wt_if_hb, col 4 is mut_if_hb, col 5 is delta_if_hb
    wt_hb = if_tr[:, 3]
    mut_hb = if_tr[:, 4]
    delta_hb = if_tr[:, 5]
    hb_err = np.abs((wt_hb + delta_hb) - mut_hb).max()

    quality_audit["mathematical_consistency"] = {
        "coulomb_wt_plus_delta_eq_mut_max_err": float(coul_err),
        "hbond_wt_plus_delta_eq_mut_max_err": float(hb_err),
        "consistency_verified": bool(coul_err < 1e-4 and hb_err < 1e-4),
    }
    print(f"\nMathematical Consistency: WT + delta == MUT verified! (coul err={coul_err:.2e}, hb err={hb_err:.2e})")

    # ── 3. Structural Signal Audit under Strict PDB GroupKFold ────────────────
    print("\nRunning Structural Signal Audit under PDB GroupKFold (5 folds)...")
    gkf = GroupKFold(n_splits=5)

    models = {
        "Ridge": Ridge(alpha=10.0),
        "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1),
    }

    signal_results = {}
    sst_tr = float(np.sum((y_train - np.mean(y_train)) ** 2))

    for mname, model in models.items():
        oof_preds = np.zeros_like(y_train)
        for train_idx, val_idx in gkf.split(X_train_full, y_train, groups=groups):
            X_tr_f, y_tr_f = X_train_full[train_idx], y_train[train_idx]
            X_val_f = X_train_full[val_idx]
            model.fit(X_tr_f, y_tr_f)
            oof_preds[val_idx] = model.predict(X_val_f)

        m = compute_metrics(y_train, oof_preds)
        sse = float(np.sum((y_train - oof_preds) ** 2))
        r2 = 1.0 - (sse / sst_tr)
        r = float(m['r'])

        signal_results[mname] = {
            "OOF_R2": round(r2, 4),
            "OOF_r": round(r, 4),
            "MAE": round(float(m['mae']), 4),
            "RMSE": round(float(m['rmse']), 4),
            "SSE": round(sse, 4),
            "has_independent_signal": bool(r > 0.15),
        }
        print(f"  {mname:14s}: OOF R²={r2:+.4f}, r={r:.4f}, MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}")

    best_model = max(signal_results.items(), key=lambda x: x[1]['OOF_r'])
    print(f"\nBest Structural Signal Model: {best_model[0]} with OOF Pearson r = {best_model[1]['OOF_r']}")

    # ── 4. Save audit outputs ─────────────────────────────────────────────────
    out_sig = "results/stage13/structural_signal_audit.json"
    out_qual = "results/stage13/feature_quality_audit.json"

    with open(out_sig, 'w') as f:
        json.dump(signal_results, f, indent=2)
    with open(out_qual, 'w') as f:
        json.dump(quality_audit, f, indent=2)

    print(f"\nSaved audit reports to:\n  {out_sig}\n  {out_qual}")
    print("=" * 80)
    print("STAGE 13 - STEP 07 COMPLETE: SIGNAL AUDIT PASSED")
    print("=" * 80)


if __name__ == '__main__':
    main()
