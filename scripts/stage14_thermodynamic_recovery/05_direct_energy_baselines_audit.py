"""
Stage 14 - Step 05: Direct Energy Baselines Audit (Before Deep Learning)
========================================================================
Per Stage 14 Section 20:
  Evaluates newly constructed thermodynamic features alone under strict PDB GroupKFold:
    - Energy Ridge
    - Energy ElasticNet
    - Energy RandomForest
    - Energy ExtraTrees
    - Energy LightGBM
  Reports:
    OOF R², Pearson r, MAE, RMSE
  
  Outputs:
    results/stage14/energy_baselines_audit.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 05: DIRECT ENERGY BASELINES AUDIT")
    print("=" * 80)

    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    df_tr = pd.read_parquet(tr_manifest_path)

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float64)
    groups = df_tr['pdb_id'].values

    # Load energy features
    thermo_tr = np.load("data/stage14/thermodynamic_perturbations_train.npy")
    conf_tr = np.load("data/stage14/conformer_ensemble_train.npy")

    X_energy_train = np.hstack([thermo_tr, conf_tr])
    print(f"Energy Feature Bank: {X_energy_train.shape[1]} dimensions, {len(X_energy_train)} training mutations.")

    gkf = GroupKFold(n_splits=5)
    sst_tr = float(np.sum((y_train - np.mean(y_train)) ** 2))

    models = {
        "Energy_Ridge": Ridge(alpha=10.0),
        "Energy_ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        "Energy_RandomForest": RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
        "Energy_ExtraTrees": ExtraTreesRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
        "Energy_LightGBM": lgb.LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1),
    }

    results = {}
    print("\nRunning PDB-Grouped Cross-Validation...")

    for mname, model in models.items():
        oof_preds = np.zeros_like(y_train)
        for train_idx, val_idx in gkf.split(X_energy_train, y_train, groups=groups):
            X_tr, y_tr = X_energy_train[train_idx], y_train[train_idx]
            X_val = X_energy_train[val_idx]
            model.fit(X_tr, y_tr)
            oof_preds[val_idx] = model.predict(X_val)

        m = compute_metrics(y_train, oof_preds)
        sse = float(np.sum((y_train - oof_preds) ** 2))
        r2 = 1.0 - (sse / sst_tr)
        r = float(m['r'])

        results[mname] = {
            "OOF_R2": round(r2, 4),
            "OOF_r": round(r, 4),
            "MAE": round(float(m['mae']), 4),
            "RMSE": round(float(m['rmse']), 4),
            "SSE": round(sse, 4),
            "has_independent_signal": bool(r > 0.15),
        }
        print(f"  {mname:20s}: OOF R²={r2:+.4f}, r={r:.4f}, MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}")

    best_m = max(results.items(), key=lambda x: x[1]['OOF_r'])
    print(f"\nBest Energy Baseline: {best_m[0]} with OOF Pearson r = {best_m[1]['OOF_r']:.4f}")

    out_json = "results/stage14/energy_baselines_audit.json"
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Saved audit to: {out_json}")
    print("=" * 80)
    print("STAGE 14 - STEP 05 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
