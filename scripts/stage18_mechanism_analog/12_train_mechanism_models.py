"""
Stage 18 - Step 12: Train 8 Biophysical Mechanism Specialists
============================================================
Per Stage 18 Section 8:
  Trains 8 dedicated mechanism specialists under strict 5-fold PDB GroupKFold:
    1. Electrostatics
    2. Hydrogen bonding
    3. Packing / sterics
    4. Hydrophobic / solvation
    5. Aromatic / stacking
    6. DNA geometry
    7. Interface topology
    8. Generic structural context
  Generates leak-free 5-fold OOF predictions on Train (850) and zero-shot predictions on Bench (976).
  Computes channel-specific manifold distances and confidence metrics.
  Saves models and predictions to models/stage18/ and data/stage18/.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.neighbors import NearestNeighbors
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage18_mechanism_analog.mechanism_specialist import HybridSpecialist



def main():
    print("=" * 80)
    print("STAGE 18 - STEP 12: TRAIN 8 BIOPHYSICAL MECHANISM SPECIALISTS")
    print("=" * 80)

    # 1. Load Data
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_train = df_train['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float32)

    with open("models/stage18/specialists_config.json") as f:
        specs_cfg = json.load(f)

    train_mech = np.load("data/stage18/mechanism_features_train.npz")
    bench_mech = np.load("data/stage18/mechanism_features_bench.npz")

    channels_list = [
        "electrostatics", "hbond", "packing", "hydrophobic",
        "aromatic", "dna_geometry", "topology", "generic"
    ]

    gkf = GroupKFold(n_splits=5)
    groups = df_train['pdb_id'].values

    n_train = len(df_train)
    n_bench = len(df_bench)
    n_specs = len(channels_list)

    oof_preds = np.zeros((n_train, n_specs), dtype=np.float32)
    oof_confs = np.zeros((n_train, n_specs), dtype=np.float32)
    oof_dists = np.zeros((n_train, n_specs), dtype=np.float32)

    bench_preds = np.zeros((n_bench, n_specs), dtype=np.float32)
    bench_confs = np.zeros((n_bench, n_specs), dtype=np.float32)
    bench_dists = np.zeros((n_bench, n_specs), dtype=np.float32)

    trained_models = {}
    cv_records = []

    for s_idx, ch_name in enumerate(channels_list):
        cfg = specs_cfg[ch_name]
        X_tr_ch = train_mech[ch_name]
        X_bm_ch = bench_mech[ch_name]

        print(f"\nTraining Specialist [{s_idx+1}/8]: {cfg['name']} (Dim: {X_tr_ch.shape[1]})...")

        fold_models = []
        oof_spec = np.zeros(n_train, dtype=np.float32)
        bench_folds_pred = np.zeros(n_bench, dtype=np.float32)
        bench_folds_conf = np.zeros(n_bench, dtype=np.float32)
        bench_folds_dist = np.zeros(n_bench, dtype=np.float32)

        for fold, (t_idx, v_idx) in enumerate(gkf.split(df_train, groups=groups)):
            model = HybridSpecialist(cfg)
            model.fit(X_tr_ch[t_idx], y_train[t_idx])

            p_val, c_val, d_val = model.predict(X_tr_ch[v_idx])
            oof_spec[v_idx] = p_val
            oof_confs[v_idx, s_idx] = c_val
            oof_dists[v_idx, s_idx] = d_val

            p_bm, c_bm, d_bm = model.predict(X_bm_ch)
            bench_folds_pred += p_bm / 5.0
            bench_folds_conf += c_bm / 5.0
            bench_folds_dist += d_bm / 5.0

            fold_models.append(model)

        oof_preds[:, s_idx] = oof_spec
        bench_preds[:, s_idx] = bench_folds_pred
        bench_confs[:, s_idx] = bench_folds_conf
        bench_dists[:, s_idx] = bench_folds_dist
        trained_models[ch_name] = fold_models

        # Metrics on OOF
        oof_r = float(np.corrcoef(y_train, oof_spec)[0, 1])
        oof_mae = float(np.mean(np.abs(y_train - oof_spec)))
        oof_rmse = float(np.sqrt(np.mean((y_train - oof_spec) ** 2)))

        # Zero-shot metrics on Bench
        bm_r = float(np.corrcoef(y_bench, bench_folds_pred)[0, 1])
        bm_mae = float(np.mean(np.abs(y_bench - bench_folds_pred)))
        bm_sse = float(np.sum((y_bench - bench_folds_pred) ** 2))
        bm_r2 = 1.0 - (bm_sse / 1444.0118)

        print(f"  OOF: r={oof_r:+.4f}, MAE={oof_mae:.4f} | Bench: R²={bm_r2:+.4f}, r={bm_r:+.4f}, MAE={bm_mae:.4f}")

        cv_records.append({
            "specialist": cfg['name'],
            "channel": ch_name,
            "dimension": int(X_tr_ch.shape[1]),
            "oof_r": round(oof_r, 4),
            "oof_mae": round(oof_mae, 4),
            "oof_rmse": round(oof_rmse, 4),
            "bench_r2": round(bm_r2, 4),
            "bench_r": round(bm_r, 4),
            "bench_mae": round(bm_mae, 4),
            "bench_sse": round(bm_sse, 4)
        })

    df_cv = pd.DataFrame(cv_records)
    csv_path = "results/stage18/mechanism_specialists_cv_results.csv"
    df_cv.to_csv(csv_path, index=False)

    # Save predictions array
    np.savez_compressed(
        "data/stage18/mechanism_specialist_predictions.npz",
        oof_preds=oof_preds,
        oof_confs=oof_confs,
        oof_dists=oof_dists,
        bench_preds=bench_preds,
        bench_confs=bench_confs,
        bench_dists=bench_dists,
        channel_names=channels_list
    )

    # Save models
    with open("models/stage18/mechanism_specialists.pkl", 'wb') as f:
        pickle.dump(trained_models, f)

    print(f"\nSaved specialist models to models/stage18/ and predictions to data/stage18/.")
    print(f"Saved CV performance table to {csv_path}.")
    print("=" * 80)


if __name__ == '__main__':
    main()
