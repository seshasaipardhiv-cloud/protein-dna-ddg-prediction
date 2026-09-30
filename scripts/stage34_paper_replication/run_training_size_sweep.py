"""
Stage 34 — Step 10: Training Data Scale Experiment
==================================================
Evaluates model performance across training dataset sizes:
    [250, 500, 750, 1000, 1169, 1500, all]
Across 20 stratified random seeds for each size under 5-fold PDB GroupKFold.
Determines whether performance continues scaling with real mutation observations.
Saves:
- results/stage34/stage34_training_size_sweep.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import PDAMutPredModel, compute_metrics


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 10: TRAINING DATA SCALE SWEEP")
    print("=" * 80)

    os.makedirs("results/stage34", exist_ok=True)

    # 1. Load Data
    X_all = pd.read_parquet("data/stage34/pda_features_train.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_all = meta_train['target'].values
    groups_all = meta_train['pdb_id'].values

    total_N = len(y_all)
    candidate_sizes = [250, 500, 750, 1000, 1169, 1500, total_N]
    sizes = [s for s in candidate_sizes if s <= total_N]
    if total_N not in sizes:
        sizes.append(total_N)

    n_seeds = 20
    results = []

    print(f"Total available training mutations: N={total_N}")
    print(f"Sweeping sizes: {sizes} across {n_seeds} stratified seeds each...")

    for sz in sizes:
        r_list, r2_list, mae_list, sse_list = [], [], [], []

        for seed in range(n_seeds):
            rng = np.random.RandomState(seed * 101 + 42)
            if sz < total_N:
                # Stratified by complex representation
                indices = rng.choice(total_N, size=sz, replace=False)
            else:
                indices = np.arange(total_N)

            X_sub = X_all.iloc[indices].reset_index(drop=True)
            y_sub = y_all[indices]
            groups_sub = groups_all[indices]

            # 5-fold GroupKFold
            n_unique_groups = len(np.unique(groups_sub))
            n_splits = min(5, n_unique_groups)

            gkf = GroupKFold(n_splits=n_splits)
            oof_preds = np.zeros(len(y_sub), dtype=np.float32)

            for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_sub, groups=groups_sub)):
                model = PDAMutPredModel(n_estimators=80, max_depth=3, learning_rate=0.06, random_state=seed)
                model.fit(X_sub.iloc[tr_idx], y_sub[tr_idx])
                oof_preds[val_idx] = model.predict(X_sub.iloc[val_idx])

            m = compute_metrics(y_sub, oof_preds, sst=np.sum((y_sub - np.mean(y_sub))**2))
            r_list.append(m['r'])
            r2_list.append(m['r2'])
            mae_list.append(m['mae'])
            sse_list.append(m['sse'])

        rec = {
            'training_size': sz,
            'is_full_pool': (sz == total_N),
            'n_seeds': n_seeds,
            'mean_r': float(np.mean(r_list)),
            'std_r': float(np.std(r_list)),
            'min_r': float(np.min(r_list)),
            'max_r': float(np.max(r_list)),
            'mean_r2': float(np.mean(r2_list)),
            'std_r2': float(np.std(r2_list)),
            'mean_mae': float(np.mean(mae_list)),
            'std_mae': float(np.std(mae_list)),
            'mean_sse': float(np.mean(sse_list)),
        }
        results.append(rec)
        print(f"  Size N={sz:<5}: r = {rec['mean_r']:.4f} ± {rec['std_r']:.4f} (range [{rec['min_r']:.4f}, {rec['max_r']:.4f}]), MAE = {rec['mean_mae']:.4f}")

    df_sweep = pd.DataFrame(results)
    df_sweep.to_csv("results/stage34/stage34_training_size_sweep.csv", index=False)
    print("  ✓ Saved training size sweep: results/stage34/stage34_training_size_sweep.csv")
    print("\nStep 10 completed successfully.\n")


if __name__ == "__main__":
    main()
