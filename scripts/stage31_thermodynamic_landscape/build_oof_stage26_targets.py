"""
Stage 31 — Step 02: Build OOF Stage 26 Targets & Within-Complex Pairs
====================================================================
1. Loads Stage 26 OOF predictions for training set (N=850):
       y_s26_oof = y_s25_oof + beta_s26 * r_mech_oof
2. Calculates exact OOF residual:
       r_i = y_true_i - y_s26_oof_i
3. Extracts within-complex mutant pairs (i, j) for relative-energy constraints:
       Target relative shift: rel_target = y_true_j - y_true_i
4. Saves data/stage31/oof_targets_and_pairs.npz and results/stage31/stage31_pairwise_constraints.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage31 import compute_within_complex_pairs


def main():
    print("=" * 80)
    print("STAGE 31 — STEP 02: BUILD OOF STAGE 26 TARGETS & PAIRWISE CONSTRAINTS")
    print("=" * 80)

    os.makedirs("data/stage31", exist_ok=True)
    os.makedirs("results/stage31", exist_ok=True)

    # 1. Load OOF predictions from Stage 26
    f_oof = np.load("data/stage26/stage26_oof_predictions.npz")
    f_bench = np.load("data/stage26/stage26_final_predictions.npz")
    beta_s26 = float(f_bench["beta"])

    y_true = f_oof["y_true"]
    y_s25_oof = f_oof["y_s25_oof"]
    r_mech_oof = f_oof["r_mech_oof"]
    y_s26_oof = y_s25_oof + beta_s26 * r_mech_oof
    residuals = y_true - y_s26_oof

    df_train_graphs = pd.read_parquet("data/stage31/complex_graphs_train.parquet")
    folds = df_train_graphs['fold'].values

    # 2. Extract Within-Complex Pairs Across Training Complexes
    all_pairs = []
    complex_pair_stats = []

    for pdb_id, grp in df_train_graphs.groupby('pdb_id'):
        indices = grp.index.tolist()
        if len(indices) >= 2:
            pairs = compute_within_complex_pairs(indices, y_true, max_pairs_per_complex=30)
            all_pairs.extend(pairs)
            complex_pair_stats.append({
                'pdb_id': pdb_id,
                'n_mutations': len(indices),
                'n_pairs': len(pairs),
                'fold': grp['fold'].iloc[0],
            })

    print(f"Total training within-complex pairs extracted: {len(all_pairs)} across {len(complex_pair_stats)} multi-mutant complexes")

    df_pairs_summary = pd.DataFrame(complex_pair_stats)
    df_pairs_summary.to_csv("results/stage31/stage31_pairwise_constraints.csv", index=False)
    print("  ✓ Saved results/stage31/stage31_pairwise_constraints.csv")

    # Pack pairs into arrays
    pair_i = np.array([p[0] for p in all_pairs], dtype=np.int32)
    pair_j = np.array([p[1] for p in all_pairs], dtype=np.int32)
    pair_rel_target = np.array([p[2] for p in all_pairs], dtype=np.float64)

    np.savez_compressed(
        "data/stage31/oof_targets_and_pairs.npz",
        y_true=y_true,
        y_s26_oof=y_s26_oof,
        residuals=residuals,
        folds=folds,
        pair_i=pair_i,
        pair_j=pair_j,
        pair_rel_target=pair_rel_target,
    )
    print("  ✓ Saved data/stage31/oof_targets_and_pairs.npz")
    print("\nStep 02 completed successfully.\n")


if __name__ == "__main__":
    main()
