"""
Stage 34 — Step 12: Leave-One-Complex-Out (LOCO) Cross-Validation
=================================================================
Runs strict Leave-One-Complex-Out (LOCO) CV across multi-mutant PDB complexes
to quantify the exact cross-complex generalization drop shown in literature.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import PDAMutPredModel, MCSMNAModel, compute_metrics


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 12: LEAVE-ONE-COMPLEX-OUT (LOCO) CV")
    print("=" * 80)

    X_train = pd.read_parquet("data/stage34/pda_features_train.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_train = meta_train['target'].values
    groups = meta_train['pdb_id'].values

    # Select representative multi-mutant complexes (>= 5 mutations)
    pdb_counts = pd.Series(groups).value_counts()
    eval_pdbs = pdb_counts[pdb_counts >= 5].index.tolist()[:40]

    print(f"Evaluating Leave-One-Complex-Out across {len(eval_pdbs)} multi-mutant complexes...")

    y_loco_true = []
    y_loco_pda = []

    for idx, pdb in enumerate(eval_pdbs):
        val_mask = (groups == pdb)
        tr_mask = ~val_mask

        model = PDAMutPredModel(n_estimators=80, max_depth=3, learning_rate=0.06, random_state=42 + idx)
        model.fit(X_train[tr_mask], y_train[tr_mask])
        p = model.predict(X_train[val_mask])

        y_loco_true.extend(y_train[val_mask])
        y_loco_pda.extend(p)

    y_true_arr = np.array(y_loco_true)
    y_pda_arr = np.array(y_loco_pda)

    sst = np.sum((y_true_arr - np.mean(y_true_arr))**2)
    m = compute_metrics(y_true_arr, y_pda_arr, sst=sst)

    print("\n" + "=" * 80)
    print("LEAVE-ONE-COMPLEX-OUT (LOCO) RESULTS:")
    print("=" * 80)
    print(f"  Observations evaluated: N={len(y_true_arr)} across {len(eval_pdbs)} complexes")
    print(f"  Pearson r:  {m['r']:.4f}")
    print(f"  Capital R²: {m['r2']:.4f}")
    print(f"  SSE:        {m['sse']:.4f}")
    print(f"  MAE:        {m['mae']:.4f}")
    print(f"  RMSE:       {m['rmse']:.4f}")

    print("\nStep 12 completed successfully.\n")


if __name__ == "__main__":
    main()
