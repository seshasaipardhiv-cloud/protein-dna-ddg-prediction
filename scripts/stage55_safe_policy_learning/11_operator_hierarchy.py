"""
Stage 55 - Step 11: 6-Level Hierarchical Mutation Operator Policy
Builds and fits the empirical-Bayes partial pooling hierarchy across:
  Level 1: Exact WT->MUT
  Level 2: Chemical Class Transformation
  Level 3: Charge Direction (charge_inc / charge_dec / charge_neu)
  Level 4: Hydrophobicity Direction (hydro_inc / hydro_dec / hydro_neu)
  Level 5: Broad WT Amino Acid Class
  Level 6: Global Development Prior
Produces:
  - results/stage55/stage55_operator_hierarchy.csv
  - results/stage55/stage55_operator_hierarchy.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import STAGE55_RESULTS_DIR
from src.models.stage55.policy import HierarchicalOperatorPolicy


def run_operator_hierarchy():
    print("=" * 80)
    print("STAGE 55 - STEP 11: 6-LEVEL HIERARCHICAL MUTATION OPERATOR POLICY")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    wt_aa = dev_data["wt_aa"]
    mut_aa = dev_data["mut_aa"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    unique_folds = np.unique(folds)
    N = len(mutation_ids)

    oof_operator_preds = np.zeros(N, dtype=np.float64)

    # 2. 5-fold PDB-grouped CV
    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        op_model = HierarchicalOperatorPolicy(tau=10.0, min_mutations=10, min_complexes=5)
        op_model.fit(
            list(wt_aa[tr_idx]),
            list(mut_aa[tr_idx]),
            list(complex_ids[tr_idx]),
            e_s54[tr_idx]
        )

        oof_operator_preds[val_idx] = op_model.predict(
            list(wt_aa[val_idx]),
            list(mut_aa[val_idx])
        )

    # 3. Create tabular summary
    df_op = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "wild_type": wt_aa,
        "mutant": mut_aa,
        "operator": [f"{w}->{m}" for w, m in zip(wt_aa, mut_aa)],
        "e_stage54": e_s54,
        "oof_operator_pred": oof_operator_preds,
        "fold": folds
    })

    csv_path = STAGE55_RESULTS_DIR / "stage55_operator_hierarchy.csv"
    df_op.to_csv(csv_path, index=False)
    print(f"Saved operator hierarchy predictions to {csv_path}")

    # 4. Save numpy archive
    npz_path = STAGE55_RESULTS_DIR / "stage55_operator_hierarchy.npz"
    np.savez_compressed(
        npz_path,
        oof_operator_preds=oof_operator_preds
    )
    print(f"Saved operator hierarchy archive to {npz_path}")

    print(f"\nOperator Predictions: Mean={np.mean(oof_operator_preds):.4f}, Std={np.std(oof_operator_preds):.4f}")


if __name__ == "__main__":
    run_operator_hierarchy()
